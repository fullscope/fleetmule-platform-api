"""Background agent jobs — Redis-backed state + submission from web chat.

A job is one ad-hoc long-running task the orchestrator routed off the
interactive turn via ``start_background_task``. The Celery task
``execute_background_agent`` reads and updates the same keys from the worker.

Keys:
    bg_agent:job:{job_id}   — JSON job state, 7-day TTL
    bg_agent:user:{user_id} — set of the user's recent job ids, 1-day TTL

Why Redis rather than ``scheduled_tasks`` / ``scheduled_task_runs``, whose
run rows look superficially similar: those model a *schedule* (cadence,
next_run_at, delivery channels, run counts) and are polled by the scheduler
and listed in the automations UI. A one-shot job born from a chat message
is none of those things — storing it there would mean writing a fake
schedule per message, showing it to users as an automation, and teaching
the poller not to re-fire it. The state here is small, short-lived, and
already co-located with the broker that carries the work.

The tradeoff is deliberate: job records expire, so there is no lasting
history of past background jobs beyond the conversation they were delivered
into and the usage row each one books.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from typing import Any

import structlog
from redis.asyncio import Redis

from src.settings import get_settings

logger = structlog.get_logger(__name__)

JOB_KEY = "bg_agent:job:{job_id}"
USER_JOBS_KEY = "bg_agent:user:{user_id}"

JOB_TTL_SECONDS = 7 * 24 * 3600
USER_INDEX_TTL_SECONDS = 24 * 3600

# Ceiling on queued+running jobs per user. Each job is a full orchestrator
# run that can hold a worker slot for the whole hard time limit, so the cap
# guards worker occupancy as much as model spend — jobs share the default
# queue with notification dispatch and the scheduled runners. Checked
# read-then-act without a lock, so two simultaneous submissions can overshoot
# by one: it is a throttle, not an invariant.
MAX_ACTIVE_PER_USER = 5

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"

ACTIVE_STATUSES = (STATUS_QUEUED, STATUS_RUNNING)


def make_redis() -> Redis:
    """Fresh async Redis client for job state. Caller must ``aclose()`` it."""
    url = get_settings().REDIS_URL
    if not url:
        # Both the submitting API and the worker reach this; failing with the
        # actual cause beats an opaque error from deep inside the URL parser.
        raise RuntimeError("REDIS_URL is not configured — background jobs need it.")
    return Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )


async def load_job(redis: Redis, job_id: str) -> dict[str, Any] | None:
    raw = await redis.get(JOB_KEY.format(job_id=job_id))
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("bg_agent_job_unreadable", job_id=job_id)
        return None


async def save_job(redis: Redis, job: dict[str, Any]) -> None:
    await redis.set(
        JOB_KEY.format(job_id=job["job_id"]),
        json.dumps(job),
        ex=JOB_TTL_SECONDS,
    )


async def update_job(redis: Redis, job_id: str, **fields: Any) -> dict[str, Any] | None:
    """Merge *fields* into the stored job; returns the updated job or None.

    Read-modify-write without a lock, which is safe because a job has a
    single writer: the submitter creates it, and from then on only the one
    worker executing it advances its status.
    """
    job = await load_job(redis, job_id)
    if job is None:
        return None
    job.update(fields)
    await save_job(redis, job)
    return job


async def count_active_jobs(redis: Redis, user_id: int) -> int:
    """Queued+running jobs for *user_id*, pruning finished/expired entries.

    The index accumulates every job the user started within its TTL, so the
    states are fetched in one ``MGET`` rather than one round-trip per id —
    this runs on the submitting turn, in front of a waiting user.
    """
    index_key = USER_JOBS_KEY.format(user_id=user_id)
    job_ids = sorted(await redis.smembers(index_key))
    if not job_ids:
        return 0

    raw_states = await redis.mget([JOB_KEY.format(job_id=j) for j in job_ids])
    active = 0
    stale: list[str] = []
    for job_id, raw in zip(job_ids, raw_states, strict=True):
        status = None
        if raw is not None:
            try:
                status = json.loads(raw).get("status")
            except (TypeError, ValueError):
                logger.warning("bg_agent_job_unreadable", job_id=job_id)
        if status in ACTIVE_STATUSES:
            active += 1
        else:
            stale.append(job_id)

    if stale:
        await redis.srem(index_key, *stale)
    return active


async def _within_credit_limit(client_id: int) -> bool:
    """Whether the carrier still has monthly Molly credit to start a job."""
    from fleetmule_core.db.session import async_session_factory  # noqa: PLC0415
    from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
        CATEGORY_MOLLY_AGENT,
    )
    from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
        check_credit_limit,
    )

    # Its own session: this runs inside a live turn, whose session belongs to
    # concurrently executing tools and is not safe to share.
    async with async_session_factory() as db:
        allowed, _used, _limit = await check_credit_limit(
            db, client_id, CATEGORY_MOLLY_AGENT
        )
    return allowed


async def submit_background_task(
    *,
    user_id: int,
    client_id: int | None,
    conversation_id: str,
    title: str,
    task: str,
) -> str:
    """Durably queue a background agent job; returns the user-facing ack.

    The ack is returned only after the job state is written AND the Celery
    task is enqueued — the orchestrator relays it to the user as a promise
    that a result will arrive in this conversation. Failures return an
    ``[ERROR:*]`` sentinel (no carrier, credit exhausted, cap reached) or
    raise (database or broker down); the calling tool relays a sentinel's
    instruction and turns a raise into one to do the work inline.
    """
    if client_id is None:
        return (
            "[ERROR:BACKGROUND_SUBMIT_FAILED] No carrier is selected for "
            "this conversation — select a carrier first."
        )

    # Credit is judged once, here, as chat judges a turn once when it starts.
    # Judging it again when a worker picks the job up would charge the job for
    # the turn that queued it: that turn books its cost when it ends, so a
    # carrier just under its limit would lose a job it had been promised.
    # The price is that jobs queued before the limit was reached still run —
    # each within the per-attempt usage limits every background run carries,
    # with MAX_ACTIVE_PER_USER throttling how many one member has waiting.
    if not await _within_credit_limit(client_id):
        return (
            "[ERROR:CREDIT_LIMIT_REACHED] Nothing was queued: this "
            "organization has used its monthly AI usage allowance. Tell the "
            "user so, and that it resets on the 1st of next month; before "
            "then, they can contact their administrator. Do not do the work "
            "in this conversation instead."
        )

    redis = make_redis()
    try:
        active = await count_active_jobs(redis, user_id)
        if active >= MAX_ACTIVE_PER_USER:
            return (
                f"[ERROR:BACKGROUND_LIMIT_REACHED] You already have {active} "
                "background tasks queued or running. Tell the user to wait "
                "for one to finish (results arrive in this conversation) "
                "before starting another."
            )

        job_id = uuid.uuid4().hex
        job = {
            "job_id": job_id,
            "status": STATUS_QUEUED,
            "title": title,
            "task": task,
            "user_id": user_id,
            "client_id": client_id,
            "conversation_id": conversation_id,
            "created_at": datetime.now(UTC).isoformat(),
            "started_at": None,
            "finished_at": None,
            "error": None,
        }
        await save_job(redis, job)
        index_key = USER_JOBS_KEY.format(user_id=user_id)
        await redis.sadd(index_key, job_id)
        await redis.expire(index_key, USER_INDEX_TTL_SECONDS)

        try:
            from src.workers.tasks.background_agent import (  # noqa: PLC0415
                execute_background_agent,
            )

            # Kombu's publish is blocking socket IO. Called directly it would
            # freeze the event loop — and this runs inside a live chat stream,
            # so the stall lands on every other in-flight conversation in the
            # process, not just this one.
            await asyncio.to_thread(execute_background_agent.delay, job_id)
        except Exception:
            # The ack below promises a result; without a queued Celery task
            # nothing will ever produce one, so withdraw the job state and
            # let the tool degrade to inline work.
            await redis.delete(JOB_KEY.format(job_id=job_id))
            await redis.srem(index_key, job_id)
            raise

        logger.info(
            "bg_agent_job_submitted",
            job_id=job_id,
            user_id=user_id,
            client_id=client_id,
            conversation_id=conversation_id,
            task_chars=len(task),
        )
        return (
            f'Background task "{title}" is queued (id {job_id[:8]}). The '
            "result will be posted to this conversation when it finishes."
        )
    finally:
        await redis.aclose()
