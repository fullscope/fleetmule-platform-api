"""Celery tasks for Molly's per-user digest: the hourly pass, and its rewrite.

``send_agent_digests``
    Beat, hourly at minute five, on the default queue: database reads and
    notifications, no model. fleetmule-core's ``agent_digest.service`` finds
    who is due, records each digest before anything is sent, and delivers it;
    its unique index keeps each digest to one, so a pass overlapping this one
    builds and then records nothing — the work the Redis lock saves.
    With ``APP_DIGEST_LLM_POLISH`` off each digest is delivered in the pass;
    on, each is handed to ``polish_agent_digest``. Either way the pass then
    delivers, as it stands, any digest still pending after
    :data:`POLISH_GRACE` — a rewrite that never finished, or a delivery that
    failed. Nothing is built or sent while ``APP_AGENT_DIGESTS_ENABLED`` is
    off, which it is by default.

``polish_agent_digest``
    On the agent queue: one model call rewriting a digest into a few sentences,
    through the same unattended model and output guard as a scheduled run, plus
    a refusal of anything asking for a reply or carrying a failure marker. A
    carrier out of credit, a digest too near its grace period to be rewritten in
    time, a model that fails and a rewrite the guard refuses all get the
    digest's own list, straight away. A rewrite the time limit cuts short
    delivers nothing here and records no usage, though its tokens were spent;
    the next pass's fallback delivers the list, and the row lock in core means
    the two never both send.

Celery's soft time limit usually arrives as a cancellation of the whole run.
Where it arrives as ``SoftTimeLimitExceeded`` instead, every handler here lets
it through rather than charging it to one digest.

Everything from ``fleetmule_core.services.agent_digest`` is imported inside the
tasks, and the pass reads the switch before importing anything, so this module
loads at a core pin that predates the digest and a run queued at such a pin
answers that it is off rather than raising. The beat entry is only registered
once the pin carries it.
"""

from __future__ import annotations

import functools
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import structlog
from celery.exceptions import SoftTimeLimitExceeded

from src.services.agent_actions.realtime import worker_publisher
from src.settings import get_settings
from src.workers.async_bridge import (
    get_async_db,
    get_async_db_with_factory,
    run_async,
)
from src.workers.celery_app import app

logger = structlog.get_logger()

SEND_TASK = "src.workers.tasks.agent_digests.send_agent_digests"
POLISH_TASK = "src.workers.tasks.agent_digests.polish_agent_digest"

#: How long a pending digest waits for its rewrite before a pass sends the list
#: instead.
POLISH_GRACE = timedelta(minutes=30)

#: The rewrite's hard time limit. A rewrite that starts later than this before
#: :data:`POLISH_GRACE` runs out is not attempted: it could finish after the
#: pass's fallback had sent the list, and be paid for with nobody reading it.
_REWRITE_TIME_LIMIT = 150

#: Held while a pass runs, so two passes do not build the same digests only for
#: one of them to find each already recorded. Longer than a pass can run: it is
#: released in a ``finally``, and expiring only bounds recovery from a killed
#: worker.
_LOCK_KEY = "agent_digests:pass"
_LOCK_SECONDS = 55 * 60

#: Markers of a run that failed rather than wrote, matched in lower case. A
#: rewrite has no business carrying either.
_FAILURE_MARKERS = ("[sub_agent_", "[error:")

# ── What a rewrite may not read like ─────────────────────────────────────────
# Nobody answers a digest, so a rewrite that solicits a reply is no summary.
# (Moved here from the scheduled-run machinery CS-20 deleted: this is its last
# reader.)

_MIN_REPORT_LENGTH = 40

_INTERACTIVE_PHRASES = (
    "would you like",
    "let me know",
    "shall i",
    "do you want",
    "which company",
    "please confirm",
    "please clarify",
)

_DELEGATION_SENTINELS = (
    "[SUB_AGENT_NO_CLIENT",
    "[SUB_AGENT_UNAVAILABLE",
    "[SUB_AGENT_QUOTA",
)

#: A digest about approvals says so, and that is not a reply-seeking phrase.
_AWAITING_APPROVAL_PHRASES = (
    "awaiting approval",
    "waiting for approval",
    "[pending_approval:",
)


def _looks_interactive(text: str) -> bool:
    """Does this text look like it is waiting on a human reply?

    True when it is empty or very short, ends with a question mark, contains a
    phrase that solicits a reply, or carries a delegation sentinel. False for
    text that says an action is waiting for approval, whatever else it contains.
    """
    stripped = (text or "").strip()
    if len(stripped) < _MIN_REPORT_LENGTH:
        return True
    lowered = stripped.lower()
    if any(phrase in lowered for phrase in _AWAITING_APPROVAL_PHRASES):
        return False
    if stripped.endswith("?"):
        return True
    if any(phrase in lowered for phrase in _INTERACTIVE_PHRASES):
        return True
    return any(sentinel in stripped for sentinel in _DELEGATION_SENTINELS)


#: A rewrite longer than this *and* than the list it rewrites is not a summary:
#: a short list still leaves room for a couple of sentences.
_REWRITE_MAX_CHARS = 600

_POLISH_INSTRUCTIONS = (
    "You rewrite a digest for one person at a trucking company: what Molly, "
    "their assistant, did and what needs their attention. Write two to four "
    "plain sentences. Use only what the digest says: keep every number, name "
    "nothing it does not name, and add no advice. Do not ask questions, offer "
    "to do anything, or greet the reader. Plain text only: no lists, markdown "
    "or links."
)


@functools.cache
def _note_disabled() -> None:
    """Say, once per process, that the pass is switched off: the setting is a
    fact about the deploy, and the pass asks every hour."""
    logger.info("agent_digests.disabled", setting="APP_AGENT_DIGESTS_ENABLED")


@app.task(name=SEND_TASK, soft_time_limit=50 * 60, time_limit=55 * 60, max_retries=0)
def send_agent_digests() -> None:
    run_async(_send_agent_digests_async())


async def _send_agent_digests_async(now: datetime | None = None) -> dict[str, Any]:
    if not get_settings().AGENT_DIGESTS_ENABLED:
        _note_disabled()
        return {"disabled": True}

    from fleetmule_core.services.agent_digest import service  # noqa: PLC0415

    async with worker_publisher() as redis:
        token = await _claim(redis)
        if token is None:
            logger.info("agent_digests.pass_skipped", reason="another pass holds it")
            return {"skipped": True}
        try:
            # One engine for the whole pass, and a session per delivery from
            # its factory. ``_deliver`` wants a session of its own so one
            # failure costs one digest — it does not want an *engine* of its
            # own, and ``get_async_db`` builds and disposes one per call under
            # ``NullPool``. This pass can deliver up to ``MAX_BUILDS_PER_PASS``
            # built digests plus as many stale ones, so that was a TCP and TLS
            # handshake per digest, growing with every carrier that switches
            # the digest on.
            async with get_async_db_with_factory() as (db, factory):
                # Read before this pass builds anything, so a digest it is
                # about to queue for a rewrite is never also sent as its list.
                stale = await service.stale_pending_ids(
                    db, older_than=POLISH_GRACE, now=now
                )
                built = await service.build_due_digests(
                    db, now=now, interruptions=(SoftTimeLimitExceeded,)
                )
                polishing = get_settings().DIGEST_LLM_POLISH
                enqueued = delivered = 0
                for digest_id in built.pending_ids:
                    if polishing and _enqueue_polish(digest_id):
                        enqueued += 1
                    elif not polishing and await _deliver(
                        digest_id, redis=redis, now=now, session_factory=factory
                    ):
                        delivered += 1
                # Never rewritten now: a rewrite that has not landed in the
                # grace period is not coming, and the person has waited long
                # enough.
                for digest_id in stale:
                    if await _deliver(
                        digest_id, redis=redis, now=now, session_factory=factory
                    ):
                        delivered += 1
        finally:
            await _release(redis, token)

    summary = {
        "considered": built.considered,
        "built": built.built,
        "empty": built.empty,
        "failed": built.failed,
        "raced": built.raced,
        "capped": built.capped,
        "enqueued": enqueued,
        "delivered": delivered,
        "stale": len(stale),
    }
    logger.info("agent_digests.pass", **summary)
    return summary


@app.task(
    name=POLISH_TASK,
    soft_time_limit=_REWRITE_TIME_LIMIT - 30,
    time_limit=_REWRITE_TIME_LIMIT,
    max_retries=0,
)
def polish_agent_digest(digest_id: int) -> None:
    run_async(_polish_agent_digest_async(digest_id))


async def _polish_agent_digest_async(
    digest_id: int, now: datetime | None = None
) -> None:
    from fleetmule_core.models.agent_digest import (  # noqa: PLC0415
        AgentDigest,
        AgentDigestStatus,
    )
    from fleetmule_core.services.agent_digest.builder import (  # noqa: PLC0415
        DigestContent,
    )
    from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
        CATEGORY_MOLLY_AGENT,
    )
    from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
        check_credit_limit,
        record_usage,
    )

    moment = now or datetime.now(UTC)
    async with get_async_db() as db:
        digest = await db.get(AgentDigest, digest_id)
        if digest is None or digest.status != AgentDigestStatus.pending:
            return
        carrier_id, user_id = digest.client_id, digest.user_id
        original = DigestContent.from_json(digest.sections).render_text()
        created = digest.created_at
        waited = moment - (created if created.tzinfo else created.replace(tzinfo=UTC))
        in_time = waited < POLISH_GRACE - timedelta(seconds=_REWRITE_TIME_LIMIT)
        # The cheap refusal first: a digest too late to rewrite costs no lookup.
        allowed = (
            in_time
            and (await check_credit_limit(db, carrier_id, CATEGORY_MOLLY_AGENT))[0]
        )

    rewrite: str | None = None
    tokens: tuple[int, int] | None = None
    rewrite_run: dict[str, Any] = {}
    answered_by: str | None = None
    if not in_time:
        logger.info("agent_digest.rewrite_skipped", digest_id=digest_id, reason="late")
    elif not allowed:
        logger.info(
            "agent_digest.rewrite_skipped", digest_id=digest_id, reason="credit"
        )
    else:
        try:
            outcome = await _rewrite(original, telemetry=rewrite_run)
            text, input_tokens, output_tokens = outcome[:3]
            answered_by = outcome[3] if len(outcome) > 3 else None
        except SoftTimeLimitExceeded:
            raise
        except Exception:
            logger.warning(
                "agent_digest.rewrite_failed", digest_id=digest_id, exc_info=True
            )
        else:
            tokens = (input_tokens, output_tokens)
            if _usable_rewrite(text, original):
                rewrite = text.strip()
            else:
                logger.info("agent_digest.rewrite_refused", digest_id=digest_id)

    async with worker_publisher() as redis:
        sent = await _deliver(digest_id, redis=redis, message=rewrite, now=now)

    if tokens is None:
        return
    try:
        async with get_async_db() as db:
            await record_usage(
                db=db,
                carrier_id=carrier_id,
                user_id=user_id,
                category=CATEGORY_MOLLY_AGENT,
                source="agent_digest",
                input_tokens=tokens[0],
                output_tokens=tokens[1],
                # The model that answered, not the configured one.
                model_spec=answered_by,
                cost_usd=rewrite_run.get("cost_usd"),
                # Whether the reader got the rewrite: a usable one can still
                # lose to a delivery that sent the list first.
                metadata={
                    "digest_id": digest_id,
                    "rewrite_used": sent and rewrite is not None,
                },
            )
    except SoftTimeLimitExceeded:
        raise
    except Exception:
        logger.warning(
            "agent_digest.usage_record_failed", digest_id=digest_id, exc_info=True
        )


async def _rewrite(
    text: str, *, telemetry: dict[str, Any] | None = None
) -> tuple[str, int, int, str | None]:
    """One model call rewriting *text*: the output, its token counts and the
    model that answered.

    *telemetry*, when given, receives ``cost_usd`` — the real priced cost of the
    call, or nothing when it could not be priced.
    """
    from fleetmule_agents import build_model  # noqa: PLC0415
    from fleetmule_agents.core.model_factory import aclose_model  # noqa: PLC0415
    from fleetmule_agents.unattended import (  # noqa: PLC0415
        UNATTENDED_OUTPUTS,
        NeedsHuman,
        render,
    )
    from fleetmule_core.services.usage.llm_usage import (  # noqa: PLC0415
        answering_model_spec,
    )
    from pydantic_ai import Agent  # noqa: PLC0415

    from src.workers.agent_support import (  # noqa: PLC0415
        ensure_worker_agents_configured,
    )

    ensure_worker_agents_configured()
    # The same structured outcomes as every other unattended run: a rewrite is
    # a ``Done``, and anything that needs a person is a ``NeedsHuman`` — which a
    # digest has nobody to ask, so it falls back to the list. Built fresh, not
    # from the process cache: this runs in a Celery task on a loop of its own.
    model = build_model("orchestrator", fresh=True)
    try:
        agent = Agent(
            model,
            system_prompt=_POLISH_INSTRUCTIONS,
            output_type=UNATTENDED_OUTPUTS[:2],
        )
        result = await agent.run(text)
    finally:
        # A fresh chain owns its httpx2 clients: close them or they leak per task.
        await aclose_model(model)
    usage = result.usage
    if telemetry is not None:
        # The framework prices every response: the run's cost is its usage's.
        cost = getattr(usage, "cost", None)
        if isinstance(cost, Decimal) and cost > 0:
            telemetry["cost_usd"] = cost
    outcome = result.output
    if isinstance(outcome, NeedsHuman):
        logger.info("agent_digest.rewrite_needs_human")
        rewrite = ""
    else:
        rewrite = render(outcome) if not isinstance(outcome, str) else outcome
    return (
        rewrite,
        usage.input_tokens or 0,
        usage.output_tokens or 0,
        answering_model_spec(result),
    )


def _usable_rewrite(text: str, original: str) -> bool:
    """Whether *text* may be sent in place of *original*.

    The scheduled-run guard first, then what it lets through that a digest must
    not carry. That guard stops reading once a report says a request is
    awaiting approval, and a digest about approvals says so, so a question mark
    and every reply-seeking phrase are checked again here whatever else the
    text says — and so are failure markers, and a rewrite longer than a summary.
    """
    stripped = (text or "").strip()
    lowered = stripped.lower()
    return (
        not _looks_interactive(stripped)
        and "?" not in stripped
        and not any(phrase in lowered for phrase in _INTERACTIVE_PHRASES)
        and not any(marker in lowered for marker in _FAILURE_MARKERS)
        and len(stripped) <= max(len(original), _REWRITE_MAX_CHARS)
    )


def _enqueue_polish(digest_id: int) -> bool:
    """Queue the rewrite; ``False`` when it could not be, which the fallback covers."""
    try:
        app.send_task(POLISH_TASK, args=[digest_id])
    except SoftTimeLimitExceeded:
        raise
    except Exception:
        logger.warning(
            "agent_digest.rewrite_not_queued", digest_id=digest_id, exc_info=True
        )
        return False
    return True


async def _deliver(
    digest_id: int,
    *,
    redis: Any,
    message: str | None = None,
    now: datetime | None = None,
    session_factory: Any | None = None,
) -> bool:
    """Deliver one digest in a session of its own, and tell its reader's browser.

    ``False`` when it was not pending or its delivery failed; a failure is left
    pending for the next pass's fallback, and costs only this digest.

    *session_factory* is the pass's shared engine. A session of its own is the
    isolation this wants; an engine of its own is only what ``get_async_db``
    happens to give, and one per digest is a handshake per digest. The polish
    task calls this without one — it is a separate task with no pass around it,
    so there its own engine is right.
    """
    from fleetmule_core.services.agent_actions.events import (  # noqa: PLC0415
        publish_digest_ready,
    )
    from fleetmule_core.services.agent_digest import service  # noqa: PLC0415

    @asynccontextmanager
    async def _session():
        if session_factory is None:
            async with get_async_db() as own:
                yield own
        else:
            async with session_factory() as shared:
                yield shared

    try:
        async with _session() as db:
            digest = await service.deliver_digest(
                db, digest_id, message=message, now=now
            )
            sent = None if digest is None else (digest.client_id, digest.user_id)
    except SoftTimeLimitExceeded:
        raise
    except Exception:
        logger.exception("agent_digest.delivery_failed", digest_id=digest_id)
        return False
    if sent is None:
        return False
    if redis is not None:
        carrier_id, user_id = sent
        await publish_digest_ready(
            redis, carrier_id=carrier_id, digest_id=digest_id, user_id=user_id
        )
    return True


async def _claim(redis: Any) -> str | None:
    """Take the pass's lock: its token, or ``None`` when another pass holds it.

    Without Redis, or with it failing, the pass runs anyway — the unique index
    still holds, so an outage costs duplicated work and never a second digest.
    """
    token = secrets.token_hex(8)
    if redis is None:
        return token
    try:
        taken = await redis.set(_LOCK_KEY, token, nx=True, ex=_LOCK_SECONDS)
    except SoftTimeLimitExceeded:
        raise
    except Exception:
        logger.warning("agent_digests.lock_unavailable", exc_info=True)
        return token
    return token if taken else None


async def _release(redis: Any, token: str) -> None:
    """Release the lock if it is still this pass's own."""
    if redis is None:
        return
    try:
        held = await redis.get(_LOCK_KEY)
        if (
            held is not None
            and (held.decode() if isinstance(held, bytes) else held) == token
        ):
            await redis.delete(_LOCK_KEY)
    except SoftTimeLimitExceeded:
        raise
    except Exception:
        logger.warning("agent_digests.lock_not_released", exc_info=True)
