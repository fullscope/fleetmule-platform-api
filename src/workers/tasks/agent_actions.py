"""Celery tasks for agent actions: carrying one out, and the minute sweeps.

``execute_agent_action``
    Runs one approved action by replaying its held request as the approver
    (``services/agent_actions/executors.py``). On the agents queue, and
    ``acks_late``: a worker killed mid-run redelivers, and the redelivery finds
    the row already claimed and runs nothing. Never retried — the request may
    have landed — and a run cut off before recording its outcome is marked
    interrupted by ``run_due_agent_actions`` instead. Once a run settles,
    whoever it was approved for is told how it went, and so is any browser
    showing it.

``expire_agent_actions``
    Lapses proposals nobody decided in time and tells whoever asked. Each
    notification sits in its own savepoint, so one that fails costs only itself.
    The expiry commits first, so a worker dying between the two leaves that
    person unnotified: at most once, deliberately, since the proposal is gone
    either way and a repeated notice about it would be noise.

``run_due_agent_actions``
    Enqueues approved actions that should be running and are not — deferred by
    quiet hours, or approved with an enqueue that went missing — and settles
    runs left ``executing`` as interrupted.

Both sweeps are DB-only and stay on the default queue: routed behind the agent
runs they exist to clean up after, they would stall exactly when needed.
Everything from ``fleetmule_core.services.agent_actions`` is imported inside
the tasks, so this module loads at a core pin that predates it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from src.events.types import AgentEventType
from src.services.agent_actions.realtime import publish, worker_publisher
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

if TYPE_CHECKING:  # imported inside the tasks, for the reason given above
    from fleetmule_core.models.agent_action import AgentAction
    from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger()

EXECUTE_TASK = "src.workers.tasks.agent_actions.execute_agent_action"


def enqueue_execution(action_id: int) -> None:
    """Queue the run for an approved action. Safe to call more than once."""
    app.send_task(EXECUTE_TASK, args=[action_id])


@app.task(
    name=EXECUTE_TASK,
    acks_late=True,
    soft_time_limit=240,
    time_limit=300,
    max_retries=0,
)
def execute_agent_action(action_id: int) -> None:
    run_async(_execute_agent_action_async(action_id))


async def _execute_agent_action_async(action_id: int) -> None:
    from src.services.agent_actions.executors import run_action  # noqa: PLC0415

    async with get_async_db() as db:
        action = await run_action(db, action_id)
        if action is not None:
            await _report_outcomes(db, [action])
    if action is None:
        logger.info("agent_action_not_runnable", action_id=action_id)
    else:
        logger.info(
            "agent_action_run",
            action_id=action_id,
            status=action.status.value,
        )


@app.task(
    name="src.workers.tasks.agent_actions.expire_agent_actions",
    soft_time_limit=50,
    time_limit=55,
    max_retries=0,
)
def expire_agent_actions() -> None:
    run_async(_expire_agent_actions_async())


async def _expire_agent_actions_async() -> None:
    from fleetmule_core.services import notification_service  # noqa: PLC0415
    from fleetmule_core.services.agent_actions import service  # noqa: PLC0415

    async with get_async_db() as db:
        expired = await service.expire_due(db)
        lapsed = [(action.client_id, action.id) for action in expired]
        notified = 0
        for action in expired:
            if action.requested_by_user_id is None:
                continue
            try:
                async with db.begin_nested():
                    await notification_service.notify_agent_action_expired(
                        client_id=action.client_id,
                        action_id=action.id,
                        requester_id=action.requested_by_user_id,
                        summary=action.summary,
                        db=db,
                    )
                notified += 1
            except Exception:
                logger.exception(
                    "agent_action_expiry_notification_failed", action_id=action.id
                )
        await db.commit()
    await _publish(
        AgentEventType.ACTION_DECIDED,
        [(carrier_id, action_id, "expired") for carrier_id, action_id in lapsed],
    )
    if expired:
        logger.info("agent_actions_expired", expired=len(expired), notified=notified)


@app.task(
    name="src.workers.tasks.agent_actions.run_due_agent_actions",
    soft_time_limit=50,
    time_limit=55,
    max_retries=0,
)
def run_due_agent_actions() -> None:
    run_async(_run_due_agent_actions_async())


async def _run_due_agent_actions_async() -> None:
    from fleetmule_core.services.agent_actions import service  # noqa: PLC0415

    async with get_async_db() as db:
        stalled = await service.fail_stalled(db)
        await _report_outcomes(db, stalled)
        runnable = await service.runnable_ids(db)
    for action_id in runnable:
        enqueue_execution(action_id)
    if stalled or runnable:
        logger.info(
            "agent_actions_swept",
            interrupted=len(stalled),
            enqueued=len(runnable),
        )


def _outcome_recipient(action: AgentAction) -> int | None:
    """Who hears how a run went: the person it was asked for, once somebody approved it.

    A run nobody approved — one the policy allowed, or only deferred until quiet
    hours ended — was Molly acting on her own, which the digest reports rather
    than a notice per run. With nobody recorded as asking, the approver hears.
    """
    if action.decided_by_user_id is None:
        return None
    return action.requested_by_user_id or action.decided_by_user_id


async def _report_outcomes(db: AsyncSession, actions: list[AgentAction]) -> None:
    """Tell each settled run's person how it went, and any browser showing it.

    Each notification sits in its own savepoint, so one that fails costs only
    itself, and they commit together. Never raises: the outcomes are already
    recorded, and reporting them is not worth failing the task over.
    """
    from fleetmule_core.models.agent_action import AgentActionStatus  # noqa: PLC0415
    from fleetmule_core.services import notification_service  # noqa: PLC0415

    settled = [
        (
            action.client_id,
            action.id,
            action.status,
            action.summary,
            _outcome_recipient(action),
        )
        for action in actions
    ]
    notified = 0
    for carrier_id, action_id, status, summary, recipient in settled:
        if recipient is None:
            continue
        try:
            async with db.begin_nested():
                await notification_service.notify_agent_action_outcome(
                    client_id=carrier_id,
                    action_id=action_id,
                    recipient_id=recipient,
                    summary=summary,
                    succeeded=status is AgentActionStatus.executed,
                    db=db,
                )
            notified += 1
        except Exception:
            logger.exception(
                "agent_action_outcome_notification_failed", action_id=action_id
            )
    if notified:
        try:
            await db.commit()
        except Exception:
            logger.exception("agent_action_outcome_notifications_lost", count=notified)
    await _publish(
        AgentEventType.ACTION_EXECUTED,
        [
            (carrier_id, action_id, status.value)
            for carrier_id, action_id, status, _, _ in settled
        ],
    )


async def _publish(
    event_type: AgentEventType, changes: list[tuple[int, int, str]]
) -> None:
    """Tell open browsers about *changes*, each ``(carrier_id, action_id, status)``.

    Never raises: a browser that misses one catches up on its next refetch.
    """
    if not changes:
        return
    try:
        async with worker_publisher() as redis:
            if redis is None:
                return
            for carrier_id, action_id, status in changes:
                await publish(
                    redis,
                    event_type,
                    carrier_id=carrier_id,
                    action_id=action_id,
                    status=status,
                )
    except Exception:
        logger.warning("agent_action_events_not_published", exc_info=True)
