"""What a domain event actually does, when it does not need a model.

Most of what this platform should notice needs no judgement: a candidate's step
went blocked, so open a task with the next action on it; a document is expiring,
so open a task to renew it. Handlers here are plain Python — no model call, no
credit check, no cost that scales with traffic — which is why the shipped
trigger catalog is deterministic everywhere but one entry.

**The registry is the contract with ``fleetmule-core``.** That package ships the
catalog naming these handlers and is released before this one, so it seeds only
what a host declares it can run — and the declaration is derived from
:data:`EVENT_HANDLERS` rather than a second list, or the two drift and a carrier
holds a subscription to something nothing implements.

Every handler flushes and none commits: the run row, the work and the events
all belong to one transaction, so a handler that failed halfway leaves nothing
behind. Every handler is also idempotent, because the relay is at-least-once
and the same event arrives again after any redelivery. That is not a handler-by-handler
discipline here: they all go through ``agent_task_service``, whose partial
unique index on ``(client_id, ai_dedup_key)`` is what actually makes a second
run change nothing.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

import structlog
from fleetmule_core.models.candidate_step_state import CandidateStepState
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.scheduled_task import ScheduledTask
from fleetmule_core.schemas.candidate_readiness import next_action_for
from fleetmule_core.schemas.pipeline import STEP_LABELS
from fleetmule_core.services import agent_task_service, notification_service
from fleetmule_core.services.assignee_resolver import Capability, resolve_assignee
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from src.services import agent_work

logger = structlog.get_logger()

#: What a handler is handed and what it reports back.
#:
#: The count is what the run row records, so it has to mean something a person
#: reading the automations page can act on — "created 1" and "created 0" are
#: different answers about the same event and both are correct.
Handler = Callable[[AsyncSession, "HandlerContext"], Awaitable["HandlerResult"]]


class HandlerResult(dict):
    """A handler's outcome, as the run row stores it."""


class HandlerContext:
    """One event, and the trigger that asked for it."""

    def __init__(
        self, *, event: DomainEvent, task: ScheduledTask, carrier: Carrier
    ) -> None:
        self.event = event
        self.task = task
        self.carrier = carrier


#: The only event that means "the order itself did not go through" (P4R-12 emits it).
ORDER_FAILED_EVENT_TYPE = "screening_order_failed"


async def _candidate(db: AsyncSession, event: DomainEvent) -> Driver | None:
    """The driver an event is about, if it is about one and they still exist."""
    if event.entity_type != "driver" or event.entity_id is None:
        return None
    driver = await db.get(Driver, event.entity_id)
    # An event outlives the row it points at, and a driver deleted between the
    # emit and the dispatch is not an error — there is simply nothing to do.
    if driver is None or driver.client_id != event.client_id:
        return None
    return driver


def _display_name(driver: Driver) -> str:
    name = f"{driver.first_name or ''} {driver.last_name or ''}".strip()
    return name or f"Candidate #{driver.id}"


async def readiness_recompute(db: AsyncSession, ctx: HandlerContext) -> HandlerResult:
    """Refresh what a candidate is waiting on, and record what moved.

    The ungated one, and the one everything else reads. It writes derived state
    and emits transition events; nothing it does is visible to a person, which
    is why it runs whether or not the carrier has turned event agents on —
    keeping the stored readiness current is what makes turning them on later
    show today's transitions instead of a fortnight of them.
    """
    from fleetmule_core.services.hiring_readiness_service import sync_readiness

    driver = await _candidate(db, ctx.event)
    if driver is None:
        return HandlerResult(transitions=0, skipped="no candidate")
    if driver.status == DriverStatus.archived:
        # An archived row is out of the pipeline: recomputing would write
        # readiness for someone nobody is working on (P4R-09).
        return HandlerResult(transitions=0, skipped="archived")

    transitions = await sync_readiness(db, candidate=driver, carrier=ctx.carrier)
    return HandlerResult(
        transitions=len(transitions),
        kinds=sorted({t.kind for t in transitions}),
    )


async def hiring_step_blocked_post(
    db: AsyncSession, ctx: HandlerContext
) -> HandlerResult:
    """Tell the hiring team, and open the work.

    Both halves are keyed, and keyed differently on purpose. The notification's
    key names the crossing, because ``uq_user_notifications_dedup`` has no
    status predicate and a key here is claimed for good. The task's key names
    the *situation* — ``blocked:{driver}:{step}:{reason}`` — because its index
    covers open rows only, so closing the task releases the name and a
    recurrence re-creates the work. Same fact, opposite lifetimes.
    """
    driver = await _candidate(db, ctx.event)
    if driver is None:
        return HandlerResult(notified=0, created=0, skipped="no candidate")

    payload = ctx.event.payload or {}
    step_id = payload.get("step_id")
    reason_code = payload.get("reason_code")
    if not step_id or not reason_code:
        # The event's own payload is what says which step and why. Without
        # both there is no key to write and no sentence to write in the task.
        return HandlerResult(notified=0, created=0, skipped="incomplete payload")

    name = _display_name(driver)
    step_label = STEP_LABELS.get(step_id, step_id.replace("_", " ").title())
    next_action = next_action_for(reason_code)

    state = (
        await db.exec(
            select(CandidateStepState).where(
                col(CandidateStepState.driver_id) == driver.id,
                col(CandidateStepState.step_id) == step_id,
            )
        )
    ).first()
    since = state.since if state is not None else _occurred(ctx.event)

    sent = await notification_service.notify_hiring_step_blocked(
        client_id=ctx.event.client_id,
        driver_id=driver.id,
        candidate_name=name,
        step_label=step_label,
        next_action=next_action,
        since=since,
        step_id=step_id,
        db=db,
    )

    assignment = await agent_work.candidate_assignment(db, driver=driver)
    _task, created = await agent_task_service.create_or_touch(
        db,
        client_id=ctx.event.client_id,
        dedup_key=agent_task_service.blocked_key(driver.id, step_id, reason_code),
        title=f"{name}: {step_label} is blocked",
        description=next_action,
        module="hiring",
        linked_entity_type="driver",
        linked_entity_id=driver.id,
        assignment=assignment,
        source_row=f"domain_event:{ctx.event.id}",
    )

    if state is not None and sent:
        # Stamped by whoever does the telling, not by the sync — the sync
        # detects transitions and has no opinion about who hears. Only when
        # somebody actually was told: a carrier with nobody on it stays
        # unstamped, because the stamp is what a later nudge reads to decide
        # whether to speak up.
        state.last_notified_at = datetime.now(UTC)
        db.add(state)
        # Flushed rather than left pending. Every handler here writes through
        # services that flush their own work, and one that did not would have
        # its only write silently dropped by any caller that re-read the row
        # before committing.
        await db.flush()

    return HandlerResult(notified=len(sent), created=int(created))


async def document_renewal_task(db: AsyncSession, ctx: HandlerContext) -> HandlerResult:
    """Open a task to renew a document that is running out."""
    document_id = ctx.event.entity_id
    if ctx.event.entity_type != "document" or document_id is None:
        return HandlerResult(created=0, skipped="not a document event")

    label = ctx.event.entity_name or f"Document #{document_id}"
    assignment = await resolve_assignee(
        db,
        carrier_id=ctx.event.client_id,
        entity_type="document",
        entity_id=document_id,
        capability=Capability.documents,
    )
    _task, created = await agent_task_service.create_or_touch(
        db,
        client_id=ctx.event.client_id,
        dedup_key=f"doc_renewal:{document_id}",
        title=f"Renew {label}",
        description=(
            "This document is approaching its expiry date. Obtain the renewed "
            "version and upload it."
        ),
        module="documents",
        linked_entity_type="document",
        linked_entity_id=document_id,
        assignment=assignment,
        source_row=f"domain_event:{ctx.event.id}",
    )
    return HandlerResult(created=int(created))


async def candidate_stall_task(db: AsyncSession, ctx: HandlerContext) -> HandlerResult:
    """Open a task to chase a candidate who has stopped moving.

    Opening work, not sending a message. Reaching out to a driver on the
    platform's own initiative is a decision with an approval in front of it,
    and that approval does not exist yet — so this puts it on somebody's list
    and lets them decide.
    """
    driver = await _candidate(db, ctx.event)
    if driver is None:
        return HandlerResult(created=0, skipped="no candidate")

    payload = ctx.event.payload or {}
    step_id = payload.get("step_id") or "pipeline"
    days = payload.get("days_blocked")
    name = _display_name(driver)
    step_label = STEP_LABELS.get(step_id, step_id.replace("_", " ").title())

    year, week, _ = _occurred(ctx.event).isocalendar()
    assignment = await agent_work.candidate_assignment(db, driver=driver)
    _task, created = await agent_task_service.create_or_touch(
        db,
        client_id=ctx.event.client_id,
        dedup_key=f"stall:{driver.id}:{step_id}:{year}-W{week:02d}",
        title=f"Reach out to {name}",
        description=(
            f"{name} has been stuck on {step_label} for "
            f"{days if days is not None else 'several'} days. Make contact and "
            f"find out what is holding it up."
        ),
        module="hiring",
        linked_entity_type="driver",
        linked_entity_id=driver.id,
        assignment=assignment,
        source_row=f"domain_event:{ctx.event.id}",
    )
    return HandlerResult(created=int(created))


async def order_failed_task(db: AsyncSession, ctx: HandlerContext) -> HandlerResult:
    """Open a task when a screening order comes back unusable.

    Carries the provider's own reason where the event has one: "the MVR order
    failed" sends somebody looking, and "the MVR order failed: invalid license
    number" tells them what to fix.

    Acts **only** on ``screening_order_failed``. The ``*_completed`` events this
    trigger was first subscribed to carry ``passed=False`` for a *flagged*
    result (MVR "consider", Clearinghouse "prohibited") — the order succeeded
    and ``screening_ai_review`` owns the review task — so treating them as a
    failed order told recruiters to re-run an order that had worked (P4R-02).
    P4R-12 emits that event for the real failures (MVR webhook cancelled/error
    and poll error, Starpoint TTL expiry, a PSP error, a Clearinghouse check
    that errored out, a provider-stage failure on the order routes), and those
    open the task. The cancelled/expired ones still also send the old "flagged"
    bell for now. The ENG-952 licence-mismatch refusal is a separate case
    (``screening_order_refused``, H-062) and is not handled here.
    """
    if ctx.event.event_type != ORDER_FAILED_EVENT_TYPE:
        return HandlerResult(
            created=0, skipped="screening result event, not an order failure"
        )

    driver = await _candidate(db, ctx.event)
    if driver is None:
        return HandlerResult(created=0, skipped="no candidate")

    payload = ctx.event.payload or {}
    screening = payload.get("screening_type") or ctx.event.event_type.replace(
        "_completed", ""
    )
    reason = payload.get("reason_code")
    name = _display_name(driver)
    # The reason codes carry their own next action, and that is what every
    # other surface says about the same code — writing a second sentence here
    # is how the screen and the task start disagreeing.
    detail = next_action_for(reason) if reason else ""

    assignment = await agent_work.candidate_assignment(db, driver=driver)
    _task, created = await agent_task_service.create_or_touch(
        db,
        client_id=ctx.event.client_id,
        # Keyed on the failure, not the event that reported it: the same order
        # failing again for the same reason is the same problem, and the index
        # covers open rows only, so closing the task lets a later recurrence
        # create fresh work. Putting ``event.id`` in the key would make every
        # retry its own task — three failed attempts, three identical things on
        # somebody's list.
        dedup_key=agent_task_service.order_failed_key(driver.id, screening, reason),
        title=f"{name}: {screening.upper()} order failed",
        description=(
            f"The {screening.upper()} order for {name} came back unusable."
            + (f" {detail}" if detail else " Re-run the order.")
        ),
        module="hiring",
        linked_entity_type="driver",
        linked_entity_id=driver.id,
        assignment=assignment,
        source_row=f"domain_event:{ctx.event.id}",
    )
    return HandlerResult(created=int(created))


def _occurred(event: DomainEvent) -> datetime:
    value = event.occurred_at
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


#: The handlers this host can run, by the name a trigger's config carries.
#:
#: ``fleetmule-core``'s catalog is seeded against ``frozenset(EVENT_HANDLERS)``,
#: so a name here is what makes the matching subscription seedable — and a
#: catalog entry naming a handler absent from this dict is simply not seeded
#: rather than seeded broken.
EVENT_HANDLERS: dict[str, Handler] = {
    "readiness_recompute": readiness_recompute,
    "hiring_step_blocked_post": hiring_step_blocked_post,
    "document_renewal_task": document_renewal_task,
    "candidate_stall_task": candidate_stall_task,
    "order_failed_task": order_failed_task,
}
