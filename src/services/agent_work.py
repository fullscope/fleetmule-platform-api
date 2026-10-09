"""Turning what the platform notices into owned, assigned work.

The core service decides *whether* a task exists and keeps that idempotent.
This module decides the two things that need platform context: **who** it goes
to, and **which** of the things this API sees are worth creating work for.

Everything here is gated per carrier and safe to re-run: a sweep and a post-save
hook can both fire for the same candidate in the same second, and the second one
changes nothing.
"""

from __future__ import annotations

from datetime import datetime

import structlog
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import carrier_owner_ids
from fleetmule_core.schemas.candidate_readiness import (
    CandidateReadiness,
    ReadinessReason,
)
from fleetmule_core.services import agent_task_service, candidate_readiness_service
from fleetmule_core.services.assistant_settings import is_agent_tasks_enabled
from fleetmule_core.services.hiring_readiness_service import BLOCKED_STATUSES
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, desc, select

logger = structlog.get_logger(__name__)

#: Only reasons the carrier itself can act on become assigned work. A reason
#: owned by the driver, the provider or us is real, and it is still on the
#: readiness answer — it just is not something to put on a carrier employee's
#: to-do list, where it would sit unactionable until somebody closed it unread.
_ASSIGNABLE_OWNER = "carrier"

#: Step token for reasons that belong to no step — a carrier-level fact such
#: as a past-due balance. Fixed rather than derived, so the key is stable.
_CARRIER_LEVEL_STEP = "carrier"

#: How far back to look for a human to hand the work to. Bounded because the
#: answer is "who last dealt with this person", not "who ever touched them" —
#: and a candidate with a long history should not cost a long scan to answer it.
_RECENT_ACTORS_CONSIDERED = 10

_BLOCKED_TASK_MODULE = "hiring"
_SCREENING_TASK_MODULE = "hiring"

#: The open-work families this reconciliation closes when their reason clears.
#: ``blocked:`` is opened here and by the ``hiring_step_blocked_post`` event
#: handler; ``stall:`` only by the ``candidate_stall_task`` handler.
_BLOCKED_PREFIX = "blocked:"
_STALL_PREFIX = "stall:"

#: The step a stall task names when its event carried none.
_STALL_ANY_STEP = "pipeline"


def stall_key(driver_id: int, step_id: str, at: datetime) -> str:
    """Key for "reach out to this candidate, stuck on this step, this week".

    One per ISO week, matching the stall event's own key: a candidate stuck for
    a fortnight is chased again rather than once in their life. Built here so
    the handler that opens the task and the sweep that closes it cannot spell
    it two ways.
    """
    year, week, _ = at.isocalendar()
    return f"{_STALL_PREFIX}{driver_id}:{step_id}:{year}-W{week:02d}"


def stall_key_prefix(driver_id: int) -> str:
    """Prefix matching every stall key for a driver."""
    return f"{_STALL_PREFIX}{driver_id}:"


async def close_work_for_departed(
    db: AsyncSession, *, client_id: int, driver_id: int
) -> list[int]:
    """Close every blocked and stall task about a driver who left the pipeline.

    Hired, archived or rejected: nobody is working the candidate any more, so
    neither "unblock them" nor "reach out to them" will be actioned.
    """
    closed: list[int] = []
    for prefix in (
        agent_task_service.blocked_key_prefix(driver_id),
        stall_key_prefix(driver_id),
    ):
        closed += await agent_task_service.close_by_key_prefix(
            db, client_id=client_id, prefix=prefix, reason="left_pipeline"
        )
    return closed


async def resolve_assignee_ids(
    db: AsyncSession,
    *,
    driver: Driver,
    carrier: Carrier,
    owner_ids: list[int] | None = None,
) -> list[int]:
    """Who should own work about this candidate.

    The last human to act on the candidate, when they still hold a role on this
    carrier; otherwise whoever holds ``carrier_owner`` there. An unassigned task
    is the "reminder #19 with no owner" this whole workstream exists to stop, so
    the fallback matters as much as the preference.

    The fallback resolves through ``carrier_owner_ids``, which reads the
    **role**. ``Carrier.owner_id`` is only written by an ownership *transfer*;
    the seed path behind ``POST /carriers`` writes the role row and leaves that
    column NULL, so most carriers have an owner by role and no ``owner_id`` at
    all. Reading the column alone would leave their work unassigned while
    looking correct.

    *owner_ids* lets a caller that already resolved the carrier's owners pass
    them in; a sweep would otherwise repeat that query for every candidate whose
    last actor no longer qualifies.

    Two details about the activity row this reads, both of which make the naive
    version wrong. ``CandidateActivity.actor_id`` is a **string** column, not a
    user foreign key — it holds ``str(user.id)`` for human actions and ``None``
    for the assistant's own, so it needs parsing and cannot be trusted to be
    numeric. And the row carries no ``client_id``: it is scoped only through the
    driver, so the membership check below is what stops work being assigned to
    somebody who has since left this carrier — or never belonged to it.
    """
    if driver.id is not None:
        result = await db.exec(
            select(CandidateActivity.actor_id)
            .where(
                CandidateActivity.driver_id == driver.id,
                col(CandidateActivity.actor_id).is_not(None),
            )
            .order_by(desc(CandidateActivity.created_at), desc(CandidateActivity.id))
            .limit(_RECENT_ACTORS_CONSIDERED)
        )
        # Parse first, then check membership for all of them in one query.
        # Checking as we go would be a query per actor, inside a loop that is
        # itself per candidate — up to eleven round trips to answer "who?" for
        # one person.
        recent = list(dict.fromkeys(filter(None, map(_as_user_id, result.all()))))
        if recent:
            members = await _members_among(db, user_ids=recent, carrier_id=carrier.id)
            for user_id in recent:
                if user_id in members:
                    return [user_id]

    owners = (
        owner_ids if owner_ids is not None else await carrier_owner_ids(db, carrier.id)
    )
    if owners:
        return list(owners)

    if carrier.owner_id is not None:
        return [carrier.owner_id]

    logger.warning(
        "agent_work.no_assignee",
        client_id=carrier.id,
        driver_id=driver.id,
        reason="no recent member acted on this candidate and the carrier has no owner",
    )
    return []


def _as_user_id(raw: str | None) -> int | None:
    """Parse an activity actor into a user id, or ``None`` when it is not one.

    Non-numeric values are not a crash: the column is free text and has held
    other things. A value that is not a user id simply is not an assignee.
    """
    if not raw:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


async def _members_among(
    db: AsyncSession, *, user_ids: list[int], carrier_id: int
) -> set[int]:
    """Which of *user_ids* still hold any role on *carrier_id*."""
    if not user_ids:
        return set()
    result = await db.exec(
        select(UserCarrierRole.user_id).where(
            col(UserCarrierRole.user_id).in_(user_ids),
            UserCarrierRole.carrier_id == carrier_id,
        )
    )
    return set(result.all())


async def sync_blocked_candidate_tasks(
    db: AsyncSession,
    *,
    carrier: Carrier,
    candidates: list[Driver] | None = None,
    cap: int = agent_task_service.DEFAULT_PER_RUN_CAP,
) -> dict[str, int]:
    """Reconcile a carrier's blocked candidates with the tasks that own them.

    Pass *candidates* to reconcile just those. Omit it to sweep the carrier,
    which is what the daily run does. Both take the same path, so the two
    cannot disagree about what "blocked" means or produce two tasks for one
    candidate.

    **A sweep also closes work for candidates who have left the pipeline.**
    ``_all_pipeline_candidates`` returns only non-archived candidates in a
    hiring stage, so the moment somebody is hired, archived or rejected they
    stop being returned — and a close pass that only considers the candidates
    it evaluated can never reach their tasks again. What is left behind is
    assigned, permanently open work about a person nobody is hiring any more,
    which is the failure this module exists to prevent rather than cause. A
    sweep has looked at the whole pipeline by definition, so any blocked key it
    holds for a driver outside that set belongs to somebody who has left, and
    closing it is safe. A single-candidate call has not, so it still closes
    only that candidate's own keys.

    Only carrier-owned reasons become work; see :data:`_ASSIGNABLE_OWNER`.

    **Only creating is gated on ``assistant.agent_tasks_enabled``; closing is
    not.** Blocked and stall tasks are also opened by the event handlers, which
    answer to ``event_agents_enabled`` instead, and this is the only thing that
    closes them while the candidate stays in the pipeline. Gating the close on
    the creation switch left a carrier with event agents on and agent tasks off
    — the default — holding every such task open for good. Closing work whose
    reason has cleared is never a decision anybody needs to opt into. With the
    switch off a run evaluates only the candidates it holds work for, and a
    carrier holding none costs the two key lookups and nothing else.
    """
    zero = {"created": 0, "closed": 0, "capped": 0}
    carrier_id = carrier.id
    if carrier_id is None:
        return zero

    may_create = is_agent_tasks_enabled(carrier.settings)

    # A sweep, or a caller naming its own candidates? The answer decides whose
    # work this run may close, so it is read before *candidates* is filled in.
    is_full_sweep = candidates is None

    # Every open blocked- and stall-task key this carrier holds, grouped by
    # driver once. Asking per candidate would be a query each, and a sweep sees
    # every candidate.
    held_all = await agent_task_service.open_keys_with_prefix(
        db, client_id=carrier_id, prefix=_BLOCKED_PREFIX
    ) | await agent_task_service.open_keys_with_prefix(
        db, client_id=carrier_id, prefix=_STALL_PREFIX
    )
    if not may_create and not held_all:
        # Nothing to create and nothing to close.
        return zero
    held_by_driver: dict[int, set[str]] = {}
    for key in held_all:
        driver_id = _driver_id_of(key)
        if driver_id is not None:
            held_by_driver.setdefault(driver_id, set()).add(key)

    if candidates is None:
        stmt = await _all_pipeline_candidates(db, carrier_id)
        candidates = list((await db.exec(stmt)).all())
    # ``client_id`` as well as ``id``: *candidates* is a public parameter and
    # nothing upstream checks it. ``load_candidate_facts`` is carrier-scoped, so
    # a driver from another carrier would not raise — it would evaluate against
    # empty facts and create a task under *this* carrier whose linked entity
    # points into the other one. Dropped here rather than trusted.
    candidates = [
        c for c in candidates if c.id is not None and c.client_id == carrier_id
    ]
    if not may_create:
        # There is nothing to create, so only a candidate holding work has
        # anything to reconcile.
        candidates = [c for c in candidates if c.id in held_by_driver]
    if not candidates and not is_full_sweep:
        return zero

    created = capped = 0
    # Every key that still describes a live block, whoever owns the reason —
    # the close pass below keeps exactly these.
    still_held: set[str] = set()
    considered: set[int] = set()
    owner_ids: list[int] = []

    # Everything below this point is about *creating* work, and a sweep of a
    # carrier whose pipeline is empty has none to create — but it may well have
    # tasks to close, which is the whole point of getting this far. So the
    # per-carrier lookups are paid for only when there is something to evaluate.
    if candidates:
        # Per-carrier, resolved once — not once per candidate.
        context = await candidate_readiness_service.resolve_carrier_context(
            db, carrier_id
        )
        facts = await candidate_readiness_service.load_candidate_facts(
            db, client_id=carrier_id, driver_ids=[c.id for c in candidates if c.id]
        )

        if may_create:
            # Who owns work here when the candidate has no recent human actor.
            # One lookup for the carrier, not one per candidate that falls back
            # to it.
            owner_ids = await carrier_owner_ids(db, carrier_id)
            if not owner_ids:
                logger.warning(
                    "agent_work.no_carrier_owner",
                    client_id=carrier_id,
                    reason=(
                        "carrier has no carrier_owner; work falls back to unassigned"
                    ),
                )

    for candidate in candidates:
        if candidate.id is None:
            continue
        considered.add(candidate.id)
        # Unfiltered: what may be *closed* depends on every reason still
        # blocking the candidate, not only the carrier's own. The event handler
        # opens work for any owner's reason, and filtering here closed it while
        # the block it describes was still in place.
        readiness = candidate_readiness_service.evaluate(
            candidate,
            facts.get(candidate.id, candidate_readiness_service.CandidateFacts()),
            context,
        )
        still_held |= _live_keys(candidate.id, readiness)
        if not may_create:
            continue

        wanted = {
            # ``reason.step`` is the whole key's stability. Every reason that
            # belongs to a step carries one — including the two pre-pipeline
            # checks — and the ones that do not are carrier-level facts, which
            # get a fixed token rather than borrowing whatever step is next.
            # Borrowing it means the key moves as the pipeline moves, so an
            # unchanged reason closes one task and opens an identical one.
            agent_task_service.blocked_key(
                candidate.id, reason.step or _CARRIER_LEVEL_STEP, reason.code
            ): reason
            for reason in readiness.blocked_reasons
            if reason.owner == _ASSIGNABLE_OWNER
        }

        held = held_by_driver.get(candidate.id, set())

        missing = sorted(set(wanted) - held)
        if not missing:
            continue

        # Counted and skipped before the assignee lookup: once capped, resolving
        # who would have owned work this run will not create is two queries per
        # candidate for an answer nothing reads.
        if created >= cap:
            capped += len(missing)
            continue

        assignee_ids = await resolve_assignee_ids(
            db, driver=candidate, carrier=carrier, owner_ids=owner_ids
        )
        for key in missing:
            if created >= cap:
                capped += 1
                continue
            reason = wanted[key]
            _, was_created = await agent_task_service.create_or_touch(
                db,
                client_id=carrier_id,
                dedup_key=key,
                title=f"{_display_name(candidate)}: {reason.next_action}",
                description=_blocked_description(candidate, reason),
                module=_BLOCKED_TASK_MODULE,
                linked_entity_type="driver",
                linked_entity_id=candidate.id,
                assignee_ids=assignee_ids,
                source_row=f"driver:{candidate.id}",
            )
            if was_created:
                created += 1

    # Closed in one pass at the end, and only for the candidates this run
    # actually looked at: a single-candidate call must not close work belonging
    # to everyone else simply because it did not consider them.
    #
    # A sweep looked at the whole pipeline, so "did not consider them" means
    # something different there — it means the driver is not in the pipeline at
    # all any more. Hired, archived, rejected: whichever it was, nobody is
    # working the candidate and the task is not going to be actioned. Adding
    # those drivers here is what lets the close pass reach them; without it
    # their keys are in ``held_all`` forever and no other path closes them.
    if is_full_sweep:
        considered |= set(held_by_driver)

    stale = sorted(
        key
        for key in held_all
        if _driver_id_of(key) in considered and not _is_live(key, still_held)
    )
    closed = len(
        await agent_task_service.close_by_keys(
            db, client_id=carrier_id, keys=stale, reason="reason_cleared"
        )
    )

    if created or closed or capped:
        logger.info(
            "agent_work.blocked_sync",
            client_id=carrier_id,
            created=created,
            closed=closed,
            capped=capped,
        )
    return {"created": created, "closed": closed, "capped": capped}


async def create_flagged_screening_task(
    db: AsyncSession,
    *,
    driver: Driver,
    screening_type: str,
    document_id: int | None,
    summary: str | None,
) -> bool:
    """Owned work for a screening the review flagged. Returns whether it created.

    ``document_id`` is required, and its absence means no task rather than a
    key with a placeholder in it. Two reasons, and both matter: the report is
    the provable source row this is allowed to be created from, and a key like
    ``screen:42:mvr:None`` collapses every document-less flag for that driver
    onto one row, so the second one would silently never appear.
    """
    if driver.id is None:
        return False

    if document_id is None:
        # Said out loud rather than skipped quietly. Only MVR and PSP carry a
        # report-document FK on the driver, so a flagged CDL or Clearinghouse
        # review arrives here with nothing behind it — and a silent return is
        # indistinguishable from "there was nothing to flag". Widening this
        # means giving those screenings a source row to point at, not giving
        # the key a placeholder.
        logger.info(
            "agent_work.flagged_screening_without_document",
            client_id=driver.client_id,
            driver_id=driver.id,
            screening_type=screening_type,
            reason="no report document to key the task on; no task created",
        )
        return False

    carrier = await Carrier.find(db, driver.client_id)
    if carrier is None or not is_agent_tasks_enabled(carrier.settings):
        return False

    assignee_ids = await resolve_assignee_ids(db, driver=driver, carrier=carrier)
    _, created = await agent_task_service.create_or_touch(
        db,
        client_id=driver.client_id,
        dedup_key=agent_task_service.screening_key(
            driver.id, screening_type, document_id
        ),
        title=f"Review flagged {screening_type.upper()} for {_display_name(driver)}",
        description=(
            summary
            or f"The {screening_type.upper()} review flagged this result for a human."
        ),
        module=_SCREENING_TASK_MODULE,
        linked_entity_type="driver",
        linked_entity_id=driver.id,
        assignee_ids=assignee_ids,
        source_row=f"document:{document_id}",
    )
    return created


async def _all_pipeline_candidates(db: AsyncSession, carrier_id: int):
    """The candidates a sweep considers: in the pipeline, not archived."""
    from fleetmule_core.services import hiring_service

    return await hiring_service.list_for_client(db, client_id=carrier_id)


async def pipeline_candidate(
    db: AsyncSession, *, carrier_id: int, driver_id: int
) -> Driver | None:
    """One driver, if a sweep would consider them — otherwise ``None``.

    The same statement :func:`_all_pipeline_candidates` builds, narrowed to a
    single id, rather than a second copy of "is this candidate live". The
    predicate lives in ``hiring_service.list_for_client`` and is not simple
    (archived, plus five hiring statuses); re-stating it here would give the
    single-candidate path and the sweep two answers to the same question, and
    they would disagree the first time a stage is added.

    ``None`` is the interesting answer: it means the driver has been hired,
    archived or rejected, so their blocked tasks are about somebody nobody is
    working on and should be closed rather than refreshed.
    """
    stmt = await _all_pipeline_candidates(db, carrier_id)
    result = await db.exec(stmt.where(col(Driver.id) == driver_id))
    return result.first()


def _live_keys(driver_id: int, readiness: CandidateReadiness) -> set[str]:
    """Every blocked and stall key that still describes *readiness*.

    A blocked key is spelled two ways for one live block, and both are kept.
    This module keys on the reason as ``blocked_reasons`` reports it, where a
    carrier-level reason has no step (:data:`_CARRIER_LEVEL_STEP`). The
    ``hiring_step_blocked_post`` handler keys on the step that moved and its
    headline reason, so the same past-due balance there is filed under the
    step it blocks. Keeping only the first spelling closed the handler's task
    while the balance was still unpaid.

    A stall key is live while its step is still stopped, whatever week it was
    opened in, so it is returned as the prefix before the week; see
    :func:`_is_live`. One naming no step is about the candidate as a whole, and
    is live while any step is.
    """
    keys = {
        agent_task_service.blocked_key(
            driver_id, reason.step or _CARRIER_LEVEL_STEP, reason.code
        )
        for reason in readiness.blocked_reasons
    }
    stopped = [step for step in readiness.steps if step.status in BLOCKED_STATUSES]
    for step in stopped:
        keys |= {
            agent_task_service.blocked_key(driver_id, step.id, reason.code)
            for reason in step.reasons
        }
    keys |= {f"{stall_key_prefix(driver_id)}{step.id}:" for step in stopped}
    if stopped:
        keys.add(f"{stall_key_prefix(driver_id)}{_STALL_ANY_STEP}:")
    return keys


def _is_live(key: str, live: set[str]) -> bool:
    """Whether a held *key* is among the *live* ones :func:`_live_keys` built."""
    if key.startswith(_STALL_PREFIX):
        return f"{key.rsplit(':', 1)[0]}:" in live
    return key in live


def _driver_id_of(key: str) -> int | None:
    """The driver id embedded in a ``blocked:`` or ``stall:{driver_id}:...`` key.

    Keys are built by :func:`agent_task_service.blocked_key`, so the shape is
    known; a value that does not parse is simply not one of this run's
    candidates and is left alone.
    """
    parts = key.split(":")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def _display_name(driver: Driver) -> str:
    name = " ".join(p for p in (driver.first_name, driver.last_name) if p).strip()
    return name or f"Candidate {driver.id}"


def _blocked_description(driver: Driver, reason: ReadinessReason) -> str:
    lines = [
        f"{_display_name(driver)} is blocked: {reason.next_action}",
        "",
        f"Reason: {reason.code}",
    ]
    if reason.step:
        lines.append(f"Step: {reason.step}")
    if reason.detail:
        lines.append(reason.detail)
    return "\n".join(lines)
