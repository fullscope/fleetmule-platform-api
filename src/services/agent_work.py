"""Turning what the platform notices into owned, assigned work.

The core service decides *whether* a task exists and keeps that idempotent.
This module decides the two things that need platform context: **who** it goes
to, and **which** of the things this API sees are worth creating work for.

Everything here is gated per carrier and safe to re-run: a sweep and a post-save
hook can both fire for the same candidate in the same second, and the second one
changes nothing.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.driver import Driver
from fleetmule_core.schemas.candidate_readiness import ReadinessReason
from fleetmule_core.services import agent_task_service, candidate_readiness_service
from fleetmule_core.services.assignee_resolver import (
    Assignment,
    capability_for_driver,
    resolve_assignee,
)
from fleetmule_core.services.assistant_settings import is_agent_tasks_enabled
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

logger = structlog.get_logger(__name__)

#: Only reasons the carrier itself can act on become assigned work. A reason
#: owned by the driver, the provider or us is real, and it is still on the
#: readiness answer — it just is not something to put on a carrier employee's
#: to-do list, where it would sit unactionable until somebody closed it unread.
_ASSIGNABLE_OWNER = "carrier"

#: Step token for reasons that belong to no step — a carrier-level fact such
#: as a past-due balance. Fixed rather than derived, so the key is stable.
_CARRIER_LEVEL_STEP = "carrier"

_BLOCKED_TASK_MODULE = "hiring"
_SCREENING_TASK_MODULE = "hiring"


async def candidate_assignment(db: AsyncSession, *, driver: Driver) -> Assignment:
    """Who owns work about this candidate: the core resolver's answer (P4R-11).

    The candidate's recruiter is the explicit owner while still an eligible
    member; otherwise the resolver walks last human actor, the hiring owner
    role (``recruiter``), ``carrier_admin`` and ``carrier_owner``. This replaces
    the module's own last-actor-or-owner rule: there is one rule now, in core,
    and it records why it chose (``Task.assignment_reason``).
    """
    return await resolve_assignee(
        db,
        carrier_id=driver.client_id,
        entity_type="candidate",
        entity_id=driver.id,
        capability=await capability_for_driver(db, driver),
        explicit_owner_ids=(
            [driver.recruiter_user_id] if driver.recruiter_user_id is not None else None
        ),
    )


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
    """
    if not is_agent_tasks_enabled(carrier.settings):
        return {"created": 0, "closed": 0, "capped": 0}

    carrier_id = carrier.id
    if carrier_id is None:
        return {"created": 0, "closed": 0, "capped": 0}

    # A sweep, or a caller naming its own candidates? The answer decides whose
    # work this run may close, so it is read before *candidates* is filled in.
    is_full_sweep = candidates is None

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
    if not candidates and not is_full_sweep:
        return {"created": 0, "closed": 0, "capped": 0}

    # Every open blocked-task key this carrier holds, in one query, grouped by
    # driver once. Asking per candidate would be a query each, and a sweep sees
    # every candidate.
    held_all = await agent_task_service.open_keys_with_prefix(
        db, client_id=carrier_id, prefix="blocked:"
    )
    held_by_driver: dict[int, set[str]] = {}
    for key in held_all:
        driver_id = _driver_id_of(key)
        if driver_id is not None:
            held_by_driver.setdefault(driver_id, set()).add(key)

    created = capped = 0
    wanted_all: set[str] = set()
    considered: set[int] = set()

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

    for candidate in candidates:
        if candidate.id is None:
            continue
        considered.add(candidate.id)
        readiness = candidate_readiness_service.evaluate(
            candidate,
            facts.get(candidate.id, candidate_readiness_service.CandidateFacts()),
            context,
            owner=_ASSIGNABLE_OWNER,
        )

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
        }
        wanted_all |= set(wanted)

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

        assignment = await candidate_assignment(db, driver=candidate)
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
                assignment=assignment,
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
        key for key in held_all - wanted_all if _driver_id_of(key) in considered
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

    assignment = await candidate_assignment(db, driver=driver)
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
        assignment=assignment,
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


def _driver_id_of(key: str) -> int | None:
    """The driver id embedded in a ``blocked:{driver_id}:...`` key.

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
