"""Service for creating termination follow-up tasks.

When a driver is terminated, two tracked follow-up tasks are automatically
created:
  1. AP / Final-pay closeout task
  2. Insurance-removal task

Both tasks are linked to the driver via ``linked_entity_type="driver"`` /
``linked_entity_id=driver_id`` and tagged with ``module="driver_ops"``.

Creation is idempotent via ``ai_dedup_key``: if the driver has already been
terminated (and tasks created), a second call will not create duplicate tasks.

Both tasks are always assigned (P4R-06). Interim rule until the core assignee
resolver lands (P4R-10/11): the terminating user while they still hold a role on
the carrier, otherwise the carrier owners. Each assignee is notified with a
keyed ``task_assigned``. The tasks keep ``created_source=ai_agent`` and
``created_by=None`` (``agent_task_service.create_or_touch`` sets both): relabelling
them is a pending product decision (00-PLAN section 11) and the auto-close
helpers only see ``ai_agent`` tasks.

Both calls are non-fatal: exceptions are logged and swallowed so that the
enclosing termination transaction always succeeds.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.task import Task, TaskPriority
from fleetmule_core.services import agent_task_service
from fleetmule_core.services.assignee_resolver import Capability, resolve_assignee
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger(__name__)

# Module tag used on auto-created termination tasks so they appear in the
# driver_ops task view and can be filtered separately from general tasks.
_TERMINATION_TASK_MODULE = "driver_ops"

# Dedup-key prefixes — must stay stable; changing them would re-create tasks
# on terminated drivers that already have tasks.
_DEDUP_KEY_AP = "driver:termination:ap_followup:driver:{driver_id}"
_DEDUP_KEY_INSURANCE = "driver:termination:insurance_followup:driver:{driver_id}"


async def create_termination_followup_tasks(
    db: AsyncSession,
    *,
    driver: Driver,
    actor_id: int | None = None,
) -> None:
    """Create AP and insurance-removal follow-up tasks for a terminated driver.

    Created through ``agent_task_service.create_or_touch`` (race-safe, audited)
    and assigned to ``actor_id`` if still a carrier member, else the carrier
    owners; each assignee is notified once.

    Idempotent: if a task with the same ``ai_dedup_key`` already exists for
    this carrier (open or closed), a second call silently skips creation. This
    prevents duplicates when a driver is terminated more than once.

    Non-fatal: each task creation is wrapped in its own
    try/except so that a DB error on one task does not prevent the other, and
    neither blocks the termination response.
    """
    driver_full_name = f"{driver.first_name} {driver.last_name}"
    client_id = driver.client_id
    driver_id = driver.id

    ap_dedup_key = _DEDUP_KEY_AP.format(driver_id=driver_id)
    insurance_dedup_key = _DEDUP_KEY_INSURANCE.format(driver_id=driver_id)

    # AP / Final-pay closeout task
    await _create_task_if_not_exists(
        db,
        client_id=client_id,
        driver_id=driver_id,
        actor_id=actor_id,
        dedup_key=ap_dedup_key,
        title=f"Final pay / AP closeout — {driver_full_name}",
        description=(
            f"Driver {driver_full_name} has been terminated. "
            "Complete final pay processing and accounts-payable closeout: "
            "verify last paycheck, expense reimbursements, and any outstanding "
            "advances or deductions before closing the driver account."
        ),
        priority=TaskPriority.high,
    )

    # Insurance-removal task
    await _create_task_if_not_exists(
        db,
        client_id=client_id,
        driver_id=driver_id,
        actor_id=actor_id,
        dedup_key=insurance_dedup_key,
        title=f"Remove {driver_full_name} from insurance policy",
        description=(
            f"Driver {driver_full_name} has been terminated. "
            "Contact the insurance carrier to remove this driver from all "
            "active policies (liability, physical damage, cargo, workers' comp). "
            "Obtain written confirmation of removal for the file."
        ),
        priority=TaskPriority.high,
    )


async def _create_task_if_not_exists(
    db: AsyncSession,
    *,
    client_id: int,
    driver_id: int,
    actor_id: int | None,
    dedup_key: str,
    title: str,
    description: str,
    priority: TaskPriority,
) -> None:
    """Create a follow-up task unless one with the same dedup key already exists.

    Wrapped in try/except — any exception is logged and swallowed.
    """
    try:
        # Idempotency check: skip if task already exists for this dedup key.
        existing_stmt = select(Task).where(
            Task.client_id == client_id,
            Task.ai_dedup_key == dedup_key,
        )
        existing_result = await db.exec(existing_stmt)
        if existing_result.first() is not None:
            logger.info(
                "termination_followup_task_already_exists",
                dedup_key=dedup_key,
                client_id=client_id,
                driver_id=driver_id,
            )
            return

        # The terminating user is the explicit owner while still eligible on
        # the carrier; otherwise the resolver (driver's last actor, carrier
        # admin, owner). ``create_or_touch`` creates the task in its own
        # savepoint and tells each assignee once, so a failing task or
        # notification leaves the termination in the caller's transaction intact.
        assignment = await resolve_assignee(
            db,
            carrier_id=client_id,
            entity_type="driver",
            entity_id=driver_id,
            capability=Capability.general,
            explicit_owner_ids=[actor_id] if actor_id is not None else None,
        )
        task, created = await agent_task_service.create_or_touch(
            db,
            client_id=client_id,
            dedup_key=dedup_key,
            title=title,
            description=description,
            module=_TERMINATION_TASK_MODULE,
            linked_entity_type="driver",
            linked_entity_id=driver_id,
            assignment=assignment,
            priority=priority,
            source_row=f"driver:{driver_id}:terminated",
        )
        assignee_ids = task.assignee_ids

        if not assignee_ids:
            logger.warning(
                "termination_followup_task_unassigned_no_owner",
                task_id=task.id,
                client_id=client_id,
                driver_id=driver_id,
            )
        logger.info(
            "termination_followup_task_created"
            if created
            else "termination_followup_task_already_exists",
            task_id=task.id,
            dedup_key=dedup_key,
            client_id=client_id,
            driver_id=driver_id,
            assignee_ids=assignee_ids,
        )
    except Exception:
        logger.exception(
            "termination_followup_task_creation_failed",
            dedup_key=dedup_key,
            client_id=client_id,
            driver_id=driver_id,
        )
