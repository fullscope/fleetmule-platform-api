"""The compliance-reminder setup page: what a carrier can be reminded about.

Mounted at ``/carriers/{client_id}/compliance-reminders`` rather than under
``scheduled-tasks``, for two reasons.

The first is mechanical: the scheduled-tasks router already carries
``GET /{scheduled_task_id}``, and a sibling path registered after it is matched
by that route first — ``/compliance-reminders`` would answer 422 about an
unparseable integer and never reach the handler here.

The second is the rule this whole module exists for. **This router carries no
``agent:*`` tag**, which is the only thing that keeps these routes off the
assistant's tool surface: the agent acts *as the signed-in user*, so no
permission check can tell it apart from the person. A compliance reminder is a
recurring outbound message, and starting one is a decision a human makes — the
same argument the daily brief's enablement route is built on. The generic
scheduled-task update route cannot be used as a way around it: these rows are
``is_system``, and that route allows a system row's ``status`` and nothing
else, so the lead time is only reachable here.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.constants.compliance_reminders import BY_ID, CATALOG
from fleetmule_core.models.scheduled_task import ScheduledTask, ScheduledTaskStatus
from fleetmule_core.schemas.compliance_reminder import ComplianceReminderConfig
from fleetmule_core.services.compliance_reminder_catalog import (
    arm,
    existing_reminders,
)

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.compliance_reminder import (
    ComplianceReminderRead,
    ComplianceReminderUpdate,
)

router = APIRouter()

logger = structlog.get_logger(__name__)


def _to_read(preset, task: ScheduledTask) -> ComplianceReminderRead:
    config = ComplianceReminderConfig.model_validate(task.config or {})
    return ComplianceReminderRead(
        preset_id=preset.preset_id,
        name=preset.name,
        description=preset.description,
        cadence=preset.cadence,
        default_lead_days=preset.lead_days,
        lead_days=config.lead_days,
        effective_lead_days=(
            preset.lead_days if config.lead_days is None else config.lead_days
        ),
        enabled=task.status == ScheduledTaskStatus.active,
        next_run_at=task.next_run_at,
        last_run_at=task.last_run_at,
        scheduled_task_id=task.id,
    )


@router.get(
    "/",
    response_model=list[ComplianceReminderRead],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_compliance_reminders",
    summary="List this carrier's compliance reminders",
)
async def list_compliance_reminders(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Every shipped preset, with this carrier's answer for each.

    Ordered by the catalog rather than by the rows, so the page reads the same
    for every carrier and a preset added later appears in its intended place
    instead of at the end.
    """
    rows = await existing_reminders(db, client.id)
    # A preset with no row is one this carrier has not been seeded for — a
    # carrier created before the handler shipped, since the seeder only runs
    # for types this app declares it can run. Omitted rather than synthesised:
    # a card with no row behind it has nothing for the toggle to change, and
    # showing it would promise a control that 404s.
    return [
        _to_read(preset, rows[preset.preset_id])
        for preset in CATALOG
        if preset.preset_id in rows
    ]


@router.put(
    "/{preset_id}",
    response_model=ComplianceReminderRead,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="update_compliance_reminder",
    summary="Switch one compliance reminder on or off, or change its lead time",
)
async def update_compliance_reminder(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    preset_id: str,
    payload: ComplianceReminderUpdate,
) -> Any:
    """Change this carrier's answer for one preset.

    Re-arms on every accepted change, including a lead-time edit that leaves
    the reminder switched on. Leaving ``next_run_at`` where it was would keep
    the old lead: a carrier who widened 30 days to 90 would still be told at 30
    for the coming deadline, which reads as the field not working.
    """
    preset = BY_ID.get(preset_id)
    if preset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No compliance reminder preset named {preset_id!r}. "
                "Use list_compliance_reminders for the shipped set."
            ),
        )

    rows = await existing_reminders(db, client.id)
    task = rows.get(preset_id)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"This carrier has no {preset_id!r} reminder row. The rows are "
                "seeded for every carrier, so their absence means the seeding "
                "step has not run for this one; they cannot be created here."
            ),
        )

    # ``model_fields_set`` rather than a ``None`` test: ``lead_days=None`` is a
    # real value meaning "use the preset's default", and a partial update that
    # sends only ``enabled`` must not silently reset a lead time the carrier
    # chose.
    sent = payload.model_fields_set
    if not sent:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Send at least one of 'enabled' or 'lead_days'.",
        )

    # Refused rather than ignored, and before anything is written.
    # ``lead_days: null`` means something — go back to the preset's default —
    # but there is no default state for a switch, so a null here can only be a
    # caller mistake. Ignoring it would answer 200 over unchanged state, which
    # is indistinguishable from the change having landed. Checked ahead of the
    # mutations below so a request carrying both fields cannot leave the lead
    # time applied on its way out.
    if "enabled" in sent and payload.enabled is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="'enabled' must be true or false, not null.",
        )

    if "lead_days" in sent:
        config = ComplianceReminderConfig.model_validate(task.config or {})
        task.config = config.model_copy(
            update={"lead_days": payload.lead_days}
        ).model_dump(mode="json")

    if "enabled" in sent:
        task.status = (
            ScheduledTaskStatus.active
            if payload.enabled
            else ScheduledTaskStatus.paused
        )

    arm(task, now=datetime.now(UTC))
    db.add(task)
    await db.commit()
    await db.refresh(task)

    logger.info(
        "compliance_reminder_updated",
        client_id=client.id,
        preset_id=preset_id,
        fields=sorted(sent),
        enabled=task.status == ScheduledTaskStatus.active,
        next_run_at=task.next_run_at.isoformat() if task.next_run_at else None,
        actor_user_id=current_user.id,
    )
    return _to_read(preset, task)
