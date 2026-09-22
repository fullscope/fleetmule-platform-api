"""What the compliance-reminder setup page sends and receives."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

try:
    from fleetmule_core.schemas.compliance_reminder import MAX_LEAD_DAYS
except ModuleNotFoundError:  # pragma: no cover — the pin window
    # The ceiling core will enforce once the release lands. Restated rather
    # than left undefined so this module still imports at the old pin — it is
    # reached from the router chain, where a failure is a process that will
    # not boot. The value is core's; the duplicate disappears with the guard.
    MAX_LEAD_DAYS = 365


class ComplianceReminderRead(BaseModel):
    """One row of the setup page: the shipped preset and this carrier's answer.

    The two lead times are separate fields rather than one resolved number
    because the page has to show both — "90 days (default)" and "120 days"
    read differently, and a single field could not tell them apart.
    """

    preset_id: str
    name: str
    description: str
    cadence: str
    #: The lead time this preset ships with.
    default_lead_days: int
    #: What the carrier chose, or ``None`` for "whatever the preset says".
    lead_days: int | None
    #: The lead time actually in force — the two fields above, resolved.
    effective_lead_days: int
    enabled: bool
    next_run_at: datetime | None
    last_run_at: datetime | None
    scheduled_task_id: int


class ComplianceReminderUpdate(BaseModel):
    """A change to one carrier's reminder.

    Both fields are optional and a partial update is the normal case: the row
    toggle sends ``enabled`` alone, the lead-time field sends ``lead_days``
    alone, and the dialog sends both. Nothing here distinguishes "not sent"
    from "sent as null" by accident — ``lead_days=None`` is a real value
    meaning "go back to the preset's default", so the endpoint reads
    ``model_fields_set`` rather than testing for ``None``.
    """

    enabled: bool | None = None
    lead_days: int | None = Field(default=None, ge=0, le=MAX_LEAD_DAYS)
