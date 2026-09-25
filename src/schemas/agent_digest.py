"""Molly's per-user digest: a person's settings for it, and one digest as sent."""

from __future__ import annotations

from datetime import date, datetime

from fleetmule_core.models.agent_digest import AgentDigestStatus, DigestFrequency
from fleetmule_core.services.agent_digest.schedule import is_known_timezone
from pydantic import ConfigDict, Field, field_validator
from sqlmodel import SQLModel


class DigestPreferenceRead(SQLModel):
    frequency: DigestFrequency | None = Field(
        description=(
            "off, daily, or weekly (Mondays). Null is the default: daily at "
            "carriers where the person may approve Molly's requests, and off "
            "elsewhere and for platform staff."
        )
    )
    hour: int = Field(description="The local hour, 0-23, from which it is sent.")
    timezone: str = Field(description="The IANA zone the hour is read in.")
    #: Whether the person has saved anything, or is on every default.
    saved: bool
    enabled: bool = Field(
        description=(
            "Whether this platform sends digests at all. False means none is "
            "sent, whatever these settings say."
        )
    )


class DigestPreferenceUpdate(SQLModel):
    """Only the fields sent change, and a null returns that field to its default.
    An unknown field is refused rather than ignored: a caller told "saved" about
    a change that was dropped would report one nobody made."""

    model_config = ConfigDict(extra="forbid")

    frequency: DigestFrequency | None = None
    hour: int | None = Field(default=None, ge=0, le=23)
    timezone: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        zone = value.strip()
        if not is_known_timezone(zone):
            raise ValueError(
                f"{value!r} is not a timezone; use an IANA name such as America/Chicago"
            )
        return zone


class AgentDigestItemRead(SQLModel):
    text: str
    url: str


class AgentDigestSectionRead(SQLModel):
    key: str
    title: str
    #: Every matching record, which may exceed the items listed.
    total: int
    #: Where the whole list is.
    url: str
    items: list[AgentDigestItemRead]


class AgentDigestRead(SQLModel):
    id: int
    carrier_id: int
    carrier_name: str | None = None
    digest_date: date
    frequency: DigestFrequency
    status: AgentDigestStatus
    window_start: datetime
    window_end: datetime
    sections: list[AgentDigestSectionRead]
    notified_at: datetime | None = None
    opened_at: datetime | None = None
