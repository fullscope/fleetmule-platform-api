"""AI extraction for the Incident drawer's "Scan & Auto-fill" feature.

Mirrors the CDL-scan pattern (``extract_cdl_data``) but targets the free-text
incident fields collected by the web app's Incident drawer. Driver/vehicle
selection is intentionally left to the user — we only extract the plain text
fields and the constrained condition/timezone enums.
"""

from __future__ import annotations

from datetime import date

import structlog
from fleetmule_core.models.incident import (
    DriverCondition,
    IncidentTimezone,
    VehicleCondition,
)
from pydantic import BaseModel, Field

logger = structlog.get_logger()


class ExtractedIncidentData(BaseModel):
    """Structured output of an incident-document vision extraction."""

    incident_date: date | None = Field(
        default=None, description="Date the incident occurred, in YYYY-MM-DD"
    )
    incident_time: str | None = Field(
        default=None,
        description="Time the incident occurred, 24-hour HH:MM (e.g. 14:05)",
    )
    timezone: IncidentTimezone | None = Field(
        default=None,
        description="US timezone of the incident: EST, CST, MST, PST, AKST, or HST",
    )
    location: str | None = Field(
        default=None,
        description="Street address or place where the incident occurred",
    )
    city: str | None = Field(default=None, description="City")
    state: str | None = Field(
        default=None, description="Full US state name (e.g. 'Texas', not 'TX')"
    )
    zipcode: str | None = Field(default=None, description="ZIP / postal code")
    description: str | None = Field(
        default=None,
        description="Concise narrative of what happened during the incident",
    )
    cargo_type: str | None = Field(
        default=None, description="Description of the cargo being hauled, if any"
    )
    cargo_condition: VehicleCondition | None = Field(
        default=None,
        description="Cargo condition: no_damage, repairable, or total_loss",
    )
    tractor_condition: VehicleCondition | None = Field(
        default=None,
        description="Company tractor condition: no_damage, repairable, or total_loss",
    )
    trailer_condition: VehicleCondition | None = Field(
        default=None,
        description="Company trailer condition: no_damage, repairable, or total_loss",
    )
    driver_condition: DriverCondition | None = Field(
        default=None,
        description=(
            "Driver condition: good_no_injuries, minor_injuries, "
            "major_injuries, or fatality"
        ),
    )
    confidence_score: float = Field(
        default=0.0, description="Overall confidence score (0.0-1.0)"
    )


_PROMPT = """
You are extracting structured data from a trucking incident document — this may
be a police/accident report, an insurance claim form, a driver statement, or a
similar document.

Extract the following fields about the incident:
- Date and time it occurred (incident_date as YYYY-MM-DD, incident_time as 24h HH:MM)
- Timezone (one of: EST, CST, MST, PST, AKST, HST)
- Location / street address, city, full US state name, and ZIP code
- A concise narrative description of what happened
- Cargo type (what was being hauled), if mentioned
- Condition of the cargo, the company tractor, and the company trailer
  (each one of: no_damage, repairable, total_loss)
- Condition of the company driver
  (one of: good_no_injuries, minor_injuries, major_injuries, fatality)

Rules:
- Only extract what is actually present. Leave any field null if it is not
  clearly stated or is unreadable. Do not guess or fabricate.
- Return the state as the full name (e.g. "California"), not the abbreviation.
- Set confidence_score to your overall confidence in the extraction (0.0-1.0).
"""


async def extract_incident_data(image_bytes: bytes) -> ExtractedIncidentData:
    """Extract incident fields from an image or PDF using the vision agent."""
    from fleetmule_core.agents.vision_agent import vision_agent
    from pydantic_ai import BinaryContent

    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [_PROMPT, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedIncidentData,
    )
    return result.output
