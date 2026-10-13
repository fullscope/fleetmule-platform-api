"""Extended driver list item schema with medical and screening fields.

``DriverListItem`` in ``fleetmule_core`` is the canonical lightweight
representation for paginated driver lists.  This module extends it locally
with two additional surface areas that the new-UI Drivers table needs:

1. **Medical card** — ``dot_medical_expiration`` (date, from the driver's
   uploaded **"Medical card"** ``EntityDocument`` ``expiry_date``) plus a
   derived ``medical_card_status``
   (``"valid"`` / ``"expiring_soon"`` / ``"expired"`` / ``None``), plus
   ``medical_examiner_status`` — the ``outcome`` of the driver's latest
   National Registry examiner verification (``"verified"`` / ``"not_found"`` /
   ``"removed"`` / ``"not_certified_on_exam_date"``), ``None`` when the driver
   has never been checked (or only on a since-rejected card).

2. **Screening** — ``drug_test_status`` / ``clearinghouse_status`` /
   ``mvr_status`` already exist on the ``Driver`` model, so they are
   surfaced here from the same dict that ``enrich_drivers_with_vehicle``
   populates from ``Driver.model_dump()``.

Derivation rules for ``medical_card_status`` (applied at serialization time):
  - ``None``          — no expiration date recorded
  - ``"expired"``     — expiration date is in the past
  - ``"expiring_soon"`` — expires within EXPIRING_SOON_DAYS (default 30 days)
  - ``"valid"``       — expires more than EXPIRING_SOON_DAYS from today
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

from fleetmule_core.models.driver import (
    ClearinghouseStatus,
    DriverStatus,
    DriverType,
    DrugTestStatus,
    HiringSource,
)
from fleetmule_core.schemas.medical_examiner_verification import (
    ExaminerVerificationOutcome,
)
from sqlmodel import SQLModel

from src.schemas.resource_tag import TagRead

MedicalCardStatus = Literal["valid", "expiring_soon", "expired"]

EXPIRING_SOON_DAYS = 30


def _derive_medical_card_status(
    expiry: date | None,
) -> MedicalCardStatus | None:
    """Derive ``medical_card_status`` from the raw expiration date."""
    if expiry is None:
        return None
    today = datetime.now(UTC).date()
    if expiry < today:
        return "expired"
    delta = (expiry - today).days
    if delta <= EXPIRING_SOON_DAYS:
        return "expiring_soon"
    return "valid"


class DriverListItemExtended(SQLModel):
    """Lightweight driver representation for paginated list endpoints.

    Extends ``fleetmule_core.schemas.driver.DriverListItem`` with:
    - ``dot_medical_expiration`` — from ``driver_applications``
    - ``medical_card_status``   — derived from expiry date
    - ``medical_examiner_status`` — latest examiner-verification outcome
    - ``drug_test_status``      — from ``Driver``
    - ``clearinghouse_status``  — from ``Driver``
    - ``mvr_status``            — from ``Driver``
    """

    # Core fields (mirrors DriverListItem exactly so the transformer can
    # produce this from an enriched dict without a separate mapping step)
    id: int
    client_id: int
    first_name: str
    middle_name: str | None = None
    last_name: str
    email: str | None = None
    status: DriverStatus
    driver_type: DriverType
    source: HiringSource | None = None
    license_number: str | None = None
    license_state: str | None = None
    license_expiry: datetime | None = None
    license_issue_date: date | None = None
    # No date_of_birth: a list is a bulk read, and a DOB is served one record at
    # a time. The list still filters and sorts by it.
    date_of_hire: datetime | None = None
    is_reviewed: bool = False
    moved_to_active_at: datetime | None = None
    archived_at: datetime | None = None
    current_vehicle_id: int | None = None
    current_vehicle_unit_number: str | None = None
    current_vehicle_role: str | None = None  # "primary" | "co_driver"
    datatruck_id: int | None = None
    quickmanage_id: str | None = None

    # Driver sub-scores
    safety_score_samsara: int | None = None
    safety_score_samsara_updated_at: datetime | None = None
    safety_score_mvr: int | None = None
    safety_score_psp: int | None = None
    safety_score_roadside_inspection: int | None = None
    safety_score_roadside_inspection_updated_at: datetime | None = None
    overall_driver_score: int | None = None
    overall_score_updated_at: datetime | None = None

    # Medical — sourced from the driver's "Medical card" EntityDocument expiry_date
    dot_medical_expiration: date | None = None
    medical_card_status: MedicalCardStatus | None = None
    medical_examiner_status: ExaminerVerificationOutcome | None = None

    # Screening — sourced directly from the Driver model
    drug_test_status: DrugTestStatus | None = None
    clearinghouse_status: ClearinghouseStatus | None = None
    mvr_status: str | None = None  # normalized: "pending"|"clear"|"consider"|"error"

    #: The driver's tags, alphabetical by key. Null where the route did not
    #: look them up, so it never reads as "no tags".
    tags: list[TagRead] | None = None
