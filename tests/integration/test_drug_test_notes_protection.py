"""A generic driver/candidate update cannot repoint a provider drug-test order.

``drug_test_notes.medstop_request_id`` is what MedStop cancel posts against and
what tracking reads the MRO result for. The update routes refuse the notes
outright (``refuse_integration_fields``): core's ``protect_drug_test_notes``
keeps only the MedStop keys, so a PATCH carrying notes would still drop a
Quest, i3screen or AccuSource order's references. These tests aim one driver's
notes at another driver's order and check the request is refused and the
stored notes are untouched.
"""

from __future__ import annotations

from datetime import date

import pytest
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.integration.test_i3screen_scheduling import (
    _auth,
    _make_candidate,
    _make_carrier,
)


def _notes(request_id: str, applicant_id: str) -> dict:
    return {
        "provider": "medstop",
        "medstop_request_id": request_id,
        "medstop_applicant_id": applicant_id,
        "result_notes": "original",
    }


def _attack(other: Driver) -> dict:
    """Point the notes at ``other``'s order, alongside an ordinary edit."""
    return {
        "drug_test_notes": {
            "provider": "medstop",
            "medstop_request_id": other.drug_test_notes["medstop_request_id"],
            "medstop_applicant_id": other.drug_test_notes["medstop_applicant_id"],
            "result_notes": "edited",
        }
    }


@pytest.mark.asyncio
async def test_candidate_update_keeps_its_own_medstop_order(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="MSNOTES01")
    mine = await _make_candidate(db, carrier.id, notes=_notes("REQ-A", "APP-A"))
    other = await _make_candidate(db, carrier.id, notes=_notes("REQ-B", "APP-B"))

    response = await client.patch(
        f"/api/v1/carriers/{carrier.id}/candidates/{mine.id}",
        headers=_auth(admin_token),
        json=_attack(other),
    )

    assert response.status_code == 422, response.text
    assert "drug_test_notes" in response.json()["detail"]
    await db.refresh(mine)
    assert mine.drug_test_notes == _notes("REQ-A", "APP-A")


@pytest.mark.asyncio
async def test_driver_update_keeps_its_own_medstop_order(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="MSNOTES02")
    mine = Driver(
        client_id=carrier.id,
        first_name="Dana",
        last_name="Driver",
        email="dana.driver@example.com",
        license_number="DL111222",
        license_state="CO",
        date_of_birth=date(1988, 2, 2),
        status=DriverStatus.active,
        drug_test_status="scheduled",
        drug_test_notes=_notes("REQ-A", "APP-A"),
    )
    await mine.save(db)
    other = await _make_candidate(db, carrier.id, notes=_notes("REQ-B", "APP-B"))

    response = await client.patch(
        f"/api/v1/carriers/{carrier.id}/drivers/{mine.id}",
        headers=_auth(admin_token),
        json=_attack(other),
    )

    assert response.status_code == 422, response.text
    assert "drug_test_notes" in response.json()["detail"]
    await db.refresh(mine)
    assert mine.drug_test_notes == _notes("REQ-A", "APP-A")
