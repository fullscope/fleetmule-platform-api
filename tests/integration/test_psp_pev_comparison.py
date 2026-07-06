"""Integration tests for PSP vs PEV comparison endpoints."""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.driver_application import (
    DriverApplication,
    EmploymentHistory,
)
from fleetmule_core.models.pev import PevRequest, PevRequestStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_usdot_counter = 9100


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


def _psp_raw() -> dict:
    return {
        "driverInformationResponse": {
            "driverRecord": {
                "inspectionRecords": [
                    {
                        "usdotNumber": "1111111",
                        "carrierName": "Alpha Logistics LLC",
                        "inspectionDate": "07042025",
                    },
                    {
                        "usdotNumber": "2222222",
                        "carrierName": "Beta Transport Inc",
                        "inspectionDate": "01152025",
                    },
                    {
                        "usdotNumber": "3333333",
                        "carrierName": "Gamma Freight",
                        "inspectionDate": "07042022",
                    },
                ],
            },
        },
    }


async def _make_carrier(db: AsyncSession, user: User) -> Client:
    carrier = Client(
        name="PSP PEV Test Carrier",
        usdot_number=_next_usdot(),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_driver(
    db: AsyncSession,
    client_id: int,
    *,
    psp_raw: dict | None = None,
) -> tuple[Driver, DriverApplication]:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name="Driver",
        lifecycle_stage=LifecycleStage.onboarding,
        psp_status="clear",
        psp_raw_response=psp_raw,
    )
    await driver.save(db)
    app = DriverApplication(driver_id=driver.id)
    await app.save(db)
    return driver, app


@pytest.mark.asyncio
async def test_get_comparison_flags_missing_recent_carriers(
    client: AsyncClient,
    db: AsyncSession,
    test_user: User,
    test_token: str,
):
    carrier = await _make_carrier(db, test_user)
    driver, app = await _make_driver(db, carrier.id, psp_raw=_psp_raw())
    beta = EmploymentHistory(
        driver_application_id=app.id,
        employer_dot="2222222",
        employer_name="Beta Transport Inc",
    )
    await beta.save(db)
    await db.commit()

    resp = await client.get(
        f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/psp-pev-comparison",
        headers={"Authorization": f"Bearer {test_token}"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is True
    assert data["matches"] is False
    missing_dots = {m["dot"] for m in data["mismatches"]["missing_from_pev"]}
    assert "1111111" in missing_dots
    assert "2222222" not in missing_dots
    assert "3333333" not in missing_dots


@pytest.mark.asyncio
async def test_get_comparison_unavailable_without_psp(
    client: AsyncClient,
    db: AsyncSession,
    test_user: User,
    test_token: str,
):
    carrier = await _make_carrier(db, test_user)
    driver, _app = await _make_driver(db, carrier.id, psp_raw=None)
    await db.commit()

    resp = await client.get(
        f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/psp-pev-comparison",
        headers={"Authorization": f"Bearer {test_token}"},
    )
    assert resp.status_code == 200
    assert resp.json()["available"] is False


@pytest.mark.asyncio
async def test_add_employer_creates_employment_and_pev(
    client: AsyncClient,
    db: AsyncSession,
    test_user: User,
    test_token: str,
):
    carrier = await _make_carrier(db, test_user)
    driver, app = await _make_driver(db, carrier.id, psp_raw=_psp_raw())
    await db.commit()

    resp = await client.post(
        f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/psp-pev-comparison/add-employer",
        headers={"Authorization": f"Bearer {test_token}"},
        json={"dot": "1111111", "carrier_name": "Alpha Logistics LLC"},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["employment_entry"]["employer_dot"] == "1111111"
    assert body["employment_entry"]["source"] == "psp"

    pev_result = await db.exec(
        select(PevRequest).where(
            PevRequest.driver_id == driver.id,
            PevRequest.employment_history_id == body["employment_entry"]["id"],
        )
    )
    pev = pev_result.first()
    assert pev is not None
    assert pev.status == PevRequestStatus.pending

    compare_resp = await client.get(
        f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/psp-pev-comparison",
        headers={"Authorization": f"Bearer {test_token}"},
    )
    missing_dots = {
        m["dot"] for m in compare_resp.json()["mismatches"]["missing_from_pev"]
    }
    assert "1111111" not in missing_dots


@pytest.mark.asyncio
async def test_add_employer_conflict_when_dot_exists(
    client: AsyncClient,
    db: AsyncSession,
    test_user: User,
    test_token: str,
):
    carrier = await _make_carrier(db, test_user)
    driver, app = await _make_driver(db, carrier.id, psp_raw=_psp_raw())
    existing = EmploymentHistory(
        driver_application_id=app.id,
        employer_dot="1111111",
        employer_name="Alpha Logistics LLC",
    )
    await existing.save(db)
    await db.commit()

    resp = await client.post(
        f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/psp-pev-comparison/add-employer",
        headers={"Authorization": f"Bearer {test_token}"},
        json={"dot": "1111111", "carrier_name": "Alpha Logistics LLC"},
    )
    assert resp.status_code == 409
