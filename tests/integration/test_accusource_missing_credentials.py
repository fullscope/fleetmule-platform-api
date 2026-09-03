"""AccuSource MVR / drug order rejects when this carrier has no vault row."""

from __future__ import annotations

from datetime import date

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

_MISSING = "No AccuSource credentials for this carrier"


async def _make_carrier(
    db: AsyncSession, owner: User, *, usdot: str, mvr: str, drug_test: str
) -> Client:
    carrier = Client(
        name="AccuSource Missing Creds Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        settings={"default_providers": {"mvr": mvr, "drug_test": drug_test}},
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    return carrier


async def _make_candidate(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Ada",
        last_name="Lovelace",
        email="ada@accusource-missing.test",
        license_number="DL999888",
        license_state="TX",
        date_of_birth=date(1990, 1, 1),
        phone="2145550100",
        lifecycle_stage=LifecycleStage.background_check,
    )
    await driver.save(db)
    await DriverApplication(
        driver_id=driver.id,
        first_name="Ada",
        last_name="Lovelace",
        fcra_consent=True,
        psp_consent=True,
        drug_alcohol_consent=True,
    ).save(db)
    return driver


def _detail(resp) -> str:
    body = resp.json()
    detail = body.get("detail") if isinstance(body, dict) else None
    return str(detail)


class TestAccusourceOrderRequiresVaultCredentials:
    @pytest.mark.asyncio
    async def test_mvr_order_without_vault_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, usdot="ASMISS01", mvr="accusource", drug_test="medstop"
        )
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/mvr/accusource/order",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )

        assert resp.status_code == 400
        assert _MISSING in _detail(resp)

    @pytest.mark.asyncio
    async def test_drug_order_without_vault_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, usdot="ASMISS02", mvr="tazworks", drug_test="accusource"
        )
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
            "/drug-test/accusource/order",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )

        assert resp.status_code == 400
        assert _MISSING in _detail(resp)

    @pytest.mark.asyncio
    async def test_refresh_mvr_without_vault_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, usdot="ASMISS03", mvr="accusource", drug_test="medstop"
        )
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_provider = "accusource"
        candidate.mvr_order_id = "5001"
        candidate.mvr_status = "pending"
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert _MISSING in _detail(resp)
