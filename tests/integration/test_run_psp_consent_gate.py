"""Integration tests -- POST /{candidate_id}/run-psp consent gate.

PSP is ordered straight from the provider, past core's ``run_psp``, so the
route asks for the FCRA and PSP consent that core requires of every MVR order.
Without it a recruiter (or Molly) could order a PSP the UI greys out.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import (
    ApplicationConsentStatus,
    Driver,
    DriverStatus,
)
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.psp_service.base import PspOrderResult
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

_FAKE_ORDER = PspOrderResult(
    order_id="CONSENT_GATE_1",
    status="clear",
    report_url="https://psp.fmcsa.dot.gov/Portal",
    auth_code="CONSENTAUTH",
    inspection_count=0,
    violation_count=0,
    crash_count=0,
    oos_rate=0.0,
    raw={"stub": True},
)


async def _make_carrier(db: AsyncSession, user: User, *, usdot: str) -> Client:
    carrier = Client(
        name="PSP Consent Gate Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user, carrier)
    return carrier


async def _make_candidate(
    db: AsyncSession, client_id: int, *, consents: dict | None
) -> Driver:
    """A candidate PSP could otherwise be ordered for; ``consents=None`` means
    no application row at all."""
    driver = Driver(
        client_id=client_id,
        first_name="Consent",
        last_name="Gate",
        license_number="CG000001",
        license_state="TX",
        date_of_birth=date(1990, 1, 1),
        status=DriverStatus.screening,
        # A submitted consent form is not consent: the flags decide.
        application_consent_status=ApplicationConsentStatus.submitted,
    )
    await driver.save(db)
    if consents is not None:
        await DriverApplication(driver_id=driver.id, **consents).save(db)
    return driver


def _psp_mock() -> MagicMock:
    mock_psp = MagicMock()
    mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)
    mock_psp.download_report_pdf = AsyncMock(return_value=None)
    return mock_psp


async def _run_psp(client: AsyncClient, token: str, carrier_id: int, driver_id: int):
    return await client.post(
        f"/api/v1/carriers/{carrier_id}/candidates/{driver_id}/run-psp",
        headers={"Authorization": f"Bearer {token}"},
    )


class TestRunPspConsentGate:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("consents", "usdot"),
        [
            (None, "PSPCG001"),
            ({}, "PSPCG002"),
            ({"fcra_consent": True}, "PSPCG003"),
            ({"psp_consent": True}, "PSPCG004"),
            ({"fcra_consent": False, "psp_consent": False}, "PSPCG005"),
        ],
        ids=["no_application", "unsigned", "fcra_only", "psp_only", "declined"],
    )
    async def test_run_psp_without_both_consents_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        consents: dict | None,
        usdot: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot=usdot)
        candidate = await _make_candidate(db, carrier.id, consents=consents)
        mock_psp = _psp_mock()

        with patch(
            "fleetmule_core.services.psp_service.get_psp_service",
            return_value=mock_psp,
        ):
            resp = await _run_psp(client, admin_token, carrier.id, candidate.id)

        assert resp.status_code == 400
        assert resp.json()["detail"] == (
            "FCRA and PSP consents are required before running PSP"
        )
        mock_psp.order_psp.assert_not_called()
        await db.refresh(candidate)
        assert candidate.psp_ordered_at is None

    @pytest.mark.asyncio
    async def test_run_psp_with_both_consents_reaches_the_provider(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="PSPCG006")
        candidate = await _make_candidate(
            db, carrier.id, consents={"fcra_consent": True, "psp_consent": True}
        )
        mock_psp = _psp_mock()
        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await _run_psp(client, admin_token, carrier.id, candidate.id)

        assert resp.status_code == 200
        mock_psp.order_psp.assert_awaited_once()
