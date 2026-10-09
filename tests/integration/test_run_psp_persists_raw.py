"""Integration tests — POST /{candidate_id}/run-psp persists raw FMCSA response.

Verifies that after a successful PSP order the FMCSA raw JSON response is
stored in driver.psp_raw_response so that cost-free PDF regeneration is
possible later.

All external calls (FMCSA API, S3) are mocked.
RBAC v2: admin_user bypasses carrier-permission checks automatically.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.psp_service.base import PspOrderResult
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

_RAW_RESPONSE = {
    "driverReportSummaryResponse": {
        "numInspections": 3,
        "numCrashes": 1,
        "driverOutOfServiceRate": 10.0,
    },
    "transKey": "abc",
}

_FAKE_ORDER = PspOrderResult(
    order_id="RAW_TEST_001",
    status="clear",
    report_url="https://psp.fmcsa.dot.gov/Portal",
    auth_code="RAWAUTH",
    inspection_count=3,
    violation_count=1,
    crash_count=1,
    oos_rate=10.0,
    raw=_RAW_RESPONSE,
)


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    carrier = Client(
        name="Raw Persist Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    last_name: str = "RawDriver",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name=last_name,
        license_number="DL987654",
        license_state="CA",
        date_of_birth=date(1990, 3, 20),
        status=DriverStatus.screening,
    )
    await driver.save(db)
    # run-psp refuses a candidate without signed FCRA and PSP consent.
    await DriverApplication(
        driver_id=driver.id, fcra_consent=True, psp_consent=True
    ).save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRunPspPersistsRaw:
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/run-psp"""

    @pytest.mark.asyncio
    async def test_run_psp_stores_raw_response_on_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """After run-psp, driver.psp_raw_response must match the mock FMCSA raw dict."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RAW100001")
        candidate = await _make_candidate(db, carrier.id, last_name="Ramirez")

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)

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
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        await db.refresh(candidate)
        assert candidate.psp_raw_response == _RAW_RESPONSE, (
            "psp_raw_response should be persisted to the driver row after run-psp"
        )
        assert candidate.psp_raw_response["transKey"] == "abc"
        assert (
            candidate.psp_raw_response["driverReportSummaryResponse"]["numInspections"]
            == 3
        )

    @pytest.mark.asyncio
    async def test_run_psp_raw_response_survives_s3_failure(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """psp_raw_response must be persisted even when S3 PDF upload fails."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RAW100002")
        candidate = await _make_candidate(db, carrier.id, last_name="S3Fail")

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(side_effect=RuntimeError("S3 down"))

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        await db.refresh(candidate)
        # psp_raw_response is saved on candidate before the PDF attach block
        assert candidate.psp_raw_response == _RAW_RESPONSE
        # PDF was not attached (S3 failed), but raw is still there
        assert candidate.psp_report_document_id is None
