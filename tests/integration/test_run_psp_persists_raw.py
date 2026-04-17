"""Integration tests — POST /{candidate_id}/run-psp persists raw FMCSA response.

Verifies that after a successful PSP order the FMCSA raw JSON response is
stored in driver.psp_raw_response so that cost-free PDF regeneration is
possible later.

All external calls (FMCSA API, S3) are mocked.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models.client import Client, UserClientMembership
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.user import User
from src.services.psp_service.base import PspOrderResult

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


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="Raw Persist Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=c.id,
        access_scope="full",
    )
    await m.save(db)
    return c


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
        lifecycle_stage=LifecycleStage.screening,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRunPspPersistsRaw:
    """POST /api/v1/clients/{client_id}/candidates/{candidate_id}/run-psp"""

    @pytest.mark.asyncio
    async def test_run_psp_stores_raw_response_on_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """After run-psp, driver.psp_raw_response must match the mock FMCSA raw dict."""
        c = await _make_client_with_membership(db, admin_user, usdot="RAW100001")
        candidate = await _make_candidate(db, c.id, last_name="Ramirez")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.order_psp",
                new_callable=AsyncMock,
                return_value=_FAKE_ORDER,
            ),
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.is_configured",
                return_value=True,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        await db.refresh(candidate)
        assert candidate.psp_raw_response == _RAW_RESPONSE, (
            "psp_raw_response should be persisted to the driver row after run-psp"
        )
        # Sanity-check the fields we care about within the stored dict
        assert candidate.psp_raw_response["transKey"] == "abc"
        assert (
            candidate.psp_raw_response["driverReportSummaryResponse"]["numInspections"]
            == 3
        )
