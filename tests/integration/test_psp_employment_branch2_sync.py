"""Integration tests — PSP Branch 2 Step 3: auto-sync employment on run-psp."""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.task import Task
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.schemas.research import CarrierDossier
from fleetmule_core.services.psp_service.base import PspOrderResult
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_RAW_WITH_INSPECTIONS = {
    "driverInformationResponse": {
        "driverRecord": {
            "inspectionRecords": [
                {
                    "usdotNumber": "91569",
                    "carrierName": "VARIETY WHOLESALERS INC",
                    "inspectionDate": "05172023",
                },
                {
                    "usdotNumber": "3241045",
                    "carrierName": "TRANS-XTEND LOGISTICS LLC",
                    "inspectionDate": "03112026",
                },
            ],
        },
    },
}

_FAKE_ORDER = PspOrderResult(
    order_id="BRANCH2_SYNC_001",
    status="clear",
    report_url="https://psp.fmcsa.dot.gov/Portal",
    auth_code="BRANCH2AUTH",
    inspection_count=2,
    violation_count=0,
    crash_count=0,
    oos_rate=0.0,
    raw=_RAW_WITH_INSPECTIONS,
)


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    carrier = Client(
        name="Branch2 Sync Test Carrier",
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


async def _make_candidate(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Jameil",
        last_name="Gamble",
        license_number="DL987654",
        license_state="MS",
        date_of_birth=date(1990, 3, 20),
        status=DriverStatus.screening,
    )
    await driver.save(db)
    return driver


class TestPspBranch2SyncOnRunPsp:
    @pytest.mark.asyncio
    async def test_run_psp_syncs_employment_when_application_in_progress(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="B2200001")
        candidate = await _make_candidate(db, carrier.id)

        app = DriverApplication(
            driver_id=candidate.id,
            submitted_at=None,
            fcra_consent=True,
            psp_consent=True,
        )
        await app.save(db)

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        mock_fmcsa = AsyncMock()
        mock_fmcsa.get_carrier_by_dot = AsyncMock(
            return_value=CarrierDossier(
                legal_name="VARIETY WHOLESALERS INC",
                phone="555-0100",
                city="Raleigh",
                state="NC",
            )
        )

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
            patch(
                "fleetmule_core.integrations.fmcsa.fmcsa_service.get_fmcsa_service",
                return_value=mock_fmcsa,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        await db.refresh(app, ["employment_history"])
        assert len(app.employment_history) == 2
        dots = {e.employer_dot for e in app.employment_history}
        assert dots == {"91569", "3241045"}
        for entry in app.employment_history:
            assert entry.source == "psp"
            assert entry.start_date is None
            assert entry.end_date is None

        task_result = await db.exec(
            select(Task).where(
                Task.client_id == carrier.id,
                Task.linked_entity_id == candidate.id,
            )
        )
        assert task_result.first() is None

    @pytest.mark.asyncio
    async def test_run_psp_does_not_sync_when_application_submitted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from datetime import UTC, datetime

        carrier = await _make_carrier_with_membership(db, admin_user, usdot="B2200002")
        candidate = await _make_candidate(db, carrier.id)
        candidate.recruiter_user_id = admin_user.id
        await candidate.save(db)

        app = DriverApplication(
            driver_id=candidate.id,
            submitted_at=datetime.now(UTC),
            fcra_consent=True,
            psp_consent=True,
        )
        await app.save(db)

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

        await db.refresh(app, ["employment_history"])
        assert app.employment_history == []

        task_result = await db.exec(
            select(Task).where(
                Task.client_id == carrier.id,
                Task.title == "PSP vs Application Mismatch Audit",
            )
        )
        assert task_result.first() is not None
