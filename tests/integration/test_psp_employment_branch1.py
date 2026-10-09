"""Integration tests — PSP Branch 1: audit task when application is submitted."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.task import Task
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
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
            ],
        },
    },
}

_FAKE_ORDER = PspOrderResult(
    order_id="BRANCH1_TEST_001",
    status="clear",
    report_url="https://psp.fmcsa.dot.gov/Portal",
    auth_code="BRANCH1AUTH",
    inspection_count=1,
    violation_count=0,
    crash_count=0,
    oos_rate=0.0,
    raw=_RAW_WITH_INSPECTIONS,
)


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    carrier = Client(
        name="Branch1 PSP Test Carrier",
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
    recruiter_user_id: int | None = None,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Jameil",
        last_name="Gamble",
        license_number="DL987654",
        license_state="MS",
        date_of_birth=date(1990, 3, 20),
        status=DriverStatus.screening,
        recruiter_user_id=recruiter_user_id,
    )
    await driver.save(db)
    return driver


class TestPspBranch1SubmittedApplicationAuditTask:
    @pytest.mark.asyncio
    async def test_run_psp_creates_audit_task_when_application_submitted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from unittest.mock import AsyncMock, MagicMock, patch

        carrier = await _make_carrier_with_membership(db, admin_user, usdot="B1100001")
        recruiter = admin_user
        candidate = await _make_candidate(
            db, carrier.id, recruiter_user_id=recruiter.id
        )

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

        result = await db.exec(
            select(Task).where(
                Task.client_id == carrier.id,
                Task.linked_entity_type == "driver",
                Task.linked_entity_id == candidate.id,
                Task.title == "PSP vs Application Mismatch Audit",
            )
        )
        task = result.first()
        assert task is not None
        assert task.module == "hiring"
        assert task.assignee_ids == [recruiter.id]
        assert "VARIETY WHOLESALERS INC" in (task.description or "")

    @pytest.mark.asyncio
    async def test_run_psp_no_audit_task_when_application_not_submitted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from unittest.mock import AsyncMock, MagicMock, patch

        carrier = await _make_carrier_with_membership(db, admin_user, usdot="B1100002")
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

        result = await db.exec(
            select(Task).where(
                Task.client_id == carrier.id,
                Task.linked_entity_id == candidate.id,
            )
        )
        assert result.first() is None
