"""Integration tests -- POST /{candidate_id}/run-psp re-run guard.

Verifies that the endpoint rejects re-running PSP once psp_ordered_at is set,
regardless of the current psp_status value.  Only candidates that have never
had PSP ordered (psp_ordered_at is None) are allowed through.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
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
# Fixtures / helpers
# ---------------------------------------------------------------------------

_FAKE_ORDER = PspOrderResult(
    order_id="GUARD_TEST_123",
    status="clear",
    report_url="https://psp.fmcsa.dot.gov/Portal",
    auth_code="GUARDAUTH",
    inspection_count=3,
    violation_count=1,
    crash_count=0,
    oos_rate=2.0,
    raw={"stub": True},
)


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    """Create a Carrier and establish membership for the given user."""
    carrier = Client(
        name="PSP Guard Test Carrier",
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
    await auto_assign_carrier_owner(db, user, carrier)
    return carrier


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    psp_status: str | None = None,
    psp_ordered_at: datetime | None = None,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Guard",
        last_name="TestDriver",
        license_number="GDL000001",
        license_state="TX",
        date_of_birth=date(1990, 1, 1),
        status=DriverStatus.screening,
        psp_status=psp_status,
        psp_ordered_at=psp_ordered_at,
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


class TestRunPspTerminalGuard:
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/run-psp
    -- terminal-status guard."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "locked_status",
        ["clear", "review", "not-found", "not_found"],
    )
    async def test_run_psp_returns_409_when_terminal_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        locked_status: str,
    ):
        """PSP with a terminal psp_status and psp_ordered_at set must be rejected with 409."""
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot=f"GUARD{locked_status[:5].upper()}"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            psp_status=locked_status,
            psp_ordered_at=datetime.now(UTC),
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 409
        assert "already been run" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_run_psp_returns_409_when_status_is_error_but_was_ordered(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A candidate with psp_status='error' but psp_ordered_at set must be blocked with 409.

        Once PSP has been ordered (psp_ordered_at is set), it cannot be re-ordered
        even if the result came back as an error.
        """
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="GUARDERR01"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            psp_status="error",
            psp_ordered_at=datetime.now(UTC),
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 409
        assert "already been run" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_run_psp_allowed_when_status_is_none(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A candidate with psp_status=None and no psp_ordered_at (never run) should NOT be blocked."""
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="GUARDNULL1"
        )
        # psp_ordered_at is deliberately NOT set — first-time run
        candidate = await _make_candidate(db, carrier.id, psp_status=None)

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)
        mock_psp.download_report_pdf = AsyncMock(return_value=None)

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

        # Should proceed past the guard (200, not 409)
        assert resp.status_code == 200
        assert resp.json()["psp_status"] == "clear"

    @pytest.mark.asyncio
    async def test_run_psp_returns_409_after_undo(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A candidate with psp_status=None but psp_ordered_at set must be blocked with 409.

        Simulates the (now-blocked) post-undo state where psp_status was cleared but
        psp_ordered_at persists, proving the timestamp guard fires regardless of status.
        """
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="GUARDUNDO1"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            psp_status=None,
            psp_ordered_at=datetime.now(UTC),
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 409
        assert "already been run" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_undo_psp_returns_error_when_already_ordered(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Undoing a PSP step must be rejected once psp_ordered_at is set."""
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="GUARDUND02"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            psp_status="clear",
            psp_ordered_at=datetime.now(UTC),
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/undo-step",
            json={"step": "psp"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # DomainValidationError → _raise_domain_error → 400
        assert resp.status_code == 400
        assert "cannot be undone" in resp.json()["detail"]
