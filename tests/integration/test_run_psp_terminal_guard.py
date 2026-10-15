"""Integration tests -- POST /{candidate_id}/run-psp re-run guard.

A PSP is ordered once: the endpoint rejects a second order once psp_ordered_at
is set.  The exceptions are the cases where nothing was delivered (ENG-1131):
an order that came back as an error, which is not charged, and a claim left
behind by a request that died before it reached the provider.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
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
    return driver


def _provider(order_psp: AsyncMock):
    """Patch the PSP provider (and what a completed order touches) for a run."""
    from contextlib import ExitStack

    mock_psp = MagicMock()
    mock_psp.order_psp = order_psp
    mock_psp.download_report_pdf = AsyncMock(return_value=None)
    mock_s3 = MagicMock()
    mock_s3.upload_file = MagicMock(return_value=True)

    stack = ExitStack()
    stack.enter_context(
        patch(
            "fleetmule_core.services.psp_service.get_psp_service",
            return_value=mock_psp,
        )
    )
    stack.enter_context(
        patch("fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3)
    )
    stack.enter_context(
        patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        )
    )
    return stack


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
    async def test_run_psp_allowed_again_after_an_error_result(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An order that came back as an error left no report and no charge, so
        it does not use up the candidate's one PSP.

        This used to be blocked like any other ordered PSP, which left the
        driver with no way to get one at all: no re-order, and no undo.  Rows
        from before the fix still carry psp_ordered_at, as this one does.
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

        with _provider(AsyncMock(return_value=_FAKE_ORDER)):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["psp_status"] == "clear"

    @pytest.mark.asyncio
    async def test_an_error_result_is_not_charged_and_can_be_ordered_again(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from fleetmule_core.services.billing import balance_service

        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="GUARDERR02"
        )
        # The charge goes to the carrier's billing owner.
        carrier.owner_id = admin_user.id
        await carrier.save(db)
        candidate = await _make_candidate(db, carrier.id)
        errored = PspOrderResult(order_id="unknown", status="error", raw={"x": 1})
        url = f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp"
        headers = {"Authorization": f"Bearer {admin_token}"}

        with _provider(AsyncMock(return_value=errored)):
            first = await client.post(url, headers=headers)

        assert first.status_code == 200
        assert first.json()["psp_status"] == "error"
        await db.refresh(candidate)
        assert candidate.psp_ordered_at is None
        assert await balance_service.get_account(db, admin_user.id) is None

        with _provider(AsyncMock(return_value=_FAKE_ORDER)):
            second = await client.post(url, headers=headers)

        assert second.status_code == 200
        assert second.json()["psp_status"] == "clear"
        account = await balance_service.get_account(db, admin_user.id)
        assert account.balance_cents == -1000  # charged once, for the real one

    @pytest.mark.asyncio
    async def test_a_second_request_while_the_first_is_at_the_provider_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """What the first request leaves behind while it waits on FMCSA: the
        order claimed, nothing back yet.  A second request must not order."""
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="GUARDCLM01"
        )
        candidate = await _make_candidate(
            db, carrier.id, psp_status="pending", psp_ordered_at=datetime.now(UTC)
        )
        order_psp = AsyncMock(return_value=_FAKE_ORDER)

        with _provider(order_psp):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 409
        order_psp.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_claim_whose_request_never_came_back_stops_blocking(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="GUARDCLM02"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            psp_status="pending",
            psp_ordered_at=datetime.now(UTC) - timedelta(minutes=6),
        )

        with _provider(AsyncMock(return_value=_FAKE_ORDER)):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_a_provider_failure_gives_the_claim_back(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="GUARDCLM03"
        )
        candidate = await _make_candidate(db, carrier.id)
        url = f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp"
        headers = {"Authorization": f"Bearer {admin_token}"}

        with _provider(AsyncMock(side_effect=ValueError("PSP provider is down"))):
            failed = await client.post(url, headers=headers)

        assert failed.status_code == 400
        await db.refresh(candidate)
        assert candidate.psp_ordered_at is None
        assert candidate.psp_status is None

        with _provider(AsyncMock(return_value=_FAKE_ORDER)):
            retried = await client.post(url, headers=headers)

        assert retried.status_code == 200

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


class TestSupportReopensPsp:
    """POST /api/v1/admin/drivers/{driver_id}/psp/reopen (ENG-1131)."""

    async def _charged_psp(self, db: AsyncSession, owner: User, usdot: str) -> Driver:
        from fleetmule_core.models.billing import LedgerEntryType
        from fleetmule_core.services.billing import balance_service

        carrier = await _make_carrier_with_membership(db, owner, usdot=usdot)
        driver = await _make_candidate(
            db, carrier.id, psp_status="clear", psp_ordered_at=datetime.now(UTC)
        )
        driver.psp_order_id = "WRONGCDL1"
        await driver.save(db)
        await balance_service.debit(
            db,
            owner.id,
            1000,
            entry_type=LedgerEntryType.psp,
            description="PSP screening for Guard TestDriver",
            carrier_id=carrier.id,
            driver_id=driver.id,
            reference="WRONGCDL1",
        )
        return driver

    @pytest.mark.asyncio
    async def test_reopen_with_refund_clears_the_psp_and_credits_the_charge(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_token: str,
    ):
        from fleetmule_core.services.billing import balance_service

        driver = await self._charged_psp(db, admin_user, "REOPEN0001")

        resp = await client.post(
            f"/api/v1/admin/drivers/{driver.id}/psp/reopen",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"refund": True, "notes": "ordered on the wrong CDL number"},
        )

        assert resp.status_code == 200
        assert resp.json() == {"driver_id": driver.id, "refunded_cents": 1000}
        await db.refresh(driver)
        assert driver.psp_ordered_at is None
        assert driver.psp_status is None
        account = await balance_service.get_account(db, admin_user.id)
        assert account.balance_cents == 0

        # Nothing left to re-open, and no second refund.
        again = await client.post(
            f"/api/v1/admin/drivers/{driver.id}/psp/reopen",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"refund": True},
        )
        assert again.status_code == 409
        await db.refresh(account)
        assert account.balance_cents == 0

    @pytest.mark.asyncio
    async def test_reopen_without_refund_keeps_the_charge(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_token: str,
    ):
        from fleetmule_core.services.billing import balance_service

        driver = await self._charged_psp(db, admin_user, "REOPEN0002")

        resp = await client.post(
            f"/api/v1/admin/drivers/{driver.id}/psp/reopen",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={},
        )

        assert resp.status_code == 200
        assert resp.json()["refunded_cents"] == 0
        account = await balance_service.get_account(db, admin_user.id)
        assert account.balance_cents == -1000

    @pytest.mark.asyncio
    async def test_reopen_is_for_super_admins_only(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        driver = await self._charged_psp(db, admin_user, "REOPEN0003")

        resp = await client.post(
            f"/api/v1/admin/drivers/{driver.id}/psp/reopen",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"refund": True},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_reopen_unknown_driver_is_404(
        self, client: AsyncClient, super_admin_token: str
    ):
        resp = await client.post(
            "/api/v1/admin/drivers/99999999/psp/reopen",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={},
        )

        assert resp.status_code == 404
