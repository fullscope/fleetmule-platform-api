"""Integration tests — negative-balance alert after a screening run.

When an MVR / PSP / Clearinghouse run debits the carrier-owner's prepaid balance
into the negative, the screening response carries an inline ``balance_alert`` so
the frontend can show a banner to whoever ran the query:

* the billing owner gets ``can_topup=True`` (button → ``/settings/balance``);
* a non-owner member gets ``can_topup=False`` (button → "Notify owner", which
  hits ``POST /carriers/{client_id}/billing/notify-owner``).

All external calls (FMCSA PSP, S3, email) are mocked.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.billing import LedgerEntryType
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services.billing import balance_service
from fleetmule_core.services.email_templates import BRANDED_FOOTER_MARKER
from fleetmule_core.services.psp_service.base import PspOrderResult
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token

_FAKE_ORDER = PspOrderResult(
    order_id="ALERT_TEST_001",
    status="clear",
    report_url="https://psp.fmcsa.dot.gov/Portal",
    auth_code="ALERTAUTH",
    inspection_count=0,
    violation_count=0,
    crash_count=0,
    oos_rate=0.0,
    raw={"transKey": "abc"},
)


async def _make_carrier(db: AsyncSession, owner: User, *, usdot: str) -> Client:
    carrier = Client(
        name="Balance Alert Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    m = UserClientMembership(
        user_id=owner.id, client_id=carrier.id, access_scope="full"
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    # RBV2.9 — single-carrier-owner: billing resolution reads
    # ``carriers.owner_id`` directly, not just the carrier_owner role.
    carrier.owner_id = owner.id
    await carrier.save(db)
    return carrier


async def _make_candidate(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name="Driver",
        license_number="DL987654",
        license_state="CA",
        date_of_birth=date(1990, 3, 20),
        status=DriverStatus.screening,
    )
    await driver.save(db)
    return driver


def _patch_psp():
    mock_psp = MagicMock()
    mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)
    mock_s3 = MagicMock()
    mock_s3.upload_file = MagicMock(return_value=True)
    return (
        patch(
            "fleetmule_core.services.psp_service.get_psp_service",
            return_value=mock_psp,
        ),
        patch("fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3),
        patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ),
    )


class TestScreeningBalanceAlert:
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/run-psp"""

    @pytest.mark.asyncio
    async def test_owner_gets_topup_alert_when_balance_goes_negative(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="ALERT0001")
        candidate = await _make_candidate(db, carrier.id)

        p_psp, p_s3, p_notif = _patch_psp()
        with p_psp, p_s3, p_notif:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        alert = resp.json()["balance_alert"]
        assert alert is not None
        assert alert["is_negative"] is True
        assert alert["balance_cents"] == -1000  # PSP_PRICE_CENTS, from a 0 balance
        assert alert["can_topup"] is True  # admin_user is the billing owner
        assert alert["topup_url"] == "/settings/balance"

    @pytest.mark.asyncio
    async def test_member_gets_notify_owner_alert(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, test_user: User
    ):
        carrier = await _make_carrier(db, admin_user, usdot="ALERT0002")
        # test_user is a non-owner recruiter (recruiter holds hiring.manage).
        await assign_carrier_role(
            db, test_user, carrier.id, "recruiter", actor=admin_user
        )
        member_token = create_access_token(subject=test_user.id)
        candidate = await _make_candidate(db, carrier.id)

        p_psp, p_s3, p_notif = _patch_psp()
        with p_psp, p_s3, p_notif:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {member_token}"},
            )

        assert resp.status_code == 200
        alert = resp.json()["balance_alert"]
        assert alert is not None
        assert alert["is_negative"] is True
        assert alert["can_topup"] is False  # member can't top up the owner's balance

    @pytest.mark.asyncio
    async def test_positive_balance_yields_no_alert(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="ALERT0003")
        candidate = await _make_candidate(db, carrier.id)
        # Fund the owner so the PSP debit stays positive.
        await balance_service.credit(
            db, admin_user.id, 5000, description="seed", created_by=admin_user.id
        )

        p_psp, p_s3, p_notif = _patch_psp()
        with p_psp, p_s3, p_notif:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["balance_alert"] is None


class TestNotifyOwnerEndpoint:
    """POST /api/v1/carriers/{client_id}/billing/notify-owner"""

    @pytest.mark.asyncio
    async def test_member_notifies_owner_when_balance_negative(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, test_user: User
    ):
        carrier = await _make_carrier(db, admin_user, usdot="ALERT0004")
        await assign_carrier_role(
            db, test_user, carrier.id, "recruiter", actor=admin_user
        )
        member_token = create_access_token(subject=test_user.id)
        # Drive the owner's balance negative.
        await balance_service.debit(
            db,
            admin_user.id,
            1000,
            entry_type=LedgerEntryType.psp,
            description="seed debit",
            created_by=admin_user.id,
        )

        mock_email = MagicMock()
        mock_email.get_inbox = MagicMock(return_value="notifications@fleetmule.com")
        mock_email._send_email_raw = MagicMock(return_value=True)
        with patch(
            "src.services.billing_service.get_email_service", return_value=mock_email
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/billing/notify-owner",
                headers={"Authorization": f"Bearer {member_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["notified"] == 1
        assert mock_email._send_email_raw.call_count == 1
        call_kwargs = mock_email._send_email_raw.call_args.kwargs
        sent_to = call_kwargs["to"]
        assert sent_to == admin_user.email

        # EMAIL-DELIV-C: rendered through the branded layout (marker + a
        # plain-text alternative reaches the provider), the original key
        # copy survives the migration verbatim, and this status
        # notification — unlike a receipt — is explicitly unsubscribable.
        assert BRANDED_FOOTER_MARKER in call_kwargs["html"]
        assert "ran a screening that left your Fleetmule prepaid" in call_kwargs["html"]
        assert "/settings/balance" in call_kwargs["html"]
        assert call_kwargs["text"]
        assert "ran a screening that left your Fleetmule prepaid" in call_kwargs["text"]
        assert call_kwargs["unsubscribable"] is False

    @pytest.mark.asyncio
    async def test_a_deactivated_owner_is_not_added_back(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, test_user: User
    ):
        """ENG-1096: core leaves a deactivated owner out of the manager list;
        the notify path must not put them back."""
        carrier = await _make_carrier(db, admin_user, usdot="ALERT0006")
        await assign_carrier_role(
            db, test_user, carrier.id, "recruiter", actor=admin_user
        )
        member_token = create_access_token(subject=test_user.id)
        await balance_service.debit(
            db,
            admin_user.id,
            1000,
            entry_type=LedgerEntryType.psp,
            description="seed debit",
            created_by=admin_user.id,
        )
        admin_user.is_active = False
        await admin_user.save(db)

        mock_email = MagicMock()
        mock_email.get_inbox = MagicMock(return_value="notifications@fleetmule.com")
        mock_email._send_email_raw = MagicMock(return_value=True)
        with (
            patch(
                "src.services.billing_service.get_email_service",
                return_value=mock_email,
            ),
            patch(
                "src.services.billing_service.balance_service.billing_manager_users",
                AsyncMock(return_value=[]),
            ) as managers,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/billing/notify-owner",
                headers={"Authorization": f"Bearer {member_token}"},
            )

        assert resp.status_code == 200
        managers.assert_awaited_once_with(ANY, admin_user.id)
        assert resp.json()["notified"] == 0
        mock_email._send_email_raw.assert_not_called()

    @pytest.mark.asyncio
    async def test_notify_owner_noop_when_balance_positive(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, test_user: User
    ):
        carrier = await _make_carrier(db, admin_user, usdot="ALERT0005")
        await assign_carrier_role(
            db, test_user, carrier.id, "recruiter", actor=admin_user
        )
        member_token = create_access_token(subject=test_user.id)
        # Owner has a positive balance — nothing to nudge about.
        await balance_service.credit(
            db, admin_user.id, 5000, description="seed", created_by=admin_user.id
        )

        mock_email = MagicMock()
        mock_email.get_inbox = MagicMock(return_value="notifications@fleetmule.com")
        mock_email._send_email_raw = MagicMock(return_value=True)
        with patch(
            "src.services.billing_service.get_email_service", return_value=mock_email
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/billing/notify-owner",
                headers={"Authorization": f"Bearer {member_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["notified"] == 0
        assert mock_email._send_email_raw.call_count == 0
