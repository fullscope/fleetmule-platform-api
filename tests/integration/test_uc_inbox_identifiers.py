"""One inbox per channel identifier, across every carrier.

Inbound mail, SMS, calls and Telegram updates are routed by the identifier
they arrive on, so a second inbox saved with another carrier's number would
receive that carrier's messages. Every writer refuses it with a 409 that does
not name the holder, and every inbound lookup hands a legacy duplicate to the
original (lowest-id) holder.
"""

from contextlib import asynccontextmanager
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest_asyncio
import sqlalchemy as sa
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import ASGITransport, AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession
from structlog.testing import capture_logs

from src.api.deps import get_uc_db
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.main import app
from src.services.unifiedchat_service import email_oauth
from src.services.unifiedchat_service.inbox_channels import get_email_auth_method
from src.services.unifiedchat_service.inbox_resolver import (
    find_inbox_by_phone_number,
    upsert_primary_inbox,
)
from src.utils.twilio_sig import resolve_inbox_auth_token
from src.workers.tasks import uc_email
from src.workers.tasks.uc_calls import _find_inbox_for_number as calls_find_inbox
from src.workers.tasks.uc_sms import _find_inbox_for_number as sms_find_inbox
from src.workers.tasks.uc_telegram import _resolve_inbox as telegram_resolve_inbox

BASE = "/api/v1/unifiedchat/inboxes"
_ENDPOINT_MODULE = "src.api.v1.endpoints.uc_inboxes"


async def _make_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name=f"Carrier {usdot}", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _make_owner(db: AsyncSession, carrier: Client, email: str) -> User:
    user = User(
        email=email,
        first_name="Owner",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return user


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return {"Authorization": f"Bearer {token}"}


async def _make_inbox(
    db: AsyncSession,
    carrier_id: int | None,
    *,
    email: str | None = None,
    phone_number: str | None = None,
    telegram_id: str | None = None,
    inbox_type: UcInboxType = UcInboxType.custom,
) -> UcInbox:
    inbox = UcInbox(
        name="Inbox",
        type=inbox_type,
        carrier_id=carrier_id,
        email=email,
        phone_number=phone_number,
        telegram_id=telegram_id,
    )
    await inbox.save(db)
    return inbox


@pytest_asyncio.fixture
async def client(db: AsyncSession):
    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def two_carriers(db: AsyncSession):
    """Carrier A already holds an inbox; carrier B's owner is the writer."""
    carrier_a = await _make_carrier(db, "8810001")
    carrier_b = await _make_carrier(db, "8810002")
    owner_b = await _make_owner(db, carrier_b, "owner-b@example.com")
    held = await _make_inbox(
        db,
        carrier_a.id,
        email="Dispatch@CarrierA.com",
        phone_number="+15559870001",
        telegram_id="-100777",
    )
    return carrier_a, carrier_b, owner_b, held


@pytest_asyncio.fixture
async def reversed_scan(db: AsyncSession):
    """Make SQLite return unordered rows newest-first.

    Without it the table scan already yields the lowest id first, and a
    lookup with no ``ORDER BY`` would pass by accident.
    """
    await db.execute(sa.text("PRAGMA reverse_unordered_selects = ON"))
    try:
        yield
    finally:
        await db.execute(sa.text("PRAGMA reverse_unordered_selects = OFF"))


class TestWritersRefuseAHeldIdentifier:
    async def test_create_with_another_carriers_number_is_409(
        self, client: AsyncClient, db: AsyncSession, two_carriers
    ):
        _, carrier_b, owner_b, _ = two_carriers
        resp = await client.post(
            BASE + "/",
            json={
                "name": "B",
                "carrier_id": carrier_b.id,
                # Same number, typed the national way.
                "phone_number": "(555) 987-0001",
            },
            headers=_auth(owner_b),
        )
        assert resp.status_code == 409, resp.text
        detail = resp.json()["detail"]
        assert detail == "This phone number is already connected to another inbox"
        assert "Carrier 8810001" not in detail
        rows = (
            await db.exec(
                sa.select(UcInbox.id).where(UcInbox.carrier_id == carrier_b.id)
            )
        ).all()
        assert rows == []

    async def test_create_with_another_carriers_email_differently_cased_is_409(
        self, client: AsyncClient, two_carriers
    ):
        _, carrier_b, owner_b, _ = two_carriers
        resp = await client.post(
            BASE + "/",
            json={
                "name": "B",
                "carrier_id": carrier_b.id,
                "channels": {"email": {"username": " dispatch@carriera.COM "}},
            },
            headers=_auth(owner_b),
        )
        assert resp.status_code == 409, resp.text
        assert "email address" in resp.json()["detail"]

    async def test_update_to_another_carriers_telegram_chat_is_409(
        self, client: AsyncClient, db: AsyncSession, two_carriers
    ):
        _, carrier_b, owner_b, _ = two_carriers
        own = await _make_inbox(db, carrier_b.id)
        resp = await client.patch(
            f"{BASE}/{own.id}",
            json={"telegram_id": " -100777 "},
            headers=_auth(owner_b),
        )
        assert resp.status_code == 409, resp.text
        assert "Telegram chat" in resp.json()["detail"]
        await db.refresh(own)
        assert own.telegram_id is None

    async def test_channel_put_with_the_platform_number_is_409(
        self, client: AsyncClient, db: AsyncSession, two_carriers
    ):
        _, carrier_b, owner_b, _ = two_carriers
        await _make_inbox(
            db, None, phone_number="+15550000999", inbox_type=UcInboxType.primary
        )
        own = await _make_inbox(db, carrier_b.id)
        resp = await client.put(
            f"{BASE}/{own.id}/channels/phone",
            json={"provider": "twilio", "twilio_phone_number": "+15550000999"},
            headers=_auth(owner_b),
        )
        assert resp.status_code == 409, resp.text
        await db.refresh(own)
        assert own.phone_number is None

    async def test_channel_put_email_username_held_elsewhere_is_409(
        self, client: AsyncClient, db: AsyncSession, two_carriers
    ):
        _, carrier_b, owner_b, _ = two_carriers
        own = await _make_inbox(db, carrier_b.id)
        resp = await client.put(
            f"{BASE}/{own.id}/channels/email",
            json={"username": "dispatch@carriera.com"},
            headers=_auth(owner_b),
        )
        assert resp.status_code == 409, resp.text

    async def test_an_inbox_keeps_saving_its_own_values(
        self, client: AsyncClient, db: AsyncSession, two_carriers
    ):
        _, carrier_b, owner_b, _ = two_carriers
        own = await _make_inbox(
            db, carrier_b.id, phone_number="+15559870002", telegram_id="-100888"
        )
        resp = await client.patch(
            f"{BASE}/{own.id}",
            json={"name": "Renamed", "telegram_id": "-100888"},
            headers=_auth(owner_b),
        )
        assert resp.status_code == 200, resp.text

    async def test_a_legacy_duplicate_can_still_be_edited(
        self, client: AsyncClient, db: AsyncSession, two_carriers
    ):
        """A row that already shared a number before the check stays saveable,
        so the edit that removes the duplicate is never refused."""
        _, carrier_b, owner_b, _ = two_carriers
        legacy = await _make_inbox(db, carrier_b.id, phone_number="+15559870001")
        resp = await client.patch(
            f"{BASE}/{legacy.id}",
            json={"name": "Renamed", "telegram_id": "-100999"},
            headers=_auth(owner_b),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["name"] == "Renamed"

    async def test_oauth_connect_of_a_held_mailbox_stores_nothing(
        self, client: AsyncClient, db: AsyncSession, two_carriers
    ):
        _, carrier_b, owner_b, _ = two_carriers
        own = await _make_inbox(db, carrier_b.id)
        state = email_oauth.build_state(
            inbox_id=own.id, user_id=owner_b.id, provider="google"
        )
        with (
            patch(
                f"{_ENDPOINT_MODULE}.email_oauth.exchange_code",
                new_callable=AsyncMock,
                return_value={"access_token": "a", "refresh_token": "r"},
            ),
            patch(
                f"{_ENDPOINT_MODULE}.resolve_oauth_account_email",
                return_value="DISPATCH@carriera.com",
            ),
        ):
            resp = await client.get(
                BASE + "/email-oauth/callback",
                params={"state": state, "code": "code"},
            )
        assert resp.status_code == 200
        assert '"status": "error"' in resp.text
        assert "already connected to another inbox" in resp.text
        await db.refresh(own)
        assert own.email is None
        assert get_email_auth_method(own) != "oauth"

    async def test_oauth_reconnect_of_the_inboxs_own_shared_mailbox_is_stored(
        self, client: AsyncClient, db: AsyncSession, two_carriers
    ):
        """A legacy inbox already sharing a mailbox can renew its own grant;
        refusing it would leave the mailbox connected on the other inbox only
        and this one silently expiring."""
        _, carrier_b, owner_b, _ = two_carriers
        legacy = await _make_inbox(db, carrier_b.id, email="dispatch@carriera.com")
        state = email_oauth.build_state(
            inbox_id=legacy.id, user_id=owner_b.id, provider="google"
        )
        with (
            patch(
                f"{_ENDPOINT_MODULE}.email_oauth.exchange_code",
                new_callable=AsyncMock,
                return_value={"access_token": "a", "refresh_token": "r"},
            ),
            patch(
                f"{_ENDPOINT_MODULE}.resolve_oauth_account_email",
                return_value="DISPATCH@carriera.com",
            ),
        ):
            resp = await client.get(
                BASE + "/email-oauth/callback",
                params={"state": state, "code": "code"},
            )
        assert resp.status_code == 200
        assert '"status": "connected"' in resp.text, resp.text
        await db.refresh(legacy)
        assert get_email_auth_method(legacy) == "oauth"

    async def test_primary_bootstrap_logs_and_still_writes(
        self, db: AsyncSession, two_carriers
    ):
        """The primary's number comes from deploy config: refusing it at
        startup would leave the platform without its own channel."""
        with capture_logs() as logs:
            primary = await upsert_primary_inbox(
                db, phone_number="+15559870001", twiml_app_sid=None, email=None
            )
        assert primary.phone_number == "+15559870001"
        assert [
            entry
            for entry in logs
            if entry["event"] == "uc_primary_inbox_identifier_conflict"
            and entry["field"] == "phone_number"
        ]


class TestInboundPicksTheOriginalHolder:
    async def test_every_phone_lookup_returns_the_oldest_inbox(
        self, db: AsyncSession, two_carriers, reversed_scan
    ):
        _, carrier_b, _, held = two_carriers
        later = await _make_inbox(db, carrier_b.id, phone_number="+15559870001")
        assert later.id > held.id

        with capture_logs() as logs:
            assert (await sms_find_inbox(db, "+15559870001")).id == held.id
            assert (await calls_find_inbox(db, "+15559870001")).id == held.id
            assert (await find_inbox_by_phone_number(db, "+15559870001")).id == held.id

        warnings = [e for e in logs if e["event"] == "uc_inbox_identifier_ambiguous"]
        assert len(warnings) == 3
        assert warnings[0]["inbox_ids"] == [held.id, later.id]
        # Ids only: the number itself is never logged.
        assert "+15559870001" not in str(warnings)

    async def test_inbound_email_matches_the_address_in_any_case(
        self, db: AsyncSession, two_carriers
    ):
        """Stored ``Dispatch@CarrierA.com``; mail arrives for the lowercase
        form, as providers deliver it."""
        _, _, _, held = two_carriers
        service = MagicMock()
        service.return_value.process = AsyncMock()

        @asynccontextmanager
        async def _worker_db():
            yield db, MagicMock()

        with (
            patch.object(uc_email, "get_async_db_with_factory", _worker_db),
            patch(
                "src.services.unifiedchat_service.email.incoming.IncomingEmailService",
                service,
            ),
        ):
            await uc_email._process_inbound_email_async(
                {
                    "to_addresses": ["dispatch@carriera.com"],
                    "cc_addresses": [],
                    "from_address": "driver@example.com",
                    "subject": "Load 42",
                    "body_text": "On my way.",
                    "message_id": "msg-case-1",
                    "attachments": [],
                    "inbox_id": None,
                }
            )

        service.assert_called_once()
        assert service.call_args.kwargs["inbox"].id == held.id

    async def test_twilio_signature_key_is_the_original_holders(
        self, db: AsyncSession, two_carriers, reversed_scan
    ):
        _, carrier_b, _, held = two_carriers
        later = await _make_inbox(db, carrier_b.id, phone_number="+15559870001")
        tokens = {held.id: "token-a", later.id: "token-b"}
        with patch(
            "src.services.unifiedchat_service.inbox_channels.get_phone_credentials",
            side_effect=lambda inbox: {"twilio_auth_token": tokens[inbox.id]},
        ):
            token = await resolve_inbox_auth_token(
                db, {"To": "+15559870001"}, number_field="To"
            )
        assert token == "token-a"

    async def test_telegram_chat_goes_to_the_original_holder(
        self, db: AsyncSession, two_carriers, reversed_scan
    ):
        _, carrier_b, _, held = two_carriers
        await _make_inbox(db, carrier_b.id, telegram_id="-100777")
        inbox = await telegram_resolve_inbox(db, "-100777", "supergroup")
        assert inbox.id == held.id
