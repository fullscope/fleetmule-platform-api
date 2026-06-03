"""Per-role channel access for unified-chat inboxes.

Carrier owner/admin (holders of ``inboxes.manage``) always have full send +
view access. Every other carrier role is disabled on every channel by default
until the owner toggles it on via the inbox's
``additional_attributes["channel_role_permissions"]`` map.

Unlike the CRUD suites in ``test_uc_messages`` / ``test_uc_conversations``,
this module uses *real* ``user_carrier_roles`` rows and the real
``get_uc_carrier_scope`` so the enforcement path runs end to end.
"""

from datetime import timedelta

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import ChannelType, MessageType, UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from httpx import ASGITransport, AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_db
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.main import app
from src.services.unifiedchat_service import channel_permissions as cp

INBOXES = "/api/v1/unifiedchat/inboxes"
CONVERSATIONS = "/api/v1/unifiedchat/conversations"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name="Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_user(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


def _auth(user: User) -> dict[str, str]:
    return {"Authorization": f"Bearer {_token_for(user)}"}


async def _make_inbox(
    db: AsyncSession,
    carrier_id: int,
    *,
    email: str | None = None,
    phone_number: str | None = None,
    telegram_id: str | None = None,
    role_perms: dict | None = None,
) -> UcInbox:
    inbox = UcInbox(
        name="Inbox",
        type=UcInboxType.custom,
        carrier_id=carrier_id,
        email=email,
        phone_number=phone_number,
        telegram_id=telegram_id,
    )
    if role_perms is not None:
        inbox.additional_attributes = {"channel_role_permissions": role_perms}
    await inbox.save(db)
    return inbox


async def _make_conversation(
    db: AsyncSession, inbox_id: int, contact_id: int, carrier_id: int
) -> UcConversation:
    result = await db.exec(select(UcConversation))
    display_id = max((c.display_id for c in result.all()), default=0) + 1
    conv = UcConversation(
        inbox_id=inbox_id,
        contact_id=contact_id,
        carrier_id=carrier_id,
        status="open",
        display_id=display_id,
    )
    await conv.save(db)
    return conv


async def _make_contact(db: AsyncSession, carrier_id: int) -> UcContact:
    contact = UcContact(name="Contact", carrier_id=carrier_id, is_guest=True)
    await contact.save(db)
    return contact


async def _make_message(
    db: AsyncSession,
    *,
    conversation_id: int,
    inbox_id: int,
    carrier_id: int,
    channel_type: str | None,
    content: str,
    message_type: str = MessageType.incoming,
) -> UcMessage:
    msg = UcMessage(
        conversation_id=conversation_id,
        inbox_id=inbox_id,
        carrier_id=carrier_id,
        content=content,
        message_type=message_type,
        channel_type=channel_type,
        status="sent",
        content_attributes={},
    )
    await msg.save(db)
    return msg


@pytest_asyncio.fixture
async def client(db: AsyncSession):
    """AsyncClient backed by the test session, using the *real* UC scope.

    Only the DB dependencies are overridden — ``get_uc_carrier_scope`` runs
    for real so the caller's access is driven by their actual
    ``user_carrier_roles`` rows.
    """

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


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


class TestChannelRolePermissionsPersistence:
    async def test_create_inbox_persists_and_returns_role_permissions(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, "9990001")
        owner = await _make_user(db, "owner1@example.com")
        await assign_carrier_role(
            db,
            user=owner,
            carrier_id=carrier.id,
            role_name="carrier_owner",
            actor=super_admin_user,
        )

        payload = {
            "name": "Inbox",
            "carrier_id": carrier.id,
            "channel_role_permissions": {
                "email": {"recruiter": True, "viewer": False},
                "phone": {"recruiter": False},
            },
        }
        resp = await client.post(INBOXES + "/", json=payload, headers=_auth(owner))
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["channel_role_permissions"]["email"] == {
            "recruiter": True,
            "viewer": False,
        }
        assert body["channel_role_permissions"]["phone"] == {"recruiter": False}

        # And it survives a round-trip through GET.
        got = await client.get(f"{INBOXES}/{body['id']}", headers=_auth(owner))
        assert got.status_code == 200
        assert got.json()["channel_role_permissions"]["email"]["recruiter"] is True

    async def test_update_merges_without_clobbering_other_channels(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, "9990002")
        owner = await _make_user(db, "owner2@example.com")
        await assign_carrier_role(
            db,
            user=owner,
            carrier_id=carrier.id,
            role_name="carrier_owner",
            actor=super_admin_user,
        )
        inbox = await _make_inbox(
            db,
            carrier.id,
            email="inbox@test.com",
            role_perms={"email": {"recruiter": True}},
        )

        resp = await client.patch(
            f"{INBOXES}/{inbox.id}",
            json={"channel_role_permissions": {"phone": {"viewer": True}}},
            headers=_auth(owner),
        )
        assert resp.status_code == 200, resp.text
        perms = resp.json()["channel_role_permissions"]
        # The pre-existing email grant is preserved; the phone grant is added.
        assert perms["email"]["recruiter"] is True
        assert perms["phone"]["viewer"] is True


# ---------------------------------------------------------------------------
# Send enforcement
# ---------------------------------------------------------------------------


class TestSendEnforcement:
    async def test_recruiter_without_grant_cannot_send_on_phone(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, "9990003")
        recruiter = await _make_user(db, "recruiter3@example.com")
        await assign_carrier_role(
            db,
            user=recruiter,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=super_admin_user,
        )
        # Phone-only inbox: channel resolves to SMS for sends.
        inbox = await _make_inbox(db, carrier.id, phone_number="+15551230000")
        contact = await _make_contact(db, carrier.id)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier.id)

        resp = await client.post(
            f"{CONVERSATIONS}/{conv.id}/messages/",
            json={"content": "hi", "channel_type": "sms"},
            headers=_auth(recruiter),
        )
        assert resp.status_code == 403, resp.text

    async def test_owner_passes_the_channel_gate(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        """An owner is unrestricted, so the channel gate never 403s — the call
        proceeds to send handling (which may itself fail without provider
        config, but never with our 403)."""
        carrier = await _make_carrier(db, "9990004")
        owner = await _make_user(db, "owner4@example.com")
        await assign_carrier_role(
            db,
            user=owner,
            carrier_id=carrier.id,
            role_name="carrier_owner",
            actor=super_admin_user,
        )
        inbox = await _make_inbox(db, carrier.id, phone_number="+15551230001")
        contact = await _make_contact(db, carrier.id)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier.id)

        resp = await client.post(
            f"{CONVERSATIONS}/{conv.id}/messages/",
            json={"content": "hi", "channel_type": "sms"},
            headers=_auth(owner),
        )
        assert resp.status_code != 403


# ---------------------------------------------------------------------------
# View filtering
# ---------------------------------------------------------------------------


class TestViewFiltering:
    async def test_recruiter_sees_only_granted_channel_messages(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, "9990005")
        recruiter = await _make_user(db, "recruiter5@example.com")
        await assign_carrier_role(
            db,
            user=recruiter,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=super_admin_user,
        )
        inbox = await _make_inbox(
            db,
            carrier.id,
            email="inbox@test.com",
            phone_number="+15551230002",
            role_perms={"email": {"recruiter": True}},  # phone NOT granted
        )
        contact = await _make_contact(db, carrier.id)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier.id)
        await _make_message(
            db,
            conversation_id=conv.id,
            inbox_id=inbox.id,
            carrier_id=carrier.id,
            channel_type=ChannelType.email,
            content="email msg",
        )
        await _make_message(
            db,
            conversation_id=conv.id,
            inbox_id=inbox.id,
            carrier_id=carrier.id,
            channel_type=ChannelType.sms,
            content="sms msg",
        )
        # Activity (no channel) entry — always visible.
        await _make_message(
            db,
            conversation_id=conv.id,
            inbox_id=inbox.id,
            carrier_id=carrier.id,
            channel_type=None,
            content="status changed",
            message_type=MessageType.activity,
        )

        resp = await client.get(
            f"{CONVERSATIONS}/{conv.id}/messages/", headers=_auth(recruiter)
        )
        assert resp.status_code == 200, resp.text
        contents = {m["content"] for m in resp.json()}
        assert contents == {"email msg", "status changed"}

    async def test_conversation_on_unviewable_channel_is_hidden(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, "9990006")
        recruiter = await _make_user(db, "recruiter6@example.com")
        await assign_carrier_role(
            db,
            user=recruiter,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=super_admin_user,
        )
        inbox = await _make_inbox(
            db,
            carrier.id,
            email="inbox@test.com",
            phone_number="+15551230003",
            role_perms={"email": {"recruiter": True}},
        )
        contact = await _make_contact(db, carrier.id)
        email_conv = await _make_conversation(db, inbox.id, contact.id, carrier.id)
        phone_conv = await _make_conversation(db, inbox.id, contact.id, carrier.id)
        await _make_message(
            db,
            conversation_id=email_conv.id,
            inbox_id=inbox.id,
            carrier_id=carrier.id,
            channel_type=ChannelType.email,
            content="email",
        )
        await _make_message(
            db,
            conversation_id=phone_conv.id,
            inbox_id=inbox.id,
            carrier_id=carrier.id,
            channel_type=ChannelType.sms,
            content="sms",
        )

        resp = await client.get(
            f"{CONVERSATIONS}/?carrier_id={carrier.id}", headers=_auth(recruiter)
        )
        assert resp.status_code == 200, resp.text
        ids = {c["id"] for c in resp.json()}
        assert email_conv.id in ids
        assert phone_conv.id not in ids


# ---------------------------------------------------------------------------
# Unit-level checks on the pure helpers
# ---------------------------------------------------------------------------


class TestChannelPermissionHelpers:
    def test_message_channel_allowed_treats_activity_as_visible(self):
        allowed = {"email"}
        assert cp.message_channel_allowed(allowed, ChannelType.email) is True
        assert cp.message_channel_allowed(allowed, ChannelType.sms) is False
        # Activity / system messages (no channel) are always visible.
        assert cp.message_channel_allowed(allowed, None) is True

    def test_phone_covers_sms_and_voice(self):
        allowed = {"phone"}
        assert cp.message_channel_allowed(allowed, ChannelType.sms) is True
        assert cp.message_channel_allowed(allowed, ChannelType.phone_call) is True
        assert cp.allowed_channel_types({"phone"}) == {"sms", "phone_call"}

    def test_conversation_visible_rules(self):
        # Unrestricted: always visible.
        assert cp.conversation_visible(set(cp.ALL_CHANNELS), {"phone"}) is True
        # No access at all: hidden.
        assert cp.conversation_visible(set(), {"email"}) is False
        # Intersecting channel: visible.
        assert cp.conversation_visible({"email"}, {"email", "phone"}) is True
        # No intersecting channel: hidden.
        assert cp.conversation_visible({"email"}, {"phone"}) is False
        # No channelled messages yet but some access: visible.
        assert cp.conversation_visible({"email"}, set()) is True

    async def test_get_allowed_channels_for_owner_and_recruiter(
        self, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, "9990007")
        owner = await _make_user(db, "owner7@example.com")
        recruiter = await _make_user(db, "recruiter7@example.com")
        await assign_carrier_role(
            db,
            user=owner,
            carrier_id=carrier.id,
            role_name="carrier_owner",
            actor=super_admin_user,
        )
        await assign_carrier_role(
            db,
            user=recruiter,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=super_admin_user,
        )
        inbox = await _make_inbox(
            db, carrier.id, role_perms={"email": {"recruiter": True}}
        )

        assert await cp.get_allowed_channels(db, owner, inbox) == set(cp.ALL_CHANNELS)
        assert await cp.get_allowed_channels(db, recruiter, inbox) == {"email"}
