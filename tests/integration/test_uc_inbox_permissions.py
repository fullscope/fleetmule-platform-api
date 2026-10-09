"""Who may change what in the unified inbox.

Runs against real ``user_carrier_roles`` rows and the real
``get_uc_carrier_scope``, so every refusal here is the one production makes.
"""

from datetime import timedelta
from unittest.mock import AsyncMock

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.task import Task
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import ChannelType, MessageType, UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import ASGITransport, AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_db, get_uc_dispatcher
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.main import app

CONTACTS = "/api/v1/unifiedchat/contacts"
CONVERSATIONS = "/api/v1/unifiedchat/conversations"

_display_ids = iter(range(7000, 9000))
_usdots = iter(range(6610000, 6619999))


async def _carrier(db: AsyncSession) -> Client:
    usdot = str(next(_usdots))
    carrier = Client(name=usdot, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


async def _user(
    db: AsyncSession, email: str, role: SystemRoleEnum = SystemRoleEnum.user
) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


async def _member(
    db: AsyncSession, carrier: Client, email: str, role_name: str, actor: User
) -> User:
    user = await _user(db, email)
    if role_name == "carrier_owner":
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    else:
        await assign_carrier_role(
            db, user=user, carrier_id=carrier.id, role_name=role_name, actor=actor
        )
    return user


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
    return {"Authorization": f"Bearer {token}"}


async def _inbox(
    db: AsyncSession, carrier_id: int | None, role_perms: dict | None = None
) -> UcInbox:
    inbox = UcInbox(
        name="Inbox",
        type=UcInboxType.primary if carrier_id is None else UcInboxType.custom,
        carrier_id=carrier_id,
        additional_attributes=(
            {"channel_role_permissions": role_perms} if role_perms else {}
        ),
    )
    await inbox.save(db)
    return inbox


async def _contact(db: AsyncSession, carrier_id: int | None, **fields) -> UcContact:
    contact = UcContact(carrier_id=carrier_id, is_guest=carrier_id is None, **fields)
    await contact.save(db)
    return contact


async def _conversation(
    db: AsyncSession,
    inbox: UcInbox,
    contact: UcContact,
    *,
    channel_types: tuple[str, ...] = (),
    status: str = "open",
) -> UcConversation:
    conv = UcConversation(
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=inbox.carrier_id,
        status=status,
        display_id=next(_display_ids),
    )
    await conv.save(db)
    for channel_type in channel_types:
        await UcMessage(
            conversation_id=conv.id,
            inbox_id=inbox.id,
            carrier_id=inbox.carrier_id,
            content=f"{channel_type} message",
            message_type=MessageType.incoming,
            channel_type=channel_type,
            status="sent",
            content_attributes={},
        ).save(db)
    return conv


@pytest_asyncio.fixture
async def client(db: AsyncSession):
    dispatcher = AsyncMock()

    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    async def override_dispatcher(request=None):
        return dispatcher

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db
    app.dependency_overrides[get_uc_dispatcher] = override_dispatcher
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def carrier_a(db: AsyncSession, super_admin_user: User):
    """A carrier with an owner, a viewer and a billing manager."""
    carrier = await _carrier(db)
    owner = await _member(db, carrier, "owner@a.example", "carrier_owner", None)
    viewer = await _member(db, carrier, "viewer@a.example", "viewer", super_admin_user)
    billing = await _member(
        db, carrier, "billing@a.example", "billing_manager", super_admin_user
    )
    return carrier, owner, viewer, billing


class TestContactMerge:
    async def test_a_contact_never_moves_to_another_carrier(
        self, client: AsyncClient, db: AsyncSession, carrier_a, super_admin_user
    ):
        carrier, owner, _, _ = carrier_a
        other = await _carrier(db)
        await auto_assign_carrier_owner(db, user=owner, carrier=other)
        source = await _contact(db, carrier.id, name="A's driver")
        target = await _contact(db, other.id, name="B's contact")

        resp = await client.post(
            f"{CONTACTS}/{target.id}/merge",
            json={"source_contact_id": source.id},
            headers=_auth(owner),
        )

        assert resp.status_code == 400, resp.text
        assert await UcContact.find(db, source.id) is not None

    async def test_a_carrier_contact_never_becomes_a_guest(
        self, client: AsyncClient, db: AsyncSession, carrier_a
    ):
        carrier, _, _, _ = carrier_a
        admin = await _user(db, "platform@example.com", SystemRoleEnum.admin)
        await auto_assign_carrier_owner(db, user=admin, carrier=carrier)
        source = await _contact(db, carrier.id)
        guest = await _contact(db, None)

        resp = await client.post(
            f"{CONTACTS}/{guest.id}/merge",
            json={"source_contact_id": source.id},
            headers=_auth(admin),
        )

        assert resp.status_code == 400, resp.text
        assert await UcContact.find(db, source.id) is not None

    async def test_a_guest_can_be_claimed_into_a_carrier(
        self, client: AsyncClient, db: AsyncSession, carrier_a
    ):
        carrier, _, _, _ = carrier_a
        admin = await _user(db, "platform2@example.com", SystemRoleEnum.admin)
        await auto_assign_carrier_owner(db, user=admin, carrier=carrier)
        guest = await _contact(db, None, phone_number="+15553330001")
        target = await _contact(db, carrier.id)

        resp = await client.post(
            f"{CONTACTS}/{target.id}/merge",
            json={"source_contact_id": guest.id},
            headers=_auth(admin),
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["contact"]["phone_number"] == "+15553330001"
        assert await UcContact.find(db, guest.id) is None

    async def test_merging_needs_the_delete_permission(
        self, client: AsyncClient, db: AsyncSession, carrier_a
    ):
        carrier, owner, viewer, _ = carrier_a
        source = await _contact(db, carrier.id)
        target = await _contact(db, carrier.id)

        refused = await client.post(
            f"{CONTACTS}/{target.id}/merge",
            json={"source_contact_id": source.id},
            headers=_auth(viewer),
        )
        assert refused.status_code == 403, refused.text
        assert await UcContact.find(db, source.id) is not None

        allowed = await client.post(
            f"{CONTACTS}/{target.id}/merge",
            json={"source_contact_id": source.id},
            headers=_auth(owner),
        )
        assert allowed.status_code == 200, allowed.text
        assert await UcContact.find(db, source.id) is None


class TestConversationTaskDrawer:
    async def test_lists_only_the_conversations_carriers_tasks(
        self, client: AsyncClient, db: AsyncSession, carrier_a
    ):
        carrier, owner, _, _ = carrier_a
        other = await _carrier(db)
        inbox = await _inbox(db, carrier.id)
        conv = await _conversation(db, inbox, await _contact(db, carrier.id))
        own = Task(client_id=carrier.id, title="ours", source_conversation_id=conv.id)
        await own.save(db)
        # Another carrier's task naming the same conversation id.
        await Task(
            client_id=other.id, title="theirs", source_conversation_id=conv.id
        ).save(db)

        resp = await client.get(
            f"{CONVERSATIONS}/{conv.id}/tasks", headers=_auth(owner)
        )

        assert resp.status_code == 200, resp.text
        assert [t["id"] for t in resp.json()["items"]] == [own.id]

    async def test_needs_tasks_view(
        self, client: AsyncClient, db: AsyncSession, carrier_a
    ):
        carrier, _, _, billing = carrier_a
        inbox = await _inbox(db, carrier.id)
        conv = await _conversation(db, inbox, await _contact(db, carrier.id))

        resp = await client.get(
            f"{CONVERSATIONS}/{conv.id}/tasks", headers=_auth(billing)
        )

        assert resp.status_code == 403, resp.text
