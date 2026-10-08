"""The Telegram file proxy filters by the caller's scope in the query (ENG-993).

A file forwarded into many chats is held by many messages. Checking a capped
page of them one at a time would 404 a caller whose carrier's copy fell past
the cap; the scope goes into the WHERE clause instead.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageType,
    UcMessage,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from pydantic import SecretStr
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_db
from src.core.security import get_password_hash
from src.db.models import UcContact
from src.main import app

FILE_ID = "shared-file-id"
_MODULE = "src.api.v1.endpoints.uc_attachments"


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name=f"Carrier {usdot}", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _user(db: AsyncSession, email: str, role=SystemRoleEnum.user) -> User:
    user = User(
        email=email,
        first_name="T",
        last_name="U",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


async def _holder(db: AsyncSession, carrier_id: int | None, path: str) -> UcMessage:
    """One message carrying FILE_ID, with its own cached path so the response
    says which message the proxy picked."""
    inbox = UcInbox(name="i", type=UcInboxType.custom, carrier_id=carrier_id)
    await inbox.save(db)
    contact = UcContact(name="c", carrier_id=carrier_id, is_guest=True)
    await contact.save(db)
    conv = UcConversation(
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=carrier_id,
        status="open",
        display_id=1,
    )
    await conv.save(db)
    msg = UcMessage(
        conversation_id=conv.id,
        inbox_id=inbox.id,
        carrier_id=carrier_id,
        content="x",
        message_type=MessageType.incoming,
        content_type=ContentType.text,
        channel_type=ChannelType.telegram,
        status="sent",
        content_attributes={
            "telegram_file_id": FILE_ID,
            "telegram_file_path": path,
        },
    )
    await msg.save(db)
    return msg


@pytest.fixture
def telegram():
    """Telegram answers every download with the path it was asked for."""
    http = AsyncMock()

    async def _get(url, **_):
        resp = MagicMock()
        resp.status_code = 200
        resp.content = url.rsplit("/file/bottok/", 1)[-1].encode()
        resp.headers = {"content-type": "text/plain"}
        return resp

    http.get = AsyncMock(side_effect=_get)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=http)
    ctx.__aexit__ = AsyncMock(return_value=False)
    settings = MagicMock()
    settings.unifiedchat.telegram.bot_token = SecretStr("tok")
    with (
        patch(f"{_MODULE}.httpx.AsyncClient", return_value=ctx),
        patch(f"{_MODULE}.get_settings", return_value=settings),
    ):
        yield


@pytest.fixture(autouse=True)
def _uc_on_test_db(db: AsyncSession):
    async def _override(request=None):
        yield db

    app.dependency_overrides[get_uc_db] = _override
    yield
    app.dependency_overrides.pop(get_uc_db, None)


async def _get(client: AsyncClient, user: User):
    # ``authenticate_request`` opens its own session, outside the test's
    # transaction, so it cannot see the test's users; hand it the user.
    with patch(f"{_MODULE}.authenticate_request", AsyncMock(return_value=user)):
        return await client.get(
            f"/api/v1/unifiedchat/attachments/telegram/{FILE_ID}",
            headers={"Authorization": "Bearer x"},
        )


@pytest.mark.usefixtures("telegram")
class TestTelegramFileScope:
    async def test_the_callers_copy_is_found_past_fifty_other_carriers_copies(
        self, client: AsyncClient, db: AsyncSession
    ):
        mine = await _carrier(db, "8810001")
        others = await _carrier(db, "8810002")
        user = await _user(db, "scope-member@example.com")
        await auto_assign_carrier_owner(db, user=user, carrier=mine)
        for i in range(55):
            await _holder(db, others.id, f"others/{i}")
        await _holder(db, mine.id, "mine/file")
        await db.commit()

        resp = await _get(client, user)

        assert resp.status_code == 200, resp.text
        assert resp.content == b"mine/file"

    async def test_a_file_only_other_carriers_hold_is_not_found(
        self, client: AsyncClient, db: AsyncSession
    ):
        mine = await _carrier(db, "8820001")
        others = await _carrier(db, "8820002")
        user = await _user(db, "scope-outsider@example.com")
        await auto_assign_carrier_owner(db, user=user, carrier=mine)
        await _holder(db, others.id, "others/file")
        await db.commit()

        assert (await _get(client, user)).status_code == 404

    async def test_a_caller_with_no_carrier_sees_only_the_platform_inbox_as_admin(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _carrier(db, "8830001")
        await _holder(db, carrier.id, "carrier/file")
        await _holder(db, None, "platform/file")
        plain = await _user(db, "scope-plain@example.com")
        admin = await _user(db, "scope-admin@example.com", SystemRoleEnum.admin)
        await db.commit()

        assert (await _get(client, plain)).status_code == 404
        resp = await _get(client, admin)
        assert resp.status_code == 200, resp.text
        assert resp.content == b"platform/file"
