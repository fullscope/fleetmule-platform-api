"""Per-role channel toggles hold on every read path, not only the message list.

A recruiter whose role is toggled on for Telegram only must not read email —
not through the contact timeline, the single-conversation read, the list and
its counts, search, unread counts, attachment and recording proxies, or the
socket. An owner (``inboxes.manage``) sees everything. Real role rows and the
real ``get_uc_carrier_scope`` throughout.
"""

from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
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
from pydantic import SecretStr
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_db, get_uc_dispatcher, get_uc_redis
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.db.models import UcConversationMember
from src.events.types import UcEventType
from src.main import app
from src.services.unifiedchat_service import ws_channel_visibility
from src.services.unifiedchat_service.channel_permissions import message_viewable_by
from src.services.unifiedchat_service.ws_channel_visibility import ChannelVisibility

CONTACTS = "/api/v1/unifiedchat/contacts"
CONVERSATIONS = "/api/v1/unifiedchat/conversations"
ATTACHMENTS = "/api/v1/unifiedchat/attachments"
VOICE = "/api/v1/unifiedchat/voice"

_display_ids = iter(range(9100, 9900))
_NOW = datetime.now(UTC)


async def _user(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="T",
        last_name="U",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return {"Authorization": f"Bearer {token}"}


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


class _World:
    """One carrier, one inbox whose recruiter role is on Telegram only."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def build(self, super_admin: User) -> "_World":
        db = self.db
        self.carrier = Client(
            name="C", usdot_number="4410001", driver_count=0, vehicle_count=0
        )
        await self.carrier.save(db)
        self.owner = await _user(db, "owner@view.example")
        await auto_assign_carrier_owner(db, user=self.owner, carrier=self.carrier)
        self.recruiter = await _user(db, "recruiter@view.example")
        await assign_carrier_role(
            db,
            user=self.recruiter,
            carrier_id=self.carrier.id,
            role_name="recruiter",
            actor=super_admin,
        )
        self.inbox = UcInbox(
            name="Dispatch",
            type=UcInboxType.custom,
            carrier_id=self.carrier.id,
            additional_attributes={
                "channel_role_permissions": {"telegram": {"recruiter": True}}
            },
        )
        await self.inbox.save(db)
        self.contact = UcContact(carrier_id=self.carrier.id, name="Driver")
        await self.contact.save(db)
        return self

    async def conversation(
        self, *messages: tuple[str | None, str], minutes_ago: int = 0
    ) -> UcConversation:
        conv = UcConversation(
            inbox_id=self.inbox.id,
            contact_id=self.contact.id,
            carrier_id=self.carrier.id,
            status="open",
            display_id=next(_display_ids),
        )
        await conv.save(self.db)
        for offset, (channel_type, content) in enumerate(messages):
            await self.message(conv, channel_type, content, minutes_ago - offset)
        return conv

    async def message(
        self,
        conv: UcConversation,
        channel_type: str | None,
        content: str,
        minutes_ago: int = 0,
        **attrs,
    ) -> UcMessage:
        msg = UcMessage(
            conversation_id=conv.id,
            inbox_id=self.inbox.id,
            carrier_id=self.carrier.id,
            contact_id=self.contact.id,
            content=content,
            message_type=(
                MessageType.activity if channel_type is None else MessageType.incoming
            ),
            channel_type=channel_type,
            status="sent",
            content_attributes=attrs,
        )
        msg.created_at = _NOW - timedelta(minutes=minutes_ago)
        await msg.save(self.db)
        return msg


@pytest_asyncio.fixture
async def world(db: AsyncSession, super_admin_user: User) -> _World:
    return await _World(db).build(super_admin_user)


TG = ChannelType.telegram
EMAIL = ChannelType.email


@contextmanager
def _telegram_proxy(user: User):
    """The Telegram file proxy, signed in as *user*, against a fake Bot API.

    Yields the file paths downloaded; ``getFile`` resolves an id to
    ``resolved/<id>`` and a download returns its path as the body.
    """
    downloads: list[str] = []

    class _FakeTelegram:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url: str, params: dict | None = None):
            if url.endswith("/getFile"):
                path = f"resolved/{params['file_id']}"
                return httpx.Response(
                    200, json={"ok": True, "result": {"file_path": path}}
                )
            path = url.split("/file/bottg-token/", 1)[1]
            downloads.append(path)
            return httpx.Response(
                200, content=path.encode(), headers={"content-type": "image/jpeg"}
            )

    settings = MagicMock()
    settings.unifiedchat.telegram.bot_token = SecretStr("tg-token")
    module = "src.api.v1.endpoints.uc_attachments"
    with (
        patch(f"{module}.authenticate_request", AsyncMock(return_value=user)),
        patch(f"{module}.get_settings", return_value=settings),
        patch(f"{module}.httpx.AsyncClient", _FakeTelegram),
    ):
        yield downloads


class TestContactTimeline:
    async def test_email_is_left_out_for_a_telegram_only_role(
        self, client: AsyncClient, world: _World
    ):
        await world.conversation((EMAIL, "salary offer"), (None, "assigned"))
        await world.conversation((TG, "on my way"), (EMAIL, "invoice attached"))

        resp = await client.get(
            f"{CONTACTS}/{world.contact.id}/messages", headers=_auth(world.recruiter)
        )

        assert resp.status_code == 200, resp.text
        # The email-only conversation is hidden entirely, its activity row too.
        assert {m["content"] for m in resp.json()} == {"on my way"}

    async def test_an_owner_sees_everything(self, client: AsyncClient, world: _World):
        await world.conversation((EMAIL, "salary offer"), (None, "assigned"))
        await world.conversation((TG, "on my way"), (EMAIL, "invoice attached"))

        resp = await client.get(
            f"{CONTACTS}/{world.contact.id}/messages", headers=_auth(world.owner)
        )

        assert {m["content"] for m in resp.json()} == {
            "salary offer",
            "assigned",
            "on my way",
            "invoice attached",
        }


class TestSingleConversation:
    async def test_an_email_only_conversation_reads_as_missing(
        self, client: AsyncClient, world: _World
    ):
        conv = await world.conversation((EMAIL, "salary offer"))

        hidden = await client.get(
            f"{CONVERSATIONS}/{conv.id}", headers=_auth(world.recruiter)
        )
        messages = await client.get(
            f"{CONVERSATIONS}/{conv.id}/messages/", headers=_auth(world.recruiter)
        )
        read = await client.post(
            f"{CONVERSATIONS}/{conv.id}/read", headers=_auth(world.recruiter)
        )
        shown = await client.get(
            f"{CONVERSATIONS}/{conv.id}", headers=_auth(world.owner)
        )

        assert hidden.status_code == 404
        assert messages.status_code == 404
        assert read.status_code == 404
        assert shown.status_code == 200

    async def test_an_email_only_conversations_members_read_as_missing(
        self, client: AsyncClient, world: _World
    ):
        hidden_conv = await world.conversation((EMAIL, "salary offer"))
        shown_conv = await world.conversation((TG, "on my way"))

        hidden = await client.get(
            f"{CONVERSATIONS}/{hidden_conv.id}/members",
            headers=_auth(world.recruiter),
        )
        shown = await client.get(
            f"{CONVERSATIONS}/{shown_conv.id}/members",
            headers=_auth(world.recruiter),
        )
        as_owner = await client.get(
            f"{CONVERSATIONS}/{hidden_conv.id}/members", headers=_auth(world.owner)
        )

        assert hidden.status_code == 404
        assert shown.status_code == 200, shown.text
        assert as_owner.status_code == 200, as_owner.text

    async def test_unread_count_and_preview_skip_email(
        self, client: AsyncClient, world: _World
    ):
        conv = await world.conversation(
            (TG, "one"), (TG, "two"), (EMAIL, "secret"), minutes_ago=10
        )

        as_recruiter = await client.get(
            f"{CONVERSATIONS}/{conv.id}", headers=_auth(world.recruiter)
        )
        as_owner = await client.get(
            f"{CONVERSATIONS}/{conv.id}", headers=_auth(world.owner)
        )

        assert as_recruiter.json()["unread_count"] == 2
        assert as_recruiter.json()["last_message"] is None
        assert as_owner.json()["unread_count"] == 3
        assert as_owner.json()["last_message"]["content"] == "secret"


class TestListAndCounts:
    async def test_pages_hold_every_visible_conversation(
        self, client: AsyncClient, world: _World
    ):
        """Hidden conversations interleave with visible ones in recency
        order; filtering after LIMIT returned short pages and the client
        stopped paging before reaching the rest."""
        visible = []
        for i in range(4):
            visible.append(await world.conversation((TG, f"tg {i}"), minutes_ago=4 * i))
            await world.conversation((EMAIL, f"mail {i}"), minutes_ago=4 * i + 1)
            await world.conversation((EMAIL, f"mail {i}b"), minutes_ago=4 * i + 2)

        seen: list[int] = []
        pages: list[int] = []
        for offset in range(0, 10, 2):
            resp = await client.get(
                f"{CONVERSATIONS}/",
                params={"carrier_id": world.carrier.id, "limit": 2, "offset": offset},
                headers=_auth(world.recruiter),
            )
            assert resp.status_code == 200, resp.text
            pages.append(len(resp.json()))
            seen.extend(c["id"] for c in resp.json())

        assert seen == [c.id for c in visible]
        assert pages == [2, 2, 0, 0, 0]

    async def test_counts_match_the_list_including_search(
        self, client: AsyncClient, world: _World
    ):
        await world.conversation((TG, "on my way"))
        await world.conversation((TG, "running late"), (EMAIL, "salary offer"))
        await world.conversation((EMAIL, "salary offer"))

        for params in ({}, {"q": "salary"}, {"q": "late"}, {"unread_only": True}):
            listed = await client.get(
                f"{CONVERSATIONS}/",
                params={"carrier_id": world.carrier.id, **params},
                headers=_auth(world.recruiter),
            )
            counts = await client.get(
                f"{CONVERSATIONS}/counts",
                params={"carrier_id": world.carrier.id, **params},
                headers=_auth(world.recruiter),
            )
            assert counts.json()["all"] == len(listed.json()), params

        # The email text is not searchable by someone who cannot read it.
        searched = await client.get(
            f"{CONVERSATIONS}/",
            params={"carrier_id": world.carrier.id, "q": "salary"},
            headers=_auth(world.recruiter),
        )
        assert searched.json() == []
        owner_search = await client.get(
            f"{CONVERSATIONS}/counts",
            params={"carrier_id": world.carrier.id, "q": "salary"},
            headers=_auth(world.owner),
        )
        assert owner_search.json()["all"] == 2


class TestAttachmentsAndRecordings:
    async def test_proxies_refuse_a_channel_the_role_cannot_view(
        self, client: AsyncClient, world: _World
    ):
        conv = await world.conversation((TG, "hi"))
        email = await world.message(
            conv,
            EMAIL,
            "see attached",
            attachments=[{"attachment_id": "att-email-1", "provider": "resend"}],
        )
        sms = await world.message(
            conv,
            ChannelType.sms,
            "photo",
            attachments=[{"attachment_id": "att-sms-1", "s3_key": "k"}],
        )
        call = await world.message(conv, ChannelType.phone_call, "call")
        call.source_id = "CA-view-1"
        call.content_attributes = {
            "data": {"recording_url": "https://api.twilio.com/r"}
        }
        await call.save(world.db)

        with (
            patch(
                "src.api.v1.endpoints.uc_attachments.authenticate_request",
                AsyncMock(return_value=world.recruiter),
            ),
            patch(
                "src.api.v1.endpoints.uc_twilio_voice.authenticate_request",
                AsyncMock(return_value=world.recruiter),
            ),
        ):
            email_resp = await client.get(f"{ATTACHMENTS}/email/att-email-1")
            sms_resp = await client.get(f"{ATTACHMENTS}/sms/att-sms-1")
            recording = await client.get(f"{VOICE}/recording/CA-view-1")

        assert email_resp.status_code == 404
        assert sms_resp.status_code == 404
        assert recording.status_code == 404
        assert not await message_viewable_by(world.db, world.recruiter, email)
        assert not await message_viewable_by(world.db, world.recruiter, sms)
        assert await message_viewable_by(world.db, world.owner, email)
        assert await message_viewable_by(world.db, world.owner, sms)

    async def test_telegram_file_is_served_only_to_a_role_on_telegram(
        self, client: AsyncClient, world: _World
    ):
        conv = await world.conversation((EMAIL, "hello"))
        await world.message(conv, EMAIL, "fwd", telegram_file_id="file-xyz")
        tg = await world.message(conv, TG, "photo", telegram_file_id="file-abc")
        stranger = await _user(world.db, "stranger@view.example")

        with patch(
            "src.api.v1.endpoints.uc_attachments.authenticate_request",
            AsyncMock(return_value=world.recruiter),
        ):
            # Held only by an email message: not the recruiter's to open.
            refused = await client.get(f"{ATTACHMENTS}/telegram/file-xyz")

        assert refused.status_code == 404
        assert await message_viewable_by(world.db, world.recruiter, tg)
        assert not await message_viewable_by(world.db, stranger, tg)

    async def test_a_single_file_and_an_album_item_are_served_on_telegram(
        self, client: AsyncClient, world: _World
    ):
        conv = await world.conversation((TG, "hello"))
        await world.message(
            conv,
            TG,
            "photo",
            telegram_file_id="file-one",
            telegram_file_path="photos/one.jpg",
        )
        await world.message(
            conv,
            TG,
            "album",
            attachments=[
                {"telegram_file_id": "file-a1", "file_name": "a1.jpg"},
                {"telegram_file_id": "file-a2", "file_name": "a2.jpg"},
            ],
        )

        with _telegram_proxy(world.recruiter) as downloads:
            single = await client.get(f"{ATTACHMENTS}/telegram/file-one")
            album = await client.get(f"{ATTACHMENTS}/telegram/file-a2")
            # A prefix of a held id is not a held id.
            partial = await client.get(f"{ATTACHMENTS}/telegram/file-a")

        assert single.status_code == 200, single.text
        assert album.status_code == 200, album.text
        assert downloads == ["photos/one.jpg", "resolved/file-a2"]
        assert album.content == b"resolved/file-a2"
        assert partial.status_code == 404

    async def test_an_album_item_on_a_channel_the_role_lacks_is_not_served(
        self, client: AsyncClient, world: _World
    ):
        hidden = UcInbox(
            name="Hidden",
            type=UcInboxType.custom,
            carrier_id=world.carrier.id,
            additional_attributes={
                "channel_role_permissions": {"email": {"recruiter": True}}
            },
        )
        await hidden.save(world.db)
        conv = await world.conversation((TG, "hello"))
        conv.inbox_id = hidden.id
        await conv.save(world.db)
        await world.message(
            conv, TG, "album", attachments=[{"telegram_file_id": "file-h1"}]
        )

        with _telegram_proxy(world.recruiter) as downloads:
            refused = await client.get(f"{ATTACHMENTS}/telegram/file-h1")
        with _telegram_proxy(world.owner) as owner_downloads:
            served = await client.get(f"{ATTACHMENTS}/telegram/file-h1")

        assert refused.status_code == 404
        assert downloads == []
        assert served.status_code == 200, served.text
        assert owner_downloads == ["resolved/file-h1"]


class TestCallsFollowThePhoneChannel:
    """Taking, handing on and registering for calls needs the phone channel,
    on RingCentral as on Twilio. The recruiter (Telegram only) is a carrier
    member and still gets nothing; a driver_ops role toggled on for phone
    does, as does the owner."""

    @pytest_asyncio.fixture
    async def phone(self, world: _World, super_admin_user: User) -> User:
        operator = await _user(world.db, "phone@view.example")
        await assign_carrier_role(
            world.db,
            user=operator,
            carrier_id=world.carrier.id,
            role_name="driver_ops",
            actor=super_admin_user,
        )
        world.inbox.additional_attributes = {
            "channel_role_permissions": {
                "telegram": {"recruiter": True},
                "phone": {"driver_ops": True},
            },
            "channels": {"phone": {"provider": "ringcentral"}},
        }
        await world.inbox.save(world.db)
        return operator

    @pytest_asyncio.fixture
    async def dispatcher(self):
        dispatcher = MagicMock()
        dispatcher.dispatch = AsyncMock()
        app.dependency_overrides[get_uc_dispatcher] = lambda: dispatcher
        app.dependency_overrides[get_uc_redis] = lambda: MagicMock()
        return dispatcher

    @staticmethod
    @contextmanager
    def _ringcentral():
        service = MagicMock()
        service.is_configured.return_value = True
        service.extension = "101"
        service.from_number = "+15550001111"
        service.create_webrtc_credentials = AsyncMock(
            return_value={
                "server_url": "https://rc.example",
                "access_token": "rc-token",
                "expires_at": 1,
            }
        )
        service.transfer_call = AsyncMock()
        with patch(
            "src.api.v1.endpoints.uc_ringcentral_voice."
            "get_ringcentral_service_for_inbox",
            return_value=service,
        ):
            yield service

    async def _inbound_call(self, world: _World, sid: str) -> UcMessage:
        conv = await world.conversation((TG, "hello"))
        call = await world.message(
            conv,
            ChannelType.phone_call,
            "Incoming call",
            data={"call_direction": "inbound", "status": "ringing", "party_id": "p1"},
        )
        call.source_id = sid
        await call.save(world.db)
        return call

    async def test_ringcentral_tokens_follow_the_phone_channel(
        self, client: AsyncClient, world: _World, phone: User
    ):
        with self._ringcentral():
            minted = {
                user.email: await client.post(
                    f"{VOICE}/ringcentral/tokens", headers=_auth(user)
                )
                for user in (world.recruiter, phone, world.owner)
            }
            refused = await client.post(
                f"{VOICE}/ringcentral/refresh/{world.inbox.id}",
                headers=_auth(world.recruiter),
            )
            refreshed = await client.post(
                f"{VOICE}/ringcentral/refresh/{world.inbox.id}", headers=_auth(phone)
            )

        def inbox_ids(resp) -> list[int]:
            assert resp.status_code == 200, resp.text
            return [t["inbox_id"] for t in resp.json()["tokens"]]

        assert inbox_ids(minted[world.recruiter.email]) == []
        assert inbox_ids(minted[phone.email]) == [world.inbox.id]
        assert inbox_ids(minted[world.owner.email]) == [world.inbox.id]
        assert refused.status_code == 404
        assert refreshed.status_code == 200, refreshed.text
        assert refreshed.json()["access_token"] == "rc-token"

    async def test_ringcentral_switch_needs_the_phone_channel(
        self, client: AsyncClient, world: _World, phone: User, dispatcher
    ):
        await self._inbound_call(world, "rc-session-1")
        url = f"{VOICE}/ringcentral/calls/rc-session-1/switch"

        with self._ringcentral() as service:
            refused = await client.post(url, headers=_auth(world.recruiter))
            assert service.transfer_call.await_count == 0
            switched = await client.post(url, headers=_auth(phone))

        assert refused.status_code == 404
        assert switched.status_code == 200, switched.text
        service.transfer_call.assert_awaited_once_with(
            "rc-session-1", "p1", extension_number="101"
        )

    async def test_twilio_switch_routes_need_the_phone_channel(
        self, client: AsyncClient, world: _World, phone: User, dispatcher
    ):
        await self._inbound_call(world, "CA-switch-view-1")
        candidates = f"{VOICE}/calls/CA-switch-view-1/switch-candidates"
        switch = f"{VOICE}/calls/CA-switch-view-1/switch"
        module = "src.api.v1.endpoints.uc_twilio_voice"
        twilio = MagicMock()
        online = [
            f"operator-{world.owner.id}-{world.inbox.id}-aa",
            f"operator-{phone.id}-{world.inbox.id}-bb",
        ]

        with (
            patch(f"{module}.get_online_operators", AsyncMock(return_value=online)),
            patch(f"{module}.get_busy_user_ids", AsyncMock(return_value=set())),
            patch(f"{module}.build_twilio_client_for_inbox", return_value=twilio),
        ):
            refused = [
                await client.get(candidates, headers=_auth(world.recruiter)),
                await client.post(switch, headers=_auth(world.recruiter)),
            ]
            assert twilio.calls.call_count == 0
            counted = await client.get(candidates, headers=_auth(phone))
            switched = await client.post(switch, headers=_auth(phone))

        assert [r.status_code for r in refused] == [404, 404]
        assert counted.status_code == 200, counted.text
        assert counted.json()["count"] == 1
        assert switched.status_code == 200, switched.text
        twilio.calls.assert_called_once_with("CA-switch-view-1")

    async def test_answering_joins_only_a_role_on_the_phone_channel(
        self, client: AsyncClient, world: _World, phone: User
    ):
        call = await self._inbound_call(world, "CA-answer-view-1")
        url = f"{VOICE}/calls/CA-answer-view-1/answered"

        # Best-effort route: a caller who cannot see the call gets the same
        # silent 204 as an unknown CallSid, and is not added.
        refused = await client.post(url, headers=_auth(world.recruiter))
        answered = await client.post(url, headers=_auth(phone))

        members = await world.db.exec(
            select(UcConversationMember.user_id).where(
                UcConversationMember.conversation_id == call.conversation_id
            )
        )
        assert refused.status_code == 204
        assert answered.status_code == 204
        assert list(members.all()) == [phone.id]


class TestSocket:
    @staticmethod
    def _factory(db: AsyncSession):
        @asynccontextmanager
        async def _session():
            yield db

        return _session

    async def test_message_events_follow_the_toggles(self, db, world: _World):
        recruiter = ChannelVisibility(self._factory(db), world.recruiter)
        owner = ChannelVisibility(self._factory(db), world.owner)
        created = UcEventType.MESSAGE_CREATED.value
        email_event = {
            "carrier_id": world.carrier.id,
            "inbox_id": world.inbox.id,
            "channel_type": EMAIL,
            "content_preview": "salary offer",
        }
        tg_event = {**email_event, "channel_type": TG}
        call_event = {"carrier_id": world.carrier.id, "inbox_id": world.inbox.id}

        assert not await recruiter.allows(created, email_event)
        assert await recruiter.allows(created, tg_event)
        assert not await recruiter.allows(
            UcEventType.CALL_STATUS_UPDATED.value, call_event
        )
        assert not await recruiter.allows(
            UcEventType.CONVERSATION_CREATED.value, email_event
        )
        # Events that are not about a message are the carrier scope's call.
        assert await recruiter.allows(UcEventType.INBOX_UPDATED.value, email_event)
        assert await owner.allows(created, email_event)
        assert await owner.allows(UcEventType.CALL_STATUS_UPDATED.value, call_event)

    async def test_a_shared_number_call_rings_only_roles_on_phone(
        self, db, world: _World
    ):
        primary = UcInbox(name="Primary", type=UcInboxType.primary, carrier_id=None)
        await primary.save(db)
        toggles = {"telegram": {"recruiter": True}}
        world.inbox.additional_attributes = {
            "channel_role_permissions": toggles,
            "channel_defaults": {"phone": {"use_system_default": True}},
        }
        await world.inbox.save(db)
        ringing = {
            "carrier_id": None,
            "inbox_id": primary.id,
            "audience_carrier_ids": [world.carrier.id],
            "contact_phone": "+15550001111",
            "contact_name": "Driver",
        }
        status = UcEventType.CALL_STATUS_UPDATED.value
        created = UcEventType.MESSAGE_CREATED.value
        call_message = {**ringing, "channel_type": ChannelType.phone_call}

        recruiter = ChannelVisibility(self._factory(db), world.recruiter)
        assert not await recruiter.allows(status, ringing)
        assert not await recruiter.allows(created, call_message)
        assert await ChannelVisibility(self._factory(db), world.owner).allows(
            status, ringing
        )

        world.inbox.additional_attributes = {
            **world.inbox.additional_attributes,
            "channel_role_permissions": {**toggles, "phone": {"recruiter": True}},
        }
        await world.inbox.save(db)
        on_phone = ChannelVisibility(self._factory(db), world.recruiter)
        assert await on_phone.allows(status, ringing)
        assert await on_phone.allows(created, call_message)

    async def test_a_shared_number_call_no_inbox_takes_reaches_only_a_manager(
        self, db, world: _World
    ):
        world.inbox.additional_attributes = {
            "channel_role_permissions": {"phone": {"recruiter": True}}
        }
        await world.inbox.save(db)
        ringing = {
            "carrier_id": None,
            "inbox_id": 999999,
            "audience_carrier_ids": [world.carrier.id],
        }
        status = UcEventType.CALL_STATUS_UPDATED.value

        assert not await ChannelVisibility(self._factory(db), world.recruiter).allows(
            status, ringing
        )
        assert await ChannelVisibility(self._factory(db), world.owner).allows(
            status, ringing
        )

    async def test_a_toggle_change_reaches_an_open_socket(self, db, world: _World):
        now = [0.0]
        recruiter = ChannelVisibility(
            self._factory(db), world.recruiter, clock=lambda: now[0]
        )
        event = {
            "carrier_id": world.carrier.id,
            "inbox_id": world.inbox.id,
            "channel_type": EMAIL,
        }
        created = UcEventType.MESSAGE_CREATED.value
        assert not await recruiter.allows(created, event)

        world.inbox.additional_attributes = {
            "channel_role_permissions": {
                "telegram": {"recruiter": True},
                "email": {"recruiter": True},
            }
        }
        await world.inbox.save(db)

        now[0] = ws_channel_visibility.REFRESH_SECONDS - 1
        assert not await recruiter.allows(created, event)
        now[0] = ws_channel_visibility.REFRESH_SECONDS + 1
        assert await recruiter.allows(created, event)

    async def test_an_event_without_its_inbox_reaches_only_a_manager(
        self, db, world: _World
    ):
        event = {"carrier_id": world.carrier.id, "channel_type": EMAIL}
        created = UcEventType.MESSAGE_CREATED.value
        assert not await ChannelVisibility(self._factory(db), world.recruiter).allows(
            created, event
        )
        assert await ChannelVisibility(self._factory(db), world.owner).allows(
            created, event
        )

    async def test_a_failed_lookup_withholds_the_event_and_keeps_going(
        self, db, world: _World
    ):
        @asynccontextmanager
        async def _broken():
            raise RuntimeError("database unavailable")
            yield  # pragma: no cover

        visibility = ChannelVisibility(_broken, world.recruiter)
        event = {
            "carrier_id": world.carrier.id,
            "inbox_id": world.inbox.id,
            "channel_type": TG,
        }

        assert not await visibility.allows(UcEventType.MESSAGE_CREATED.value, event)
        # Not about a message: no lookup, still delivered.
        assert await visibility.allows(UcEventType.INBOX_UPDATED.value, event)


class TestACarrierConversationOnThePrimaryInbox:
    """A carrier's conversation can sit on the platform primary inbox — contact
    merge leaves a claimed guest's thread there, the carrier set on the
    conversation and not on its messages. It is judged at its carrier, by the
    toggles of every inbox the carrier owns, on every path: the owner and a
    role toggled on see it; a role toggled off, another carrier's owner and an
    admin with no role there do not. Before, the list and counts dropped it
    while the single read showed it to every member, toggles ignored, and the
    proxies refused its messages to everyone but platform staff."""

    @pytest_asyncio.fixture
    async def setup(self, db: AsyncSession, world: _World, super_admin_user: User):
        primary = UcInbox(name="Primary", type=UcInboxType.primary, carrier_id=None)
        await primary.save(db)
        viewer = await _user(db, "viewer@view.example")
        await assign_carrier_role(
            db,
            user=viewer,
            carrier_id=world.carrier.id,
            role_name="viewer",
            actor=super_admin_user,
        )
        other = Client(
            name="O", usdot_number="4410002", driver_count=0, vehicle_count=0
        )
        await other.save(db)
        other_owner = await _user(db, "other-owner@view.example")
        await auto_assign_carrier_owner(db, user=other_owner, carrier=other)
        admin = User(
            email="admin@view.example",
            first_name="A",
            last_name="D",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.admin,
            is_active=True,
        )
        await admin.save(db)

        conv = UcConversation(
            inbox_id=primary.id,
            contact_id=world.contact.id,
            carrier_id=world.carrier.id,
            status="open",
            display_id=next(_display_ids),
        )
        await conv.save(db)
        messages = {}
        # Oldest first, so the email is the newest message by time and by id.
        for minutes_ago, channel_type, content, attrs in [
            (2, ChannelType.phone_call, "call", {}),
            (1, TG, "on my way", {"telegram_file_id": "file-tg"}),
            (0, EMAIL, "salary offer", {"telegram_file_id": "file-mail"}),
        ]:
            # As merge leaves them: on the primary inbox, with no carrier.
            msg = UcMessage(
                conversation_id=conv.id,
                inbox_id=primary.id,
                carrier_id=None,
                contact_id=world.contact.id,
                content=content,
                message_type=MessageType.incoming,
                channel_type=channel_type,
                status="sent",
                content_attributes=attrs,
            )
            msg.created_at = _NOW - timedelta(minutes=minutes_ago)
            await msg.save(db)
            messages[content] = msg
        self.primary, self.conv, self.messages = primary, conv, messages
        self.viewer, self.other_owner, self.admin = viewer, other_owner, admin
        return world

    async def _listed(self, client: AsyncClient, user: User) -> tuple[list, int]:
        listed = await client.get(f"{CONVERSATIONS}/", headers=_auth(user))
        counts = await client.get(f"{CONVERSATIONS}/counts", headers=_auth(user))
        assert listed.status_code == 200, listed.text
        assert counts.status_code == 200, counts.text
        return [c["id"] for c in listed.json()], counts.json()["all"]

    async def test_list_and_counts_show_it_to_its_carrier_only(
        self, client: AsyncClient, setup: _World
    ):
        world = setup
        conv_id = self.conv.id

        assert await self._listed(client, world.owner) == ([conv_id], 1)
        assert await self._listed(client, world.recruiter) == ([conv_id], 1)
        for outsider in (self.viewer, self.other_owner, self.admin):
            assert await self._listed(client, outsider) == ([], 0), outsider.email

        listed = await client.get(f"{CONVERSATIONS}/", headers=_auth(world.recruiter))
        # The newest message is the email: not previewed to a Telegram role.
        assert listed.json()[0]["last_message"] is None
        owner_listed = await client.get(f"{CONVERSATIONS}/", headers=_auth(world.owner))
        assert owner_listed.json()[0]["last_message"]["content"] == "salary offer"

    async def test_single_read_messages_and_timeline_agree_with_the_list(
        self, client: AsyncClient, setup: _World
    ):
        world = setup
        conv_url = f"{CONVERSATIONS}/{self.conv.id}"
        timeline_url = f"{CONTACTS}/{world.contact.id}/messages"

        def contents(resp) -> set[str]:
            assert resp.status_code == 200, resp.text
            return {m["content"] for m in resp.json()}

        everything = {"salary offer", "on my way", "call"}
        assert (
            await client.get(conv_url, headers=_auth(world.owner))
        ).status_code == 200
        assert (
            contents(
                await client.get(f"{conv_url}/messages/", headers=_auth(world.owner))
            )
            == everything
        )
        assert (
            contents(await client.get(timeline_url, headers=_auth(world.owner)))
            == everything
        )

        recruiter = await client.get(conv_url, headers=_auth(world.recruiter))
        assert recruiter.status_code == 200, recruiter.text
        assert recruiter.json()["unread_count"] == 1
        assert contents(
            await client.get(f"{conv_url}/messages/", headers=_auth(world.recruiter))
        ) == {"on my way"}
        assert contents(
            await client.get(timeline_url, headers=_auth(world.recruiter))
        ) == {"on my way"}

        for path in ("", "/messages/"):
            hidden = await client.get(f"{conv_url}{path}", headers=_auth(self.viewer))
            assert hidden.status_code == 404, path
        assert (
            contents(await client.get(timeline_url, headers=_auth(self.viewer)))
            == set()
        )
        for outsider in (self.other_owner, self.admin):
            refused = await client.get(conv_url, headers=_auth(outsider))
            assert refused.status_code == 403, outsider.email

    async def test_the_toggles_of_every_carrier_inbox_apply_and_only_there(
        self, client: AsyncClient, setup: _World
    ):
        """Email toggled on for the recruiter at a second carrier inbox opens
        the email here, and leaves a conversation on the first inbox — whose
        toggles say Telegram only — as it was."""
        world = setup
        await UcInbox(
            name="Recruiting",
            type=UcInboxType.custom,
            carrier_id=world.carrier.id,
            additional_attributes={
                "channel_role_permissions": {"email": {"recruiter": True}}
            },
        ).save(world.db)
        own = await world.conversation((EMAIL, "own inbox mail"))

        here = await client.get(
            f"{CONVERSATIONS}/{self.conv.id}/messages/", headers=_auth(world.recruiter)
        )
        there = await client.get(
            f"{CONVERSATIONS}/{own.id}", headers=_auth(world.recruiter)
        )

        assert {m["content"] for m in here.json()} == {"salary offer", "on my way"}
        assert there.status_code == 404
        listed, count = await self._listed(client, world.recruiter)
        assert (listed, count) == ([self.conv.id], 1)

    async def test_attachments_and_recordings_follow_the_same_rule(
        self, client: AsyncClient, setup: _World
    ):
        world = setup
        email, tg = self.messages["salary offer"], self.messages["on my way"]
        call = self.messages["call"]
        call.source_id = "CA-primary-1"
        call.content_attributes = {
            "data": {"recording_url": "https://api.twilio.com/r"}
        }
        await call.save(world.db)

        for msg in (email, tg, call):
            assert await message_viewable_by(world.db, world.owner, msg)
        assert await message_viewable_by(world.db, world.recruiter, tg)
        assert not await message_viewable_by(world.db, world.recruiter, email)
        assert not await message_viewable_by(world.db, world.recruiter, call)
        for outsider in (self.viewer, self.other_owner, self.admin):
            assert not await message_viewable_by(world.db, outsider, tg), outsider.email

        with _telegram_proxy(world.recruiter) as downloads:
            served = await client.get(f"{ATTACHMENTS}/telegram/file-tg")
            refused = await client.get(f"{ATTACHMENTS}/telegram/file-mail")
        with _telegram_proxy(self.viewer) as viewer_downloads:
            viewer_refused = await client.get(f"{ATTACHMENTS}/telegram/file-tg")
        with patch(
            "src.api.v1.endpoints.uc_twilio_voice.authenticate_request",
            AsyncMock(return_value=world.recruiter),
        ):
            recording = await client.get(f"{VOICE}/recording/CA-primary-1")

        assert served.status_code == 200, served.text
        assert downloads == ["resolved/file-tg"]
        assert refused.status_code == 404
        assert viewer_refused.status_code == 404
        assert viewer_downloads == []
        assert recording.status_code == 404

    async def test_sending_on_it_needs_the_channel(
        self, client: AsyncClient, setup: _World
    ):
        world = setup
        dispatcher = MagicMock()
        dispatcher.dispatch = AsyncMock()
        app.dependency_overrides[get_uc_dispatcher] = lambda: dispatcher
        url = f"{CONVERSATIONS}/{self.conv.id}/messages/"

        email = await client.post(
            url,
            json={"content": "hi", "channel_type": EMAIL},
            headers=_auth(world.recruiter),
        )
        tg = await client.post(
            url, json={"content": "hi", "channel_type": TG}, headers=_auth(self.viewer)
        )

        assert email.status_code == 403, email.text
        assert tg.status_code == 403, tg.text

    async def test_socket_events_follow_the_same_rule(self, db, setup: _World):
        world = setup
        created = UcEventType.MESSAGE_CREATED.value

        def event(channel_type: str) -> dict:
            return {
                "carrier_id": world.carrier.id,
                "inbox_id": self.primary.id,
                "channel_type": channel_type,
            }

        def visibility(user: User) -> ChannelVisibility:
            return ChannelVisibility(TestSocket._factory(db), user)

        assert await visibility(world.owner).allows(created, event(EMAIL))
        assert await visibility(world.recruiter).allows(created, event(TG))
        assert not await visibility(world.recruiter).allows(created, event(EMAIL))
        for outsider in (self.viewer, self.other_owner, self.admin):
            assert not await visibility(outsider).allows(created, event(TG))
        # A platform event (no carrier) on the same inbox is platform staff's.
        platform = {**event(EMAIL), "carrier_id": None}
        assert await visibility(self.admin).allows(created, platform)
        assert not await visibility(world.owner).allows(created, platform)
