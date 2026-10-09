"""
Integration tests for UC conversation endpoints.

Endpoints tested:
  GET    /api/v1/unifiedchat/conversations/
  POST   /api/v1/unifiedchat/conversations/
  GET    /api/v1/unifiedchat/conversations/{id}
  PATCH  /api/v1/unifiedchat/conversations/{id}
  POST   /api/v1/unifiedchat/conversations/{id}/read
  POST   /api/v1/unifiedchat/conversations/{id}/restore
  DELETE /api/v1/unifiedchat/conversations/{id}
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import ASGITransport, AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import (
    UcScope,
    get_carrier_ids,
    get_uc_carrier_scope,
    get_uc_db,
    get_uc_dispatcher,
)
from src.db import get_db
from src.db.models import (
    UcContact,
    UcConversation,
    UcConversationMember,
    UcConversationParticipant,
    UcInbox,
    UcMessage,
)
from src.main import app
from tests.conftest import requires_agent_policy_core

BASE = "/api/v1/unifiedchat/conversations"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Default test carrier id used by the helpers below.  The CRUD tests in this
# module are orthogonal to the UC membership-only policy, so the fixture's
# scope override (see ``uc_client``) treats this id as in-scope for admin.
# Tests that exercise platform-primary-inbox semantics (``carrier_id IS NULL``)
# pass ``carrier_id=None`` explicitly and exercise the policy refusal.
_DEFAULT_CARRIER_ID = 1


async def _make_inbox(
    db: AsyncSession,
    carrier_id: int | None = _DEFAULT_CARRIER_ID,
    name: str = "Test Inbox",
    email: str | None = "inbox@test.com",
    phone_number: str | None = None,
) -> UcInbox:
    inbox = UcInbox(
        carrier_id=carrier_id,
        name=name,
        email=email,
        phone_number=phone_number,
    )
    await inbox.save(db)
    return inbox


async def _make_contact(
    db: AsyncSession,
    carrier_id: int | None = _DEFAULT_CARRIER_ID,
    email: str | None = "contact@test.com",
    phone_number: str | None = None,
    name: str = "Test Contact",
    is_guest: bool = True,
    is_blocked: bool = False,
) -> UcContact:
    contact = UcContact(
        carrier_id=carrier_id,
        email=email,
        phone_number=phone_number,
        name=name,
        is_guest=is_guest,
        is_blocked=is_blocked,
    )
    await contact.save(db)
    return contact


async def _make_conversation(
    db: AsyncSession,
    inbox_id: int,
    contact_id: int,
    carrier_id: int | None = _DEFAULT_CARRIER_ID,
    status: str = "open",
) -> UcConversation:
    # Compute next display_id manually
    result = await db.exec(select(UcConversation))
    existing = result.all()
    display_id = max((c.display_id for c in existing), default=0) + 1

    conv = UcConversation(
        inbox_id=inbox_id,
        contact_id=contact_id,
        carrier_id=carrier_id,
        status=status,
        display_id=display_id,
    )
    await conv.save(db)
    return conv


async def _make_message(
    db: AsyncSession,
    conversation_id: int,
    inbox_id: int,
    content: str = "Hello",
    channel_type: str = "email",
    message_type: str = "incoming",
) -> UcMessage:
    msg = UcMessage(
        conversation_id=conversation_id,
        inbox_id=inbox_id,
        content=content,
        channel_type=channel_type,
        message_type=message_type,
    )
    await msg.save(db)
    return msg


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def uc_client(db: AsyncSession, admin_user: User, admin_token: str):
    """AsyncClient with UC dependency overrides for admin user.

    The admin is given a permissive UC carrier scope (every distinct
    ``carrier_id`` present on UC inbox / contact / conversation rows at
    request time, plus the default test carrier id).  In production every
    user — admins included — must hold an explicit ``user_carrier_roles``
    row; pre-assigning that for the CRUD tests below would just be
    ceremony.  Tests that specifically verify the membership-only policy
    override ``get_uc_carrier_scope`` themselves to a narrower set.
    """
    mock_dispatcher = AsyncMock()
    mock_dispatcher.dispatch = AsyncMock()

    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    async def override_get_uc_dispatcher(request=None):
        return mock_dispatcher

    async def override_carrier_scope():
        ids: set[int] = {_DEFAULT_CARRIER_ID}
        for col in (
            UcConversation.carrier_id,
            UcContact.carrier_id,
            UcInbox.carrier_id,
        ):
            result = await db.exec(select(col).where(col.isnot(None)))
            ids.update(result.all())
        return UcScope(carrier_ids=list(ids), include_null=True)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db
    app.dependency_overrides[get_uc_dispatcher] = override_get_uc_dispatcher
    app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope

    # The admin is the actor for these tests and is also assigned as a member in
    # a couple of them; give it a real ``user_carrier_roles`` row for the default
    # carrier so ``add_conversation_member``'s membership check passes.
    await _grant_membership(db, admin_user, _DEFAULT_CARRIER_ID)

    # These CRUD tests use a permissive scope override instead of real
    # ``user_carrier_roles`` rows (see docstring above). The per-role channel
    # access check resolves ``inboxes.manage`` from those rows, so treat the
    # permissive admin as an unrestricted inbox manager here. Real per-role
    # enforcement is covered in ``test_uc_channel_permissions.py``.
    with (
        patch(
            "src.services.unifiedchat_service.channel_permissions.has_carrier_permission",
            new=AsyncMock(return_value=True),
        ),
        patch(
            "src.api.v1.endpoints.uc_conversations.has_carrier_permission",
            new=AsyncMock(return_value=True),
        ),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            yield ac, mock_dispatcher, admin_token

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# TestListConversations
# ---------------------------------------------------------------------------


class TestListConversations:
    async def test_list_conversations_returns_empty_list(self, uc_client: tuple):
        """GET / with no conversations returns empty list."""
        ac, _, token = uc_client
        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        assert response.json() == []

    async def test_list_conversations_admin_sees_primary_inbox_rows(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Admin/super_admin see ``carrier_id IS NULL`` conversations
        (platform primary inbox) in addition to their member carriers."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=None)
        contact = await _make_contact(db, carrier_id=None)
        await _make_conversation(db, inbox.id, contact.id, carrier_id=None)
        await _make_conversation(db, inbox.id, contact.id, carrier_id=None)

        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        assert len(response.json()) == 2

    async def test_list_conversations_filter_by_inbox_id(
        self, uc_client: tuple, db: AsyncSession
    ):
        """?inbox_id= filters conversations to that inbox only."""
        ac, _, token = uc_client
        inbox1 = await _make_inbox(db, name="Inbox A", email="a@test.com")
        inbox2 = await _make_inbox(db, name="Inbox B", email="b@test.com")
        contact = await _make_contact(db)

        await _make_conversation(db, inbox1.id, contact.id)
        await _make_conversation(db, inbox2.id, contact.id)

        response = await ac.get(
            BASE + f"/?inbox_id={inbox1.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["inbox_id"] == inbox1.id

    async def test_list_conversations_filter_by_status(
        self, uc_client: tuple, db: AsyncSession
    ):
        """?status_filter= returns only conversations with that status."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)

        await _make_conversation(db, inbox.id, contact.id, status="open")
        await _make_conversation(db, inbox.id, contact.id, status="resolved")

        response = await ac.get(
            BASE + "/?status_filter=open",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["status"] == "open"

    async def test_list_conversations_includes_unread_count(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """Each conversation item carries an unread_count field."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        # Create a message — no participant row means it is unread
        await _make_message(db, conv.id, inbox.id, content="Unread msg")

        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["unread_count"] == 1

    async def test_list_conversations_includes_last_message(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Each conversation item includes a last_message when messages exist."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        await _make_message(db, conv.id, inbox.id, content="First")
        await _make_message(db, conv.id, inbox.id, content="Last")

        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["last_message"] is not None
        assert data[0]["last_message"]["content"] == "Last"

    async def test_list_conversations_filter_by_channel_type(
        self, uc_client: tuple, db: AsyncSession
    ):
        """?channel_type= keeps only conversations whose latest message is on
        the requested channel."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)

        email_conv = await _make_conversation(db, inbox.id, contact.id)
        await _make_message(db, email_conv.id, inbox.id, channel_type="email")
        tg_conv = await _make_conversation(db, inbox.id, contact.id)
        await _make_message(db, tg_conv.id, inbox.id, channel_type="telegram")

        response = await ac.get(
            BASE + "/?channel_type=email",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["id"] == email_conv.id

    async def test_list_conversations_filter_by_phone_spans_sms_and_call(
        self, uc_client: tuple, db: AsyncSession
    ):
        """?channel_type=phone matches both SMS and voice-call messages."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)

        sms_conv = await _make_conversation(db, inbox.id, contact.id)
        await _make_message(db, sms_conv.id, inbox.id, channel_type="sms")
        call_conv = await _make_conversation(db, inbox.id, contact.id)
        await _make_message(db, call_conv.id, inbox.id, channel_type="phone_call")
        email_conv = await _make_conversation(db, inbox.id, contact.id)
        await _make_message(db, email_conv.id, inbox.id, channel_type="email")

        response = await ac.get(
            BASE + "/?channel_type=phone",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert {row["id"] for row in data} == {sms_conv.id, call_conv.id}

    async def test_list_conversations_channel_type_matches_latest_message(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Channel narrowing uses the latest message, mirroring the embedded
        last_message preview — an older email message doesn't keep a now-phone
        conversation in the email view."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        await _make_message(db, conv.id, inbox.id, channel_type="email")
        await _make_message(db, conv.id, inbox.id, channel_type="sms")

        email_resp = await ac.get(
            BASE + "/?channel_type=email",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert email_resp.status_code == 200
        assert email_resp.json() == []

        phone_resp = await ac.get(
            BASE + "/?channel_type=phone",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert phone_resp.status_code == 200
        assert len(phone_resp.json()) == 1

    async def test_list_conversations_filter_by_message_channel(
        self, uc_client: tuple, db: AsyncSession
    ):
        """?channel_type= also takes a single message channel — what the list's
        SMS and Calls chips send — so "sms" no longer includes calls."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        sms_conv = await _make_conversation(db, inbox.id, contact.id)
        await _make_message(db, sms_conv.id, inbox.id, channel_type="sms")
        call_conv = await _make_conversation(db, inbox.id, contact.id)
        await _make_message(db, call_conv.id, inbox.id, channel_type="phone_call")
        headers = {"Authorization": f"Bearer {token}"}

        for channel_type, expected in (
            ("sms", sms_conv.id),
            ("phone_call", call_conv.id),
        ):
            params = {"channel_type": channel_type}
            resp = await ac.get(BASE + "/", params=params, headers=headers)
            assert resp.status_code == 200
            assert [row["id"] for row in resp.json()] == [expected]

            counts = await ac.get(BASE + "/counts", params=params, headers=headers)
            assert counts.status_code == 200
            assert counts.json()["all"] == 1

    async def test_archived_filter_splits_archive_from_the_open_views(
        self, uc_client: tuple, db: AsyncSession
    ):
        """?archived=true is the Archive view (archived + legacy resolved);
        ?archived=false is every other view; omitted lists every status."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        convs = {
            status: await _make_conversation(db, inbox.id, contact.id, status=status)
            for status in ("open", "pending", "archived", "resolved")
        }
        headers = {"Authorization": f"Bearer {token}"}

        for archived, statuses in (
            ("true", {"archived", "resolved"}),
            ("false", {"open", "pending"}),
            (None, {"open", "pending", "archived", "resolved"}),
        ):
            params = {"archived": archived} if archived else {}
            resp = await ac.get(BASE + "/", params=params, headers=headers)
            assert resp.status_code == 200
            assert {row["id"] for row in resp.json()} == {convs[s].id for s in statuses}

            counts = await ac.get(BASE + "/counts", params=params, headers=headers)
            assert counts.status_code == 200
            assert counts.json()["all"] == len(statuses)

    async def test_unread_only_lists_conversations_with_unseen_messages(
        self, uc_client: tuple, db: AsyncSession, admin_user: User, test_user: User
    ):
        """?unread_only=true keeps exactly the conversations whose unread_count
        is above zero for the caller — another user's read state is ignored."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        # SQLite has no tz support; store naive UTC like the read endpoint tests.
        now = datetime.now(UTC).replace(tzinfo=None)

        async def conv_with_message(seen_at: datetime | None, user: User = admin_user):
            conv = await _make_conversation(db, inbox.id, contact.id)
            await _make_message(db, conv.id, inbox.id)
            if seen_at is not None:
                await UcConversationParticipant(
                    user_id=user.id, conversation_id=conv.id, last_seen_at=seen_at
                ).save(db)
            return conv

        never_opened = await conv_with_message(None)
        newer_message = await conv_with_message(now - timedelta(hours=1))
        await conv_with_message(now + timedelta(hours=1))  # seen
        seen_by_someone_else = await conv_with_message(
            now + timedelta(hours=1), user=test_user
        )
        await _make_conversation(db, inbox.id, contact.id)  # no messages
        headers = {"Authorization": f"Bearer {token}"}
        params = {"unread_only": "true"}

        resp = await ac.get(BASE + "/", params=params, headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert {row["id"] for row in data} == {
            never_opened.id,
            newer_message.id,
            seen_by_someone_else.id,
        }
        assert all(row["unread_count"] > 0 for row in data)

        counts = await ac.get(BASE + "/counts", params=params, headers=headers)
        assert counts.status_code == 200
        assert counts.json()["all"] == 3

    async def test_search_matches_contact_name_email_and_phone(
        self, uc_client: tuple, db: AsyncSession
    ):
        """?q= searches the whole conversation set server-side by contact name,
        email, or phone — phone ignoring formatting."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        fazliddin = await _make_contact(
            db,
            name="Fazliddin Mukhtorov",
            email="fazl@example.com",
            phone_number="+13479682822",
        )
        frank = await _make_contact(
            db, name="Frank Davis", email="frank@driver.io", phone_number=None
        )
        faz_conv = await _make_conversation(db, inbox.id, fazliddin.id)
        frank_conv = await _make_conversation(db, inbox.id, frank.id)
        headers = {"Authorization": f"Bearer {token}"}

        async def ids_for(q: str) -> set[int]:
            resp = await ac.get(BASE + "/", params={"q": q}, headers=headers)
            assert resp.status_code == 200
            return {row["id"] for row in resp.json()}

        assert await ids_for("mukhtorov") == {faz_conv.id}
        assert await ids_for("FRANK@driver") == {frank_conv.id}
        assert await ids_for("(347) 968-28") == {faz_conv.id}
        assert await ids_for("+1347968") == {faz_conv.id}
        assert await ids_for("   ") == {faz_conv.id, frank_conv.id}
        assert await ids_for("nobody") == set()
        # LIKE wildcards in the term are literal, not "match anything".
        assert await ids_for("%") == set()

    async def test_search_matches_telegram_group_title(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db, name="Someone")
        group = await _make_conversation(db, inbox.id, contact.id)
        group.telegram_chat_title = "Dispatch Night Shift"
        await group.save(db)
        await _make_conversation(db, inbox.id, contact.id)

        resp = await ac.get(
            BASE + "/",
            params={"q": "night shift"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert [row["id"] for row in resp.json()] == [group.id]

    async def test_counts_honor_search(self, uc_client: tuple, db: AsyncSession):
        """Tab badges reflect the search so they match the filtered list."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        match = await _make_contact(db, name="Guy Eugene")
        other = await _make_contact(db, name="Sneh Patel")
        await _make_conversation(db, inbox.id, match.id)
        await _make_conversation(db, inbox.id, other.id)

        resp = await ac.get(
            BASE + "/counts",
            params={"q": "eugene"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["all"] == 1

    async def test_search_matches_message_content(
        self, uc_client: tuple, db: AsyncSession
    ):
        """?q= finds words said anywhere in the conversation, not only in the
        latest message — but not in system activity rows."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        said = await _make_conversation(
            db, inbox.id, (await _make_contact(db, name="Ann")).id
        )
        await _make_message(db, said.id, inbox.id, content="Trailer 42 has a flat")
        await _make_message(db, said.id, inbox.id, content="ok thanks")
        activity = await _make_conversation(
            db, inbox.id, (await _make_contact(db, name="Bob")).id
        )
        await _make_message(
            db,
            activity.id,
            inbox.id,
            content="Flat tire workflow assigned",
            message_type="activity",
        )

        resp = await ac.get(
            BASE + "/",
            params={"q": "FLAT"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert [row["id"] for row in resp.json()] == [said.id]

    async def test_search_combines_with_contact_type(
        self, uc_client: tuple, db: AsyncSession
    ):
        """q inside a contact-type section: the contact join and the search
        EXISTS both reference uc_contacts and must not cancel each other out."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        guest_match = await _make_conversation(
            db, inbox.id, (await _make_contact(db, name="Guy Eugene")).id
        )
        await _make_conversation(
            db, inbox.id, (await _make_contact(db, name="Sneh Patel")).id
        )
        client_match = await _make_conversation(
            db,
            inbox.id,
            (await _make_contact(db, name="Eugene Logistics", is_guest=False)).id,
        )
        headers = {"Authorization": f"Bearer {token}"}

        for contact_type, expected in (
            ("guest", guest_match.id),
            ("client", client_match.id),
        ):
            params = {"q": "eugene", "contact_type": contact_type}
            resp = await ac.get(BASE + "/", params=params, headers=headers)
            assert resp.status_code == 200
            assert [row["id"] for row in resp.json()] == [expected]

            counts = await ac.get(BASE + "/counts", params=params, headers=headers)
            assert counts.status_code == 200
            assert counts.json()["all"] == 1

    async def test_search_combines_with_blocked_only(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        blocked_match = await _make_conversation(
            db,
            inbox.id,
            (await _make_contact(db, name="Spam Eugene", is_blocked=True)).id,
        )
        await _make_conversation(
            db,
            inbox.id,
            (await _make_contact(db, name="Spam Other", is_blocked=True)).id,
        )
        await _make_conversation(
            db, inbox.id, (await _make_contact(db, name="Guy Eugene")).id
        )
        headers = {"Authorization": f"Bearer {token}"}
        params = {"q": "eugene", "blocked_only": "true"}

        resp = await ac.get(BASE + "/", params=params, headers=headers)
        assert resp.status_code == 200
        assert [row["id"] for row in resp.json()] == [blocked_match.id]

        counts = await ac.get(BASE + "/counts", params=params, headers=headers)
        assert counts.status_code == 200
        assert counts.json()["all"] == 1


# ---------------------------------------------------------------------------
# TestGetConversation
# ---------------------------------------------------------------------------


class TestGetConversation:
    async def test_get_conversation_success(self, uc_client: tuple, db: AsyncSession):
        """GET /{id} returns the conversation for an admin user."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        response = await ac.get(
            BASE + f"/{conv.id}", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == conv.id
        assert data["inbox_id"] == inbox.id
        assert data["contact_id"] == contact.id

    async def test_get_conversation_not_found(self, uc_client: tuple):
        """GET /{id} returns 404 for a nonexistent conversation."""
        ac, _, token = uc_client
        response = await ac.get(
            BASE + "/99999", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 404

    async def test_get_conversation_forbidden_cross_tenant(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /{id} returns 403 when carrier_scope excludes the conversation's carrier."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=None)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier_id=42)

        async def override_carrier_scope():
            return UcScope(
                carrier_ids=[999], include_null=False
            )  # Different from conv.carrier_id=42

        app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope
        try:
            response = await ac.get(
                BASE + f"/{conv.id}", headers={"Authorization": f"Bearer {token}"}
            )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)


# ---------------------------------------------------------------------------
# TestStartConversation
# ---------------------------------------------------------------------------


class TestStartConversation:
    async def test_start_email_conversation_creates_contact_and_conversation(
        self, uc_client: tuple, db: AsyncSession
    ):
        """POST / creates a new contact and conversation for email channel."""
        ac, mock_dispatcher, token = uc_client
        inbox = await _make_inbox(db, email="inbox@test.com")

        payload = {
            "inbox_id": inbox.id,
            "channel": "email",
            "email": "newuser@example.com",
            "name": "New User",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["created"] is True
        assert data["conversation"]["id"] is not None
        assert data["conversation"]["contact"]["email"] == "newuser@example.com"
        mock_dispatcher.dispatch.assert_called()

    async def test_start_conversation_reuses_existing_contact(
        self, uc_client: tuple, db: AsyncSession
    ):
        """POST / reuses an existing contact matched by email."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, email="inbox@test.com")
        existing_contact = await _make_contact(db, email="existing@example.com")

        payload = {
            "inbox_id": inbox.id,
            "channel": "email",
            "email": "existing@example.com",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["conversation"]["contact_id"] == existing_contact.id

    async def test_start_conversation_inbox_not_found(self, uc_client: tuple):
        """POST / returns 404 when the inbox does not exist."""
        ac, _, token = uc_client
        payload = {
            "inbox_id": 99999,
            "channel": "email",
            "email": "someone@example.com",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_start_conversation_blocked_contact_rejected(
        self, uc_client: tuple, db: AsyncSession
    ):
        """POST / returns 400 when the matched contact is blocked."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, email="inbox@test.com")
        await _make_contact(db, email="blocked@example.com", is_blocked=True)

        payload = {
            "inbox_id": inbox.id,
            "channel": "email",
            "email": "blocked@example.com",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 400
        assert "blocked" in response.json()["detail"].lower()

    async def test_start_conversation_email_required_for_email_channel(
        self, uc_client: tuple, db: AsyncSession
    ):
        """POST / returns 422 when channel=email but email is missing."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, email="inbox@test.com")

        payload = {
            "inbox_id": inbox.id,
            "channel": "email",
            # email intentionally omitted
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# TestStartConversationDedupe — enforce one contact per carrier per
# (email-or-phone). Covers the profile-page action and the unified-inbox
# new-conversation flows.
# ---------------------------------------------------------------------------


class TestStartConversationDedupe:
    async def test_profile_click_populates_both_identifiers_on_create(
        self, uc_client: tuple, db: AsyncSession
    ):
        """When the caller (driver/candidate profile) provides both email and
        phone, the new contact is created with BOTH fields populated so the
        next inbound on either channel reuses it."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=7, email="inbox@test.com")

        payload = {
            "inbox_id": inbox.id,
            "channel": "email",
            "email": "alice@example.com",
            "phone_number": "+15555550100",
            "name": "Alice",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        contact = response.json()["conversation"]["contact"]
        assert contact["email"] == "alice@example.com"
        assert contact["phone_number"] == "+15555550100"
        assert contact["carrier_id"] == 7

    async def test_phone_only_lookup_finds_email_only_contact_when_both_supplied(
        self, uc_client: tuple, db: AsyncSession
    ):
        """An existing contact has email but no phone. A profile click on the
        phone field — knowing both — must find the existing contact via the
        email match (not create a phone-only duplicate)."""
        ac, _, token = uc_client
        inbox = await _make_inbox(
            db, carrier_id=7, email="inbox@test.com", phone_number="+15550000007"
        )
        existing = await _make_contact(
            db,
            carrier_id=7,
            email="alice@example.com",
            phone_number=None,
            is_guest=False,
        )

        payload = {
            "inbox_id": inbox.id,
            "channel": "phone",
            "email": "alice@example.com",
            "phone_number": "+15555550100",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        body = response.json()
        assert body["conversation"]["contact_id"] == existing.id

    async def test_existing_contact_backfilled_with_missing_channel(
        self, uc_client: tuple, db: AsyncSession
    ):
        """When a profile click reuses an existing contact and supplies the
        channel the contact was missing, the missing field is backfilled."""
        ac, _, token = uc_client
        inbox = await _make_inbox(
            db, carrier_id=7, email="inbox@test.com", phone_number="+15550000007"
        )
        existing = await _make_contact(
            db,
            carrier_id=7,
            email="alice@example.com",
            phone_number=None,
            is_guest=False,
        )

        payload = {
            "inbox_id": inbox.id,
            "channel": "phone",
            "email": "alice@example.com",
            "phone_number": "+15555550100",
        }
        await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )

        await db.refresh(existing)
        assert existing.phone_number == "+15555550100"

    async def test_unnormalized_phone_in_request_normalized_before_lookup(
        self, uc_client: tuple, db: AsyncSession
    ):
        """A caller that forgets to E.164-normalize still gets a match."""
        ac, _, token = uc_client
        inbox = await _make_inbox(
            db, carrier_id=7, email="inbox@test.com", phone_number="+15550000007"
        )
        existing = await _make_contact(
            db,
            carrier_id=7,
            email=None,
            phone_number="+15555550100",
            is_guest=False,
        )

        payload = {
            "inbox_id": inbox.id,
            "channel": "phone",
            "phone_number": "5555550100",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        assert response.json()["conversation"]["contact_id"] == existing.id

    async def test_other_carriers_contact_not_returned(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Same email under a different carrier creates a distinct contact —
        carriers don't share contact rows."""
        ac, _, token = uc_client
        other_inbox = await _make_inbox(db, carrier_id=8, email="inbox8@test.com")
        await _make_contact(db, carrier_id=9, email="alice@example.com", is_guest=False)

        payload = {
            "inbox_id": other_inbox.id,
            "channel": "email",
            "email": "alice@example.com",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        new_contact = response.json()["conversation"]["contact"]
        assert new_contact["carrier_id"] == 8


class TestStartConversationPhoneProvider:
    async def test_a_ringcentral_inbox_texts_through_ringcentral(
        self, uc_client: tuple, db: AsyncSession
    ):
        from unittest.mock import MagicMock

        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=7, phone_number="+15550000007")
        inbox.additional_attributes = {
            "channels": {"phone": {"provider": "ringcentral"}}
        }
        await inbox.save(db)
        rc = MagicMock()
        rc.from_number = "+15550000007"
        rc.send_sms = AsyncMock(return_value={"id": "rc-1"})
        twilio = MagicMock()

        with (
            patch(
                "src.services.unifiedchat_service.ringcentral_sms.send."
                "get_ringcentral_service_for_inbox",
                return_value=rc,
            ),
            patch(
                "src.services.unifiedchat_service.sms.send."
                "get_twilio_service_for_inbox",
                return_value=twilio,
            ),
        ):
            response = await ac.post(
                BASE + "/",
                json={
                    "inbox_id": inbox.id,
                    "channel": "phone",
                    "phone_number": "+15555550100",
                    "initial_message": "Hi",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 201
        assert rc.send_sms.await_args.kwargs["to_phone"] == "+15555550100"
        twilio.send_sms.assert_not_called()
        last = response.json()["conversation"]["last_message"]
        assert last["source_id"] == "rc-1"


class TestStartConversationRecipient:
    """The address entered for the channel is who the message goes to."""

    @staticmethod
    def _twilio():
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        service = MagicMock()
        service.send_sms = AsyncMock(return_value=SimpleNamespace(sid="SM1"))
        return service

    @staticmethod
    async def _driver(db: AsyncSession, first: str, phone: str):
        from fleetmule_core.models.driver import Driver

        driver = Driver(client_id=7, first_name=first, last_name="D", phone=phone)
        await driver.save(db)
        return driver

    async def _start(self, ac, token, twilio, **payload):
        with patch(
            "src.services.unifiedchat_service.sms.send.get_twilio_service_for_inbox",
            return_value=twilio,
        ):
            return await ac.post(
                BASE + "/",
                json={"channel": "phone", "initial_message": "Hi", **payload},
                headers={"Authorization": f"Bearer {token}"},
            )

    async def test_text_from_a_profile_goes_to_its_number_not_the_email_owner(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Driver B's email sits on driver A's contact: B's text goes to B."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=7, phone_number="+15550000007")
        driver_a = await self._driver(db, "A", "+15555550001")
        driver_b = await self._driver(db, "B", "+15555550002")
        a_contact = await _make_contact(
            db,
            carrier_id=7,
            email="shared@example.com",
            phone_number="+15555550001",
            is_guest=False,
        )
        a_contact.driver_id = driver_a.id
        await a_contact.save(db)
        twilio = self._twilio()

        response = await self._start(
            ac,
            token,
            twilio,
            inbox_id=inbox.id,
            phone_number="+15555550002",
            email="shared@example.com",
            driver_id=driver_b.id,
        )

        assert response.status_code == 201
        contact = response.json()["conversation"]["contact"]
        assert contact["id"] != a_contact.id
        assert contact["phone_number"] == "+15555550002"
        assert contact["driver_id"] == driver_b.id
        # The email stays with the contact that already answers to it.
        assert contact["email"] is None
        assert twilio.send_sms.await_args.kwargs["to_phone"] == "+15555550002"
        await db.refresh(a_contact)
        assert a_contact.phone_number == "+15555550001"

    async def test_email_match_holding_another_number_is_not_texted(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Unlinked contact found by email has a different phone: a new contact
        carries the typed number, and the old row keeps its own."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=7, phone_number="+15550000007")
        old = await _make_contact(
            db,
            carrier_id=7,
            email="pat@example.com",
            phone_number="+15555550001",
            is_guest=False,
        )
        twilio = self._twilio()

        response = await self._start(
            ac,
            token,
            twilio,
            inbox_id=inbox.id,
            phone_number="+15555550009",
            email="pat@example.com",
        )

        assert response.status_code == 201
        contact = response.json()["conversation"]["contact"]
        assert contact["id"] != old.id
        assert contact["phone_number"] == "+15555550009"
        assert twilio.send_sms.await_args.kwargs["to_phone"] == "+15555550009"

    async def test_number_on_another_drivers_contact_is_refused(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=7, phone_number="+15550000007")
        driver_a = await self._driver(db, "A", "+15555550001")
        driver_b = await self._driver(db, "B", "+15555550002")
        a_contact = await _make_contact(
            db,
            carrier_id=7,
            email=None,
            phone_number="+15555550001",
            is_guest=False,
        )
        a_contact.driver_id = driver_a.id
        await a_contact.save(db)
        twilio = self._twilio()

        response = await self._start(
            ac,
            token,
            twilio,
            inbox_id=inbox.id,
            phone_number="+15555550001",
            driver_id=driver_b.id,
        )

        assert response.status_code == 409
        assert "different driver" in response.json()["detail"]
        twilio.send_sms.assert_not_called()
        await db.refresh(a_contact)
        assert a_contact.driver_id == driver_a.id

    async def test_phone_match_is_texted_and_linked(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=7, phone_number="+15550000007")
        driver = await self._driver(db, "A", "+15555550001")
        existing = await _make_contact(
            db, carrier_id=7, email=None, phone_number="+15555550001", is_guest=True
        )
        twilio = self._twilio()

        response = await self._start(
            ac,
            token,
            twilio,
            inbox_id=inbox.id,
            phone_number="5555550001",
            email="a@example.com",
            driver_id=driver.id,
        )

        assert response.status_code == 201
        contact = response.json()["conversation"]["contact"]
        assert contact["id"] == existing.id
        assert contact["driver_id"] == driver.id
        assert contact["email"] == "a@example.com"
        assert twilio.send_sms.await_args.kwargs["to_phone"] == "+15555550001"

    async def test_email_held_by_another_contact_is_not_backfilled(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=7, phone_number="+15550000007")
        await _make_contact(
            db, carrier_id=7, email="taken@example.com", phone_number=None
        )
        by_phone = await _make_contact(
            db, carrier_id=7, email=None, phone_number="+15555550003"
        )

        response = await self._start(
            ac,
            token,
            self._twilio(),
            inbox_id=inbox.id,
            phone_number="+15555550003",
            email="taken@example.com",
        )

        assert response.status_code == 201
        assert response.json()["conversation"]["contact_id"] == by_phone.id
        await db.refresh(by_phone)
        assert by_phone.email is None


# ---------------------------------------------------------------------------
# TestUpdateConversation
# ---------------------------------------------------------------------------


class TestUpdateConversation:
    async def test_update_conversation_status(self, uc_client: tuple, db: AsyncSession):
        """PATCH /{id} changes the conversation status."""
        ac, mock_dispatcher, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, status="open")

        response = await ac.patch(
            BASE + f"/{conv.id}",
            json={"status": "resolved"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "resolved"
        mock_dispatcher.dispatch.assert_called()

    async def test_update_conversation_not_found(self, uc_client: tuple):
        """PATCH /{id} returns 404 for a nonexistent conversation."""
        ac, _, token = uc_client
        response = await ac.patch(
            BASE + "/99999",
            json={"status": "resolved"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_update_ai_task_creation_enabled_as_owner_admin(
        self, uc_client: tuple, db: AsyncSession
    ):
        """An owner/admin (holds inboxes.manage) can toggle AI task creation."""
        ac, _, token = uc_client  # fixture patches has_carrier_permission -> True
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        assert conv.ai_task_creation_enabled is True  # default

        response = await ac.patch(
            BASE + f"/{conv.id}",
            json={"ai_task_creation_enabled": False},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["ai_task_creation_enabled"] is False

        await db.refresh(conv)
        assert conv.ai_task_creation_enabled is False

    async def test_update_ai_task_creation_forbidden_for_non_owner(
        self, uc_client: tuple, db: AsyncSession
    ):
        """A user lacking inboxes.manage gets 403 when toggling AI task creation."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        # Override the fixture's permissive patch for this conversation endpoint.
        with patch(
            "src.api.v1.endpoints.uc_conversations.has_carrier_permission",
            new=AsyncMock(return_value=False),
        ):
            response = await ac.patch(
                BASE + f"/{conv.id}",
                json={"ai_task_creation_enabled": False},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 403
        await db.refresh(conv)
        assert conv.ai_task_creation_enabled is True  # unchanged

    async def test_non_owner_can_still_update_other_fields(
        self, uc_client: tuple, db: AsyncSession
    ):
        """The owner/admin guard is scoped to the toggle only — a non-owner can
        still change status etc. in the same endpoint."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, status="open")

        with patch(
            "src.api.v1.endpoints.uc_conversations.has_carrier_permission",
            new=AsyncMock(return_value=False),
        ):
            response = await ac.patch(
                BASE + f"/{conv.id}",
                json={"status": "resolved"},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 200
        assert response.json()["status"] == "resolved"

    async def test_update_assignee_to_carrier_member(
        self, uc_client: tuple, db: AsyncSession
    ):
        """PATCH /{id} assigns a user who holds a role on the conversation's carrier."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "assignee@test.com")

        response = await ac.patch(
            BASE + f"/{conv.id}",
            json={"assignee_id": member.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        await db.refresh(conv)
        assert conv.assignee_id == member.id

    @pytest.mark.parametrize(
        "outsider_carrier_id",
        [None, 999],
        ids=["no_carrier_role", "other_carrier_role"],
    )
    async def test_update_assignee_outside_carrier_rejected(
        self, uc_client: tuple, db: AsyncSession, outsider_carrier_id: int | None
    ):
        """An assignee with no role on the conversation's carrier — including one
        whose role is on a different carrier — is refused with 400, and nothing
        else in the request is applied."""
        ac, mock_dispatcher, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, status="open")
        outsider = await _make_user(
            db, "outsider@test.com", carrier_id=outsider_carrier_id
        )

        response = await ac.patch(
            BASE + f"/{conv.id}",
            json={"status": "resolved", "assignee_id": outsider.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 400
        assert response.json()["detail"] == "Assignee is not a member of this carrier"

        await db.refresh(conv)
        assert conv.assignee_id is None
        assert conv.status == "open"
        mock_dispatcher.dispatch.assert_not_called()

    async def test_update_assignee_null_unassigns_a_departed_assignee(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Clearing the assignee is never refused, even when the current one has
        since lost their role on the carrier."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        departed = await _make_user(db, "departed@test.com", carrier_id=None)
        conv.assignee_id = departed.id
        await conv.save(db)

        response = await ac.patch(
            BASE + f"/{conv.id}",
            json={"assignee_id": None},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        await db.refresh(conv)
        assert conv.assignee_id is None

    async def test_update_resending_unchanged_departed_assignee_still_saves(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Only a change of assignee is checked: echoing the current one back
        alongside another field still saves after that person left the carrier."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, status="open")
        departed = await _make_user(db, "departed@test.com", carrier_id=None)
        conv.assignee_id = departed.id
        await conv.save(db)

        response = await ac.patch(
            BASE + f"/{conv.id}",
            json={"status": "resolved", "assignee_id": departed.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        await db.refresh(conv)
        assert conv.status == "resolved"
        assert conv.assignee_id == departed.id

    async def test_update_assignee_platform_inbox_skips_membership_check(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Platform-inbox conversations (carrier_id IS NULL) have no carrier to
        check against, so any user can be assigned there — as for members."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=None)
        contact = await _make_contact(db, carrier_id=None)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier_id=None)
        assignee = await _make_user(db, "platform-assignee@test.com", carrier_id=None)

        response = await ac.patch(
            BASE + f"/{conv.id}",
            json={"assignee_id": assignee.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        await db.refresh(conv)
        assert conv.assignee_id == assignee.id

    @requires_agent_policy_core
    async def test_a_service_account_cannot_be_the_assignee(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Molly holds a carrier role, so the membership check alone would make her
        the assignee by id. A person on the same carrier is still assigned, or a
        guard refusing everyone would pass."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        molly = User(
            email="molly@agents.fleetmule.internal",
            first_name="Molly",
            is_active=True,
            is_service=True,
        )
        await molly.save(db)
        await _grant_membership(db, molly, role_name="viewer")
        person = await _make_user(db, "assignee-person@test.com")

        refused = await ac.patch(
            BASE + f"/{conv.id}",
            json={"assignee_id": molly.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert refused.status_code == 400
        assert refused.json()["detail"] == (
            "A service account cannot be a conversation assignee"
        )
        await db.refresh(conv)
        assert conv.assignee_id is None

        allowed = await ac.patch(
            BASE + f"/{conv.id}",
            json={"assignee_id": person.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert allowed.status_code == 200
        await db.refresh(conv)
        assert conv.assignee_id == person.id

    async def test_update_conversation_forbidden_cross_tenant(
        self, uc_client: tuple, db: AsyncSession
    ):
        """PATCH /{id} returns 403 when carrier_scope excludes the conversation's carrier."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier_id=42)

        async def override_carrier_scope():
            return UcScope(carrier_ids=[999], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope
        try:
            response = await ac.patch(
                BASE + f"/{conv.id}",
                json={"status": "resolved"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)


# ---------------------------------------------------------------------------
# TestMarkConversationRead
# ---------------------------------------------------------------------------


class TestMarkConversationRead:
    async def test_mark_conversation_read_creates_participant(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """POST /{id}/read returns 204 and creates a participant row."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        response = await ac.post(
            BASE + f"/{conv.id}/read",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 204

        result = await db.exec(
            select(UcConversationParticipant).where(
                UcConversationParticipant.user_id == admin_user.id,
                UcConversationParticipant.conversation_id == conv.id,
            )
        )
        participant = result.first()
        assert participant is not None
        assert participant.last_seen_at is not None

    async def test_mark_conversation_read_updates_existing_participant(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """POST /{id}/read updates last_seen_at when participant row already exists."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        # Store a naive UTC timestamp one hour in the past (SQLite has no tz support)
        old_time = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)
        existing = UcConversationParticipant(
            user_id=admin_user.id,
            conversation_id=conv.id,
            last_seen_at=old_time,
        )
        await existing.save(db)

        response = await ac.post(
            BASE + f"/{conv.id}/read",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 204

        result = await db.exec(
            select(UcConversationParticipant).where(
                UcConversationParticipant.user_id == admin_user.id,
                UcConversationParticipant.conversation_id == conv.id,
            )
        )
        updated = result.first()
        assert updated is not None
        # SQLite returns timezone-naive datetimes; strip tz from the reference time
        # for comparison.  The important assertion is that the timestamp advanced.
        updated_naive = (
            updated.last_seen_at.replace(tzinfo=None)
            if updated.last_seen_at.tzinfo
            else updated.last_seen_at
        )
        assert updated_naive > old_time


# ---------------------------------------------------------------------------
# TestRestoreConversation
# ---------------------------------------------------------------------------


class TestRestoreConversation:
    async def test_restore_archived_conversation(
        self, uc_client: tuple, db: AsyncSession
    ):
        """POST /{id}/restore changes status from archived to open."""
        ac, mock_dispatcher, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, status="archived")

        response = await ac.post(
            BASE + f"/{conv.id}/restore",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "open"
        mock_dispatcher.dispatch.assert_called()

    async def test_restore_non_archived_returns_400(
        self, uc_client: tuple, db: AsyncSession
    ):
        """POST /{id}/restore returns 400 when conversation is not archived."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, status="open")

        response = await ac.post(
            BASE + f"/{conv.id}/restore",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 400

    async def test_restore_conversation_not_found(self, uc_client: tuple):
        """POST /{id}/restore returns 404 for a nonexistent conversation."""
        ac, _, token = uc_client
        response = await ac.post(
            BASE + "/99999/restore",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestDeleteConversation
# ---------------------------------------------------------------------------


class TestDeleteConversation:
    async def test_delete_conversation_success(
        self, uc_client: tuple, db: AsyncSession
    ):
        """DELETE /{id} returns 204 and removes the conversation."""
        ac, mock_dispatcher, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        conv_id = conv.id

        response = await ac.delete(
            BASE + f"/{conv_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 204

        gone = await UcConversation.find(db, conv_id)
        assert gone is None
        mock_dispatcher.dispatch.assert_called()

    async def test_delete_conversation_not_found(self, uc_client: tuple):
        """DELETE /{id} returns 404 for a nonexistent conversation."""
        ac, _, token = uc_client
        response = await ac.delete(
            BASE + "/99999",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_delete_conversation_forbidden_cross_tenant(
        self, uc_client: tuple, db: AsyncSession
    ):
        """DELETE /{id} returns 403 when carrier_scope excludes the conversation's carrier."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier_id=42)

        async def override_carrier_scope():
            return UcScope(carrier_ids=[999], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope
        try:
            response = await ac.delete(
                BASE + f"/{conv.id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)


# ---------------------------------------------------------------------------
# TestListConversationTasks
# ---------------------------------------------------------------------------


class TestListConversationTasks:
    """GET /{id}/tasks — tasks back-linked to a conversation (header history)."""

    async def test_returns_tasks_for_conversation_with_subtask_counts(
        self, uc_client: tuple, db: AsyncSession
    ):
        from fleetmule_core.models.subtask import Subtask
        from fleetmule_core.models.task import Task, TaskCreatedSource

        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        task = Task(
            client_id=_DEFAULT_CARRIER_ID,
            title="Upload CDL",
            created_source=TaskCreatedSource.ai_agent,
            source_conversation_id=conv.id,
            ai_dedup_key="upload-cdl",
        )
        await task.save(db)
        await Subtask(
            task_id=task.id, client_id=_DEFAULT_CARRIER_ID, title="front", sort_order=0
        ).save(db)
        await Subtask(
            task_id=task.id,
            client_id=_DEFAULT_CARRIER_ID,
            title="back",
            sort_order=1,
            is_completed=True,
        ).save(db)

        # A task linked to a *different* conversation must not appear.
        other = await _make_conversation(db, inbox.id, contact.id)
        await Task(
            client_id=_DEFAULT_CARRIER_ID,
            title="Other",
            source_conversation_id=other.id,
        ).save(db)

        response = await ac.get(
            BASE + f"/{conv.id}/tasks",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        items = body["items"]
        assert len(items) == 1
        assert items[0]["title"] == "Upload CDL"
        assert items[0]["created_source"] == "ai_agent"
        assert items[0]["source_conversation_id"] == conv.id
        assert items[0]["subtask_count"] == 2
        assert items[0]["subtask_completed_count"] == 1

    async def test_empty_when_no_tasks(self, uc_client: tuple, db: AsyncSession):
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        response = await ac.get(
            BASE + f"/{conv.id}/tasks",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["items"] == []
        assert body["total"] == 0

    async def test_status_filter_narrows_to_single_status(
        self, uc_client: tuple, db: AsyncSession
    ):
        from fleetmule_core.models.task import Task, TaskStatus

        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        await Task(
            client_id=_DEFAULT_CARRIER_ID,
            title="Open task",
            source_conversation_id=conv.id,
            status=TaskStatus.todo,
        ).save(db)
        await Task(
            client_id=_DEFAULT_CARRIER_ID,
            title="Finished task",
            source_conversation_id=conv.id,
            status=TaskStatus.done,
        ).save(db)

        response = await ac.get(
            BASE + f"/{conv.id}/tasks",
            params={"status_filter": "done"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        assert [t["title"] for t in body["items"]] == ["Finished task"]

    async def test_pagination_caps_page_size(self, uc_client: tuple, db: AsyncSession):
        from fleetmule_core.models.task import Task

        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        for i in range(3):
            await Task(
                client_id=_DEFAULT_CARRIER_ID,
                title=f"Task {i}",
                source_conversation_id=conv.id,
            ).save(db)

        response = await ac.get(
            BASE + f"/{conv.id}/tasks",
            params={"size": 2, "page": 1},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 3
        assert body["pages"] == 2
        assert len(body["items"]) == 2

    async def test_404_for_missing_conversation(self, uc_client: tuple):
        ac, _, token = uc_client
        response = await ac.get(
            BASE + "/999999/tasks",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_403_when_carrier_out_of_scope(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier_id=42)

        async def override_carrier_scope():
            return UcScope(carrier_ids=[999], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope
        try:
            response = await ac.get(
                BASE + f"/{conv.id}/tasks",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)


# ---------------------------------------------------------------------------
# TestConversationMembers
# ---------------------------------------------------------------------------


async def _grant_membership(
    db: AsyncSession,
    user: User,
    carrier_id: int = _DEFAULT_CARRIER_ID,
    role_name: str = "recruiter",
) -> None:
    """Give *user* an explicit ``user_carrier_roles`` row for *carrier_id*.

    ``add_conversation_member`` rejects a target user who isn't a member of the
    conversation's carrier, so members assigned in these tests must hold a real
    role row (the seeded built-in roles come from ``seed_rbac_v2`` in conftest).
    """
    result = await db.exec(select(CarrierRole).where(CarrierRole.name == role_name))
    role = result.first()
    await UserCarrierRole(
        user_id=user.id,
        carrier_id=carrier_id,
        carrier_role_id=role.id,
    ).save(db)


async def _make_user(
    db: AsyncSession,
    email: str,
    first_name: str = "Mem",
    last_name: str | None = "Ber",
    carrier_id: int | None = _DEFAULT_CARRIER_ID,
) -> User:
    user = User(
        email=email,
        first_name=first_name,
        last_name=last_name,
        is_active=True,
    )
    await user.save(db)
    # Default to granting carrier membership so the user can be assigned as a
    # conversation member; pass ``carrier_id=None`` to exercise the rejection.
    if carrier_id is not None:
        await _grant_membership(db, user, carrier_id)
    return user


class TestConversationMembers:
    async def test_add_and_list_members(self, uc_client: tuple, db: AsyncSession):
        """POST adds a member; GET lists it with display info."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "m1@test.com", "Alice", "Smith")

        resp = await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": member.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert [m["user_id"] for m in body] == [member.id]
        assert body[0]["first_name"] == "Alice"
        assert body[0]["email"] == "m1@test.com"

        listed = await ac.get(
            BASE + f"/{conv.id}/members",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert listed.status_code == 200
        assert [m["user_id"] for m in listed.json()] == [member.id]

    @requires_agent_policy_core
    async def test_a_service_account_cannot_be_added_as_a_member(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Molly holds a carrier role, so the membership check alone admits her
        by id although no picker offers her. Members are staff; a person on the
        same carrier still gets in, or a guard refusing everyone would pass."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        molly = User(
            email="molly@agents.fleetmule.internal",
            first_name="Molly",
            is_active=True,
            is_service=True,
        )
        await molly.save(db)
        await _grant_membership(db, molly, role_name="viewer")
        person = await _make_user(db, "staff@test.com")

        refused = await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": molly.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        allowed = await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": person.id},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert refused.status_code == 400
        assert allowed.status_code == 201
        assert [m["user_id"] for m in allowed.json()] == [person.id]

    async def test_add_member_is_idempotent(self, uc_client: tuple, db: AsyncSession):
        """Adding the same member twice never produces a duplicate."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "dup@test.com")

        for _ in range(2):
            resp = await ac.post(
                BASE + f"/{conv.id}/members",
                json={"user_id": member.id},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 201
        assert [m["user_id"] for m in resp.json()] == [member.id]

    async def test_remove_member(self, uc_client: tuple, db: AsyncSession):
        """DELETE removes a member and returns the updated list."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "rm@test.com")

        await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": member.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        resp = await ac.delete(
            BASE + f"/{conv.id}/members/{member.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_conversation_detail_embeds_members(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /{id} embeds the member avatar stack."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "embed@test.com")
        await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": member.id},
            headers={"Authorization": f"Bearer {token}"},
        )

        resp = await ac.get(
            BASE + f"/{conv.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert [m["user_id"] for m in resp.json()["members"]] == [member.id]

    async def test_mine_filter_returns_only_member_conversations(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """member_user_id narrows the list to the user's conversations."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        mine = await _make_conversation(db, inbox.id, contact.id)
        await _make_conversation(db, inbox.id, contact.id)  # not mine

        await ac.post(
            BASE + f"/{mine.id}/members",
            json={"user_id": admin_user.id},
            headers={"Authorization": f"Bearer {token}"},
        )

        resp = await ac.get(
            BASE + f"/?member_user_id={admin_user.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert [c["id"] for c in resp.json()] == [mine.id]

    async def test_unassigned_filter_returns_only_memberless(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """unassigned=true returns only conversations with no members."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        assigned = await _make_conversation(db, inbox.id, contact.id)
        unassigned = await _make_conversation(db, inbox.id, contact.id)

        await ac.post(
            BASE + f"/{assigned.id}/members",
            json={"user_id": admin_user.id},
            headers={"Authorization": f"Bearer {token}"},
        )

        resp = await ac.get(
            BASE + "/?unassigned=true",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        ids = [c["id"] for c in resp.json()]
        assert unassigned.id in ids
        assert assigned.id not in ids

    async def test_add_member_forbidden_for_non_owner(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Non owner/admin (no inboxes.manage) cannot add members → 403."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "forbidden@test.com")

        # Override the fixture's permissive manage-permission patch for this
        # carrier-scoped conversation so the gate actually denies.
        with patch(
            "src.api.v1.endpoints.uc_conversations.has_carrier_permission",
            new=AsyncMock(return_value=False),
        ):
            resp = await ac.post(
                BASE + f"/{conv.id}/members",
                json={"user_id": member.id},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert resp.status_code == 403

    async def test_remove_member_forbidden_for_non_owner(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Non owner/admin cannot remove members → 403."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "rmforbidden@test.com")
        await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": member.id},
            headers={"Authorization": f"Bearer {token}"},
        )

        with patch(
            "src.api.v1.endpoints.uc_conversations.has_carrier_permission",
            new=AsyncMock(return_value=False),
        ):
            resp = await ac.delete(
                BASE + f"/{conv.id}/members/{member.id}",
                headers={"Authorization": f"Bearer {token}"},
            )
        assert resp.status_code == 403

    async def test_list_members_allowed_for_non_owner(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Any user in scope can view members, even without manage rights."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "viewer-target@test.com")
        await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": member.id},
            headers={"Authorization": f"Bearer {token}"},
        )

        with patch(
            "src.api.v1.endpoints.uc_conversations.has_carrier_permission",
            new=AsyncMock(return_value=False),
        ):
            resp = await ac.get(
                BASE + f"/{conv.id}/members",
                headers={"Authorization": f"Bearer {token}"},
            )
        assert resp.status_code == 200
        assert [m["user_id"] for m in resp.json()] == [member.id]

    async def test_counts_reflect_membership_buckets(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """/counts returns per-tab counts: mine, unassigned, all."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        mine = await _make_conversation(db, inbox.id, contact.id)
        others = await _make_conversation(db, inbox.id, contact.id)
        await _make_conversation(db, inbox.id, contact.id)  # unassigned
        other_user = await _make_user(db, "countother@test.com")

        await ac.post(
            BASE + f"/{mine.id}/members",
            json={"user_id": admin_user.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        await ac.post(
            BASE + f"/{others.id}/members",
            json={"user_id": other_user.id},
            headers={"Authorization": f"Bearer {token}"},
        )

        resp = await ac.get(
            BASE + "/counts", headers={"Authorization": f"Bearer {token}"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["all"] == 3
        assert data["mine"] == 1
        assert data["unassigned"] == 1

    async def test_no_duplicate_member_row_at_db_level(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Repeated adds leave exactly one membership row (unique constraint)."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        member = await _make_user(db, "once@test.com")

        for _ in range(3):
            await ac.post(
                BASE + f"/{conv.id}/members",
                json={"user_id": member.id},
                headers={"Authorization": f"Bearer {token}"},
            )

        result = await db.exec(
            select(UcConversationMember).where(
                UcConversationMember.conversation_id == conv.id,
                UcConversationMember.user_id == member.id,
            )
        )
        assert len(result.all()) == 1

    async def test_add_member_not_in_carrier_rejected(
        self, uc_client: tuple, db: AsyncSession
    ):
        """A user with no role in the conversation's carrier can't be assigned —
        400, and no membership row is created."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        # Outsider: exists, but holds no user_carrier_roles row for the carrier.
        outsider = await _make_user(db, "outsider@test.com", carrier_id=None)

        resp = await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": outsider.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 400
        assert "not a member" in resp.json()["detail"].lower()

        result = await db.exec(
            select(UcConversationMember).where(
                UcConversationMember.conversation_id == conv.id,
                UcConversationMember.user_id == outsider.id,
            )
        )
        assert result.first() is None

    async def test_add_member_other_carrier_membership_rejected(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Holding a role in a *different* carrier doesn't grant access — the
        membership must be for the conversation's own carrier."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)
        # Member of carrier 999, not the conversation's carrier (_DEFAULT_CARRIER_ID).
        wrong = await _make_user(db, "wrongcarrier@test.com", carrier_id=999)

        resp = await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": wrong.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 400
        assert "not a member" in resp.json()["detail"].lower()

    async def test_add_member_unknown_user_returns_404(
        self, uc_client: tuple, db: AsyncSession
    ):
        """A nonexistent target user is a 404 (checked before the carrier
        membership gate)."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db)
        contact = await _make_contact(db)
        conv = await _make_conversation(db, inbox.id, contact.id)

        resp = await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": 999999},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 404

    async def test_add_member_platform_inbox_skips_membership_check(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Platform-inbox conversations (carrier_id IS NULL) are system-admin
        only and have no carrier to check against — a user with no carrier role
        can still be assigned there."""
        ac, _, token = uc_client
        inbox = await _make_inbox(db, carrier_id=None)
        contact = await _make_contact(db, carrier_id=None)
        conv = await _make_conversation(db, inbox.id, contact.id, carrier_id=None)
        # No carrier membership granted — would be rejected on a carrier-scoped
        # conversation, but the platform inbox skips the check.
        member = await _make_user(db, "platform-member@test.com", carrier_id=None)

        resp = await ac.post(
            BASE + f"/{conv.id}/members",
            json={"user_id": member.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 201
        assert [m["user_id"] for m in resp.json()] == [member.id]
