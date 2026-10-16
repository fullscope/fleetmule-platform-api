"""``POST /unifiedchat/contacts/{id}/merge`` on a database that enforces its
foreign keys and commits for real.

The shared ``db`` fixture runs SQLite without ``PRAGMA foreign_keys``, inside
one transaction that a rollback unwinds whole, so neither what deleting a
conversation cascades or nulls nor a merge failing half-way is observable
there. Each test here gets its own in-memory database with both.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
import sqlalchemy as sa
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.task import Task
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_conversation_member import UcConversationMember
from fleetmule_core.models.uc_conversation_participant import UcConversationParticipant
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageType,
    UcMessage,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import ASGITransport, AsyncClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import UcScope, get_uc_carrier_scope, get_uc_db, get_uc_dispatcher
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.main import app
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.contact_merge import (
    CONVERSATION_REFERENCES,
    merge_contact_into,
)
from src.services.unifiedchat_service.contact_resolver import reply_phone_for_contact

URL = "/api/v1/unifiedchat/contacts/{target}/merge"
P1 = "+15555550001"
P2 = "+15555550002"
_SEEN = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


@pytest_asyncio.fixture
async def db():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @sa.event.listens_for(engine.sync_engine, "connect")
    def _enforce_foreign_keys(dbapi_connection, _record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session
    await engine.dispose()


@pytest_asyncio.fixture
async def client(db: AsyncSession):
    actor = User(
        email="merge-admin@example.com",
        first_name="Merge",
        last_name="Admin",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.admin,
        is_active=True,
    )
    await actor.save(db)
    token = create_access_token(subject=actor.id, expires_delta=timedelta(hours=1))

    async def _db():
        yield db

    async def _scope():
        ids = (await db.exec(select(Carrier.id))).all()
        return UcScope(carrier_ids=list(ids), include_null=True)

    async def _dispatcher():
        return AsyncMock()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_uc_db] = _db
    app.dependency_overrides[get_uc_dispatcher] = _dispatcher
    app.dependency_overrides[get_uc_carrier_scope] = _scope
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    # Who may merge (``contacts.delete``, one carrier) is pinned in
    # test_uc_inbox_permissions.py; these tests are about what a merge moves.
    with patch(
        "src.api.v1.endpoints.uc_contacts._can_delete_contact",
        AsyncMock(return_value=True),
    ):
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            ac.headers["Authorization"] = f"Bearer {token}"
            yield ac
    app.dependency_overrides.clear()


async def _user(db, email: str) -> User:
    user = User(email=email, first_name="U", last_name="U", is_active=True)
    await user.save(db)
    return user


async def _world(db):
    """Two contacts of one carrier, each with a thread in one inbox."""
    carrier = Carrier(name="Merge Co", usdot_number="7770001")
    await carrier.save(db)
    inbox = UcInbox(carrier_id=carrier.id, name="Ops", phone_number="+15550000000")
    await inbox.save(db)
    driver = Driver(client_id=carrier.id, first_name="Dee", last_name="R", phone=P2)
    await driver.save(db)
    member, assignee = await _user(db, "m@x.com"), await _user(db, "a@x.com")

    target = UcContact(carrier_id=carrier.id, phone_number=P1, name="Target")
    source = UcContact(carrier_id=carrier.id, phone_number=P2, driver_id=driver.id)
    for contact in (target, source):
        await contact.save(db)
    await UcContactInbox(contact_id=target.id, inbox_id=inbox.id, source_id=P1).save(db)
    await UcContactInbox(contact_id=source.id, inbox_id=inbox.id, source_id=P2).save(db)

    t_conv = UcConversation(
        carrier_id=carrier.id, inbox_id=inbox.id, contact_id=target.id, display_id=1
    )
    s_conv = UcConversation(
        carrier_id=carrier.id,
        inbox_id=inbox.id,
        contact_id=source.id,
        display_id=2,
        assignee_id=assignee.id,
    )
    for conv in (t_conv, s_conv):
        await conv.save(db)
    await UcConversationMember(conversation_id=t_conv.id, user_id=member.id).save(db)
    for user in (member, assignee):
        await UcConversationMember(conversation_id=s_conv.id, user_id=user.id).save(db)
    # Read state: the member read both threads, the source one last.
    for conv, minutes in ((t_conv, 0), (s_conv, 5)):
        await UcConversationParticipant(
            conversation_id=conv.id,
            user_id=member.id,
            last_seen_at=_SEEN + timedelta(minutes=minutes),
        ).save(db)
    await UcConversationParticipant(
        conversation_id=s_conv.id, user_id=assignee.id, last_seen_at=_SEEN
    ).save(db)

    incoming = UcMessage(
        carrier_id=carrier.id,
        conversation_id=s_conv.id,
        inbox_id=inbox.id,
        contact_id=source.id,
        content="from the second number",
    )
    outgoing = UcMessage(
        carrier_id=carrier.id,
        conversation_id=s_conv.id,
        inbox_id=inbox.id,
        message_type=MessageType.outgoing,
        content="reply",
    )
    for msg in (incoming, outgoing):
        await msg.save(db)
    task = Task(
        client_id=carrier.id, title="Call back", source_conversation_id=s_conv.id
    )
    await task.save(db)
    return {
        "carrier": carrier.id,
        "inbox": inbox.id,
        "driver": driver.id,
        "member": member.id,
        "assignee": assignee.id,
        "target": target.id,
        "source": source.id,
        "t_conv": t_conv.id,
        "s_conv": s_conv.id,
        "incoming": incoming.id,
        "outgoing": outgoing.id,
        "task": task.id,
    }


async def _merge(client, ids):
    return await client.post(
        URL.format(target=ids["target"]), json={"source_contact_id": ids["source"]}
    )


async def _row(db, model, row_id):
    return (await db.exec(select(model).where(model.id == row_id))).first()


class TestMergeKeepsWhatHangsOffTheSource:
    async def test_second_number_stays_reachable_on_the_target(self, db, client):
        ids = await _world(db)

        response = await _merge(client, ids)

        assert response.status_code == 200
        links = (
            await db.exec(
                select(UcContactInbox.source_id).where(
                    UcContactInbox.contact_id == ids["target"]
                )
            )
        ).all()
        assert sorted(links) == [P1, P2]
        contact, _ = await ContactInboxBuilder(
            db=db, inbox_id=ids["inbox"], source_id=P2, carrier_id=ids["carrier"]
        ).find_or_create(phone_number=P2)
        assert contact.id == ids["target"]

    async def test_tasks_members_assignee_and_driver_survive(self, db, client):
        ids = await _world(db)

        response = await _merge(client, ids)

        assert response.status_code == 200
        assert response.json()["target_conversation_id"] == ids["t_conv"]
        db.expire_all()
        assert await _row(db, UcConversation, ids["s_conv"]) is None
        task = await _row(db, Task, ids["task"])
        assert task.source_conversation_id == ids["t_conv"]
        members = (
            await db.exec(
                select(UcConversationMember.user_id).where(
                    UcConversationMember.conversation_id == ids["t_conv"]
                )
            )
        ).all()
        assert sorted(members) == sorted([ids["member"], ids["assignee"]])
        seen = (
            await db.exec(
                select(
                    UcConversationParticipant.user_id,
                    UcConversationParticipant.last_seen_at,
                ).where(UcConversationParticipant.conversation_id == ids["t_conv"])
            )
        ).all()
        assert sorted(user for user, _ in seen) == sorted(
            [ids["member"], ids["assignee"]]
        )
        member_seen = next(at for user, at in seen if user == ids["member"])
        assert member_seen.replace(tzinfo=UTC) == _SEEN + timedelta(minutes=5)
        t_conv = await _row(db, UcConversation, ids["t_conv"])
        assert t_conv.assignee_id == ids["assignee"]
        target = await _row(db, UcContact, ids["target"])
        assert target.driver_id == ids["driver"]
        assert target.is_guest is False
        incoming = await _row(db, UcMessage, ids["incoming"])
        outgoing = await _row(db, UcMessage, ids["outgoing"])
        assert incoming.conversation_id == outgoing.conversation_id == ids["t_conv"]
        assert incoming.contact_id == ids["target"]
        # An outgoing message names no contact, merged or not.
        assert outgoing.contact_id is None

    async def test_target_keeps_its_own_assignee(self, db, client):
        ids = await _world(db)
        own_id = (await _user(db, "own@x.com")).id
        t_conv = await _row(db, UcConversation, ids["t_conv"])
        t_conv.assignee_id = own_id
        await t_conv.save(db)

        assert (await _merge(client, ids)).status_code == 200

        db.expire_all()
        assert (await _row(db, UcConversation, ids["t_conv"])).assignee_id == own_id


class TestMergeKeepsTheReplyNumber:
    async def test_the_targets_recent_number_stays_the_reply_number(self, db, client):
        # The target texts from P1 now; the guest folded into it texted once,
        # from P2, long ago. Moving P2's link is not P2 being used.
        carrier = Carrier(name="Reply Co", usdot_number="7770003")
        await carrier.save(db)
        inbox = UcInbox(carrier_id=carrier.id, name="Ops", phone_number="+15550000002")
        await inbox.save(db)
        target = UcContact(carrier_id=carrier.id, phone_number=P1, name="Target")
        guest = UcContact(carrier_id=None, phone_number=P2, is_guest=True)
        for contact in (target, guest):
            await contact.save(db)
        await UcContactInbox(
            contact_id=target.id,
            inbox_id=inbox.id,
            source_id=P1,
            created_at=datetime.now(UTC) - timedelta(minutes=1),
        ).save(db)
        await UcContactInbox(
            contact_id=guest.id, inbox_id=inbox.id, source_id=P2, created_at=_SEEN
        ).save(db)
        target_id, guest_id, inbox_id = target.id, guest.id, inbox.id

        response = await client.post(
            URL.format(target=target_id), json={"source_contact_id": guest_id}
        )

        assert response.status_code == 200
        db.expire_all()
        target = await _row(db, UcContact, target_id)
        assert await reply_phone_for_contact(db, target, [inbox_id]) == P1


class TestMovedMessagesKeepTheirInbox:
    async def test_a_call_folded_into_another_inboxs_thread_keeps_its_inbox(
        self, db, client
    ):
        # The call's inbox holds the provider credentials its recording is
        # fetched with, and keys its redelivery check.
        ids = await _world(db)
        voice = UcInbox(
            carrier_id=ids["carrier"], name="Voice", phone_number="+15550000003"
        )
        await voice.save(db)
        voice_id = voice.id
        s_conv = await _row(db, UcConversation, ids["s_conv"])
        s_conv.inbox_id = voice_id
        await s_conv.save(db)
        call = UcMessage(
            carrier_id=ids["carrier"],
            conversation_id=ids["s_conv"],
            inbox_id=voice_id,
            contact_id=ids["source"],
            content_type=ContentType.voice_call,
            channel_type=ChannelType.phone_call,
            source_id="CA123",
        )
        await call.save(db)
        call_id = call.id

        assert (await _merge(client, ids)).status_code == 200

        db.expire_all()
        moved = await _row(db, UcMessage, call_id)
        assert moved.conversation_id == ids["t_conv"]
        assert moved.inbox_id == voice_id


class TestMergeLocksBeforeItMoves:
    async def test_contacts_and_conversations_are_locked_before_any_write(self, db):
        ids = await _world(db)
        statements: list = []

        @sa.event.listens_for(db.sync_session, "do_orm_execute")
        def _record(state):
            statements.append(state.statement)

        target = await _row(db, UcContact, ids["target"])
        source = await _row(db, UcContact, ids["source"])
        statements.clear()
        await merge_contact_into(db, target=target, source=source)
        sa.event.remove(db.sync_session, "do_orm_execute", _record)

        def locked_table(stmt):
            if isinstance(stmt, sa.Select) and stmt._for_update_arg is not None:
                compiled = str(stmt.compile(dialect=postgresql.dialect()))
                assert compiled.rstrip().endswith("FOR UPDATE")
                return stmt.get_final_froms()[0].name
            return None

        first_write = next(
            i
            for i, stmt in enumerate(statements)
            if isinstance(stmt, sa.Update | sa.Delete)
        )
        locked = [locked_table(stmt) for stmt in statements[:first_write]]
        # An inbound message locks its conversation, then its contact; the
        # merge takes them in the same order or the two deadlock.
        assert [t for t in locked if t] == ["uc_conversations", "uc_contacts"]
        # Ordered by id, so two merges over the same rows queue rather than
        # deadlock.
        for stmt in statements[:2]:
            assert "ORDER BY" in str(stmt.compile(dialect=postgresql.dialect()))

    @pytest.mark.parametrize("status_change", [True, False])
    async def test_a_message_insert_locks_its_conversation_first(
        self, db, status_change
    ):
        # The insert's foreign key checks share-lock the contact before the
        # conversation (fm-core's migration creates the contact key first), so
        # without this lock an insert takes them in the merge's reverse order.
        ids = await _world(db)
        conversation = await _row(db, UcConversation, ids["s_conv"])
        conversation.status = "open" if status_change else "pending"
        await conversation.save(db)
        events: list = []

        @sa.event.listens_for(db.sync_session, "do_orm_execute")
        def _record(state):
            events.append(state.statement)

        @sa.event.listens_for(db.sync_session, "before_flush")
        def _flush(session, _context, _instances):
            if any(isinstance(obj, UcMessage) for obj in session.new):
                events.append("insert")

        await MessageBuilder(
            db=db,
            conversation_id=ids["s_conv"],
            inbox_id=ids["inbox"],
            carrier_id=ids["carrier"],
        ).create(content="hi", contact_id=ids["source"])
        sa.event.remove(db.sync_session, "do_orm_execute", _record)
        sa.event.remove(db.sync_session, "before_flush", _flush)

        before_insert = events[: events.index("insert")]
        [lock] = [
            stmt
            for stmt in before_insert
            if isinstance(stmt, sa.Select) and stmt._for_update_arg is not None
        ]
        assert lock.get_final_froms()[0].name == "uc_conversations"
        compiled = str(lock.compile(dialect=postgresql.dialect()))
        # NO KEY: other messages' inserts into the thread are not held up.
        assert compiled.rstrip().endswith("FOR NO KEY UPDATE")


class TestMergeRefusals:
    async def test_contacts_of_two_drivers_are_not_merged(self, db, client):
        ids = await _world(db)
        other = Driver(client_id=ids["carrier"], first_name="O", last_name="R")
        await other.save(db)
        other_id = other.id
        target = await _row(db, UcContact, ids["target"])
        target.driver_id = other_id
        await target.save(db)

        response = await _merge(client, ids)

        assert response.status_code == 400
        assert "different drivers" in response.json()["detail"]
        db.expire_all()
        assert await _row(db, UcContact, ids["source"]) is not None
        assert await _row(db, UcConversation, ids["s_conv"]) is not None
        target = await _row(db, UcContact, ids["target"])
        assert target.driver_id == other_id
        assert target.name == "Target"


class TestMergeIsOneTransaction:
    async def test_a_failure_at_the_last_write_leaves_both_contacts_whole(
        self, db, client
    ):
        ids = await _world(db)
        # Deleting the source contact is the merge's last write.
        await db.exec(
            sa.text(
                "CREATE TRIGGER fail_merge BEFORE DELETE ON uc_contacts "
                f"WHEN OLD.id = {ids['source']} "
                "BEGIN SELECT RAISE(ABORT, 'injected'); END"
            )
        )
        await db.commit()

        response = await _merge(client, ids)

        assert response.status_code == 500
        # What the next request reads: whatever the merge committed, and no more.
        await db.rollback()
        source = await _row(db, UcContact, ids["source"])
        assert source is not None
        assert (await _row(db, UcContact, ids["target"])).driver_id is None
        assert await _row(db, UcConversation, ids["s_conv"]) is not None
        for message_id in (ids["incoming"], ids["outgoing"]):
            message = await _row(db, UcMessage, message_id)
            assert message.conversation_id == ids["s_conv"]
        assert (await _row(db, Task, ids["task"])).source_conversation_id == ids[
            "s_conv"
        ]
        links = (
            await db.exec(
                select(UcContactInbox.source_id).where(
                    UcContactInbox.contact_id == ids["source"]
                )
            )
        ).all()
        assert links == [P2]


class TestReassignedConversationKeepsItsMessages:
    async def test_guest_thread_moved_to_a_carrier_takes_its_messages(self, db, client):
        carrier = Carrier(name="Claim Co", usdot_number="7770002")
        await carrier.save(db)
        primary = UcInbox(carrier_id=None, name="Primary", phone_number="+15550000001")
        await primary.save(db)
        target = UcContact(carrier_id=carrier.id, name="Known")
        guest = UcContact(carrier_id=None, phone_number=P2, is_guest=True)
        for contact in (target, guest):
            await contact.save(db)
        conv = UcConversation(
            carrier_id=None, inbox_id=primary.id, contact_id=guest.id, display_id=1
        )
        await conv.save(db)
        message = UcMessage(
            carrier_id=None,
            conversation_id=conv.id,
            inbox_id=primary.id,
            contact_id=guest.id,
            content="hi",
            created_at=datetime.now(UTC),
        )
        await message.save(db)
        conv_id, message_id = conv.id, message.id
        carrier_id, primary_id = carrier.id, primary.id

        response = await client.post(
            URL.format(target=target.id), json={"source_contact_id": guest.id}
        )

        assert response.status_code == 200
        assert response.json()["target_conversation_id"] == conv_id
        db.expire_all()
        moved = await _row(db, UcConversation, conv_id)
        kept = await _row(db, UcMessage, message_id)
        assert moved.carrier_id == kept.carrier_id == carrier_id
        assert kept.inbox_id == moved.inbox_id == primary_id


def _references(target: str) -> set[str]:
    return {
        f"{table.name}.{fk.parent.name}"
        for table in SQLModel.metadata.sorted_tables
        for fk in table.foreign_keys
        if fk.target_fullname == target
    }


class TestMergeCoversEveryReference:
    """A table pointing at a conversation or a contact must move in a merge,
    or deleting the source cascades it away or nulls it."""

    def test_every_reference_to_a_conversation_is_moved(self):
        moved = {
            f"{column.class_.__tablename__}.{column.key}"
            for column in CONVERSATION_REFERENCES
        } | {
            "uc_messages.conversation_id",
            "uc_conversation_members.conversation_id",
            "uc_conversation_participants.conversation_id",
            "claim_thread_links.conversation_id",
        }
        assert _references("uc_conversations.id") == moved

    def test_every_reference_to_a_contact_is_moved(self):
        assert _references("uc_contacts.id") == {
            "uc_contact_inboxes.contact_id",
            "uc_conversations.contact_id",
            "uc_messages.contact_id",
        }
