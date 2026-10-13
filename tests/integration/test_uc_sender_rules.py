"""
Integration tests for a carrier's inbox sender rules (ENG-945).

Endpoints tested:
  GET    /api/v1/carriers/{id}/unifiedchat/sender-rules/
  POST   /api/v1/carriers/{id}/unifiedchat/sender-rules/
  DELETE /api/v1/carriers/{id}/unifiedchat/sender-rules/{rule_id}

And the ingestion path that applies them: ``IncomingEmailService.process``.
"""

from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_inbox_sender_rule import (
    SenderRuleAction,
    UcInboxSenderRule,
)
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import ASGITransport, AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.main import app
from src.services.unifiedchat_service.email.incoming import IncomingEmailService


def _base(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/unifiedchat/sender-rules"


async def _carrier(db: AsyncSession, usdot: str) -> Carrier:
    carrier = Carrier(
        name=f"Carrier {usdot}", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _user_with_role(
    db: AsyncSession, email: str, carrier: Carrier, role_name: str
) -> tuple[User, dict]:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    role = (
        await db.exec(select(CarrierRole).where(CarrierRole.name == role_name))
    ).one()
    db.add(
        UserCarrierRole(user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id)
    )
    await db.commit()
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return user, {"Authorization": f"Bearer {token}"}


@pytest_asyncio.fixture
async def http(db: AsyncSession):
    async def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac
    app.dependency_overrides.clear()


class TestSenderRuleEndpoints:
    async def test_owner_adds_a_pasted_list_and_reads_it_back(
        self, db: AsyncSession, http: AsyncClient
    ):
        carrier = await _carrier(db, "9450001")
        _, headers = await _user_with_role(db, "o@x.com", carrier, "carrier_owner")

        response = await http.post(
            _base(carrier.id) + "/",
            json={
                "action": "block",
                "text": "News@Vendor.com, *@promo.example.com\nspam.io; nonsense",
            },
            headers=headers,
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["added"], body["changed"], body["unchanged"]) == (3, 0, 0)
        assert body["invalid"] == [
            {"value": "nonsense", "reason": "Not a valid email address or domain"}
        ]
        listed = await http.get(_base(carrier.id) + "/", headers=headers)
        assert [(r["pattern"], r["action"]) for r in listed.json()] == [
            ("*@promo.example.com", "block"),
            ("*@spam.io", "block"),
            ("news@vendor.com", "block"),
        ]

    async def test_repasting_is_harmless_and_a_new_action_moves_the_rule(
        self, db: AsyncSession, http: AsyncClient
    ):
        carrier = await _carrier(db, "9450002")
        _, headers = await _user_with_role(db, "o@x.com", carrier, "carrier_owner")
        url = _base(carrier.id) + "/"
        await http.post(url, json={"text": "a@x.com b@x.com"}, headers=headers)

        again = await http.post(url, json={"text": "a@x.com"}, headers=headers)
        moved = await http.post(
            url, json={"action": "allow", "text": "a@x.com A@X.com"}, headers=headers
        )

        assert (again.json()["added"], again.json()["unchanged"]) == (0, 1)
        assert (moved.json()["added"], moved.json()["changed"]) == (0, 1)
        assert len(moved.json()["rules"]) == 1
        rows = (await db.exec(select(UcInboxSenderRule))).all()
        assert sorted((r.pattern, r.action) for r in rows) == [
            ("a@x.com", "allow"),
            ("b@x.com", "block"),
        ]

    async def test_too_many_entries_is_refused_and_saves_nothing(
        self, db: AsyncSession, http: AsyncClient
    ):
        carrier = await _carrier(db, "9450003")
        _, headers = await _user_with_role(db, "o@x.com", carrier, "carrier_owner")
        text = " ".join(f"u{i}@x.com" for i in range(1001))

        response = await http.post(
            _base(carrier.id) + "/", json={"text": text}, headers=headers
        )

        assert response.status_code == 422
        assert (await db.exec(select(UcInboxSenderRule))).all() == []

    async def test_a_role_without_inboxes_manage_is_refused(
        self, db: AsyncSession, http: AsyncClient
    ):
        carrier = await _carrier(db, "9450004")
        _, headers = await _user_with_role(db, "v@x.com", carrier, "viewer")
        url = _base(carrier.id) + "/"

        assert (await http.get(url, headers=headers)).status_code == 403
        post = await http.post(url, json={"text": "a@x.com"}, headers=headers)
        assert post.status_code == 403
        assert (await db.exec(select(UcInboxSenderRule))).all() == []

    async def test_one_carrier_cannot_read_or_delete_anothers_rules(
        self, db: AsyncSession, http: AsyncClient
    ):
        mine, theirs = await _carrier(db, "9450005"), await _carrier(db, "9450006")
        _, headers = await _user_with_role(db, "o@x.com", mine, "carrier_owner")
        rule = UcInboxSenderRule(
            carrier_id=theirs.id, pattern="*@x.com", action="block"
        )
        await rule.save(db)

        assert (
            await http.get(_base(theirs.id) + "/", headers=headers)
        ).status_code == 403
        # Owner of ``mine`` addressing ``theirs`` is refused by the permission gate;
        # addressing their own carrier with the other's rule id is a 404.
        wrong = await http.delete(f"{_base(mine.id)}/{rule.id}", headers=headers)
        assert wrong.status_code == 404
        assert await UcInboxSenderRule.find(db, rule.id) is not None

    async def test_owner_deletes_a_rule(self, db: AsyncSession, http: AsyncClient):
        carrier = await _carrier(db, "9450007")
        _, headers = await _user_with_role(db, "o@x.com", carrier, "carrier_owner")
        rule = UcInboxSenderRule(
            carrier_id=carrier.id, pattern="*@x.com", action="block"
        )
        await rule.save(db)

        response = await http.delete(f"{_base(carrier.id)}/{rule.id}", headers=headers)

        assert response.status_code == 204
        assert (await db.exec(select(UcInboxSenderRule))).all() == []


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def _email(sender: str, message_id: str) -> dict:
    return {
        "from_address": sender,
        "message_id": message_id,
        "subject": "Hello",
        "body_text": "body",
    }


async def _inbox(db: AsyncSession, carrier: Carrier) -> UcInbox:
    inbox = UcInbox(name="Mail", type=UcInboxType.custom, carrier_id=carrier.id)
    await inbox.save(db)
    return inbox


def _service(
    db: AsyncSession, inbox: UcInbox
) -> tuple[IncomingEmailService, AsyncMock]:
    dispatcher = AsyncMock(spec=UcEventDispatcher)
    return IncomingEmailService(db=db, inbox=inbox, dispatcher=dispatcher), dispatcher


def _events(dispatcher: AsyncMock) -> list:
    return [call.args[0] for call in dispatcher.dispatch.call_args_list]


async def _rule(db, carrier, pattern, action) -> None:
    await UcInboxSenderRule(carrier_id=carrier.id, pattern=pattern, action=action).save(
        db
    )


class TestIncomingEmailAppliesSenderRules:
    async def test_a_blocked_sender_is_filed_in_the_archive_with_tasks_off(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "9450010")
        inbox = await _inbox(db, carrier)
        await _rule(db, carrier, "*@promo.com", SenderRuleAction.block)
        service, dispatcher = _service(db, inbox)

        await service.process(_email("deals@Promo.com", "<1@promo>"))

        conversation = (await db.exec(select(UcConversation))).one()
        assert conversation.status == ConversationStatus.archived
        assert conversation.ai_task_creation_enabled is False
        # Kept, not dropped: the message is on the record.
        assert len((await db.exec(select(UcMessage))).all()) == 1
        # But nothing reacts to it — no notification, triage or analysis.
        assert _events(dispatcher) == [UcEventType.INBOX_UPDATED]

    async def test_a_blocked_sender_keeps_one_archived_thread(self, db: AsyncSession):
        carrier = await _carrier(db, "9450011")
        inbox = await _inbox(db, carrier)
        await _rule(db, carrier, "*@promo.com", SenderRuleAction.block)
        service, _ = _service(db, inbox)

        await service.process(_email("deals@promo.com", "<1@promo>"))
        await service.process(_email("deals@promo.com", "<2@promo>"))

        assert len((await db.exec(select(UcConversation))).all()) == 1
        assert len((await db.exec(select(UcMessage))).all()) == 2

    async def test_an_allow_rule_is_the_exception_to_a_domain_block(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "9450012")
        inbox = await _inbox(db, carrier)
        await _rule(db, carrier, "*@broker.com", SenderRuleAction.block)
        await _rule(db, carrier, "safety@broker.com", SenderRuleAction.allow)
        service, dispatcher = _service(db, inbox)

        await service.process(_email("safety@broker.com", "<1@broker>"))

        conversation = (await db.exec(select(UcConversation))).one()
        assert conversation.status == ConversationStatus.pending
        assert conversation.ai_task_creation_enabled is True
        assert UcEventType.MESSAGE_CREATED in _events(dispatcher)

    async def test_a_sender_with_no_rule_is_handled_as_before(self, db: AsyncSession):
        carrier = await _carrier(db, "9450013")
        inbox = await _inbox(db, carrier)
        await _rule(db, carrier, "*@promo.com", SenderRuleAction.block)
        service, dispatcher = _service(db, inbox)

        await service.process(_email("dispatch@fleet.com", "<1@fleet>"))

        conversation = (await db.exec(select(UcConversation))).one()
        assert conversation.status == ConversationStatus.pending
        assert conversation.ai_task_creation_enabled is True
        assert _events(dispatcher)[:2] == [
            UcEventType.MESSAGE_CREATED,
            UcEventType.CONVERSATION_CREATED,
        ]

    async def test_another_carriers_rule_does_not_apply(self, db: AsyncSession):
        mine, theirs = await _carrier(db, "9450014"), await _carrier(db, "9450015")
        inbox = await _inbox(db, mine)
        await _rule(db, theirs, "*@promo.com", SenderRuleAction.block)
        service, _ = _service(db, inbox)

        await service.process(_email("deals@promo.com", "<1@promo>"))

        conversation = (await db.exec(select(UcConversation))).one()
        assert conversation.status == ConversationStatus.pending

    async def test_a_new_rule_switches_off_tasks_on_a_thread_already_open(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "9450016")
        inbox = await _inbox(db, carrier)
        service, dispatcher = _service(db, inbox)
        await service.process(_email("deals@promo.com", "<1@promo>"))
        conversation = (await db.exec(select(UcConversation))).one()
        conversation.status = ConversationStatus.open  # someone is working it
        await conversation.save(db)
        await _rule(db, carrier, "deals@promo.com", SenderRuleAction.block)
        dispatcher.dispatch.reset_mock()

        await service.process(_email("deals@promo.com", "<2@promo>"))

        await db.refresh(conversation)
        # Not archived under someone who may be working it — only the AI is off.
        # The reply moves it to pending, as any reply does.
        assert conversation.status == ConversationStatus.pending
        assert conversation.ai_task_creation_enabled is False
        # Published, so the open thread shows the reply and its new status, but
        # flagged so triage leaves it alone.
        assert _events(dispatcher) == [
            UcEventType.MESSAGE_CREATED,
            UcEventType.INBOX_UPDATED,
        ]
        message_event = dispatcher.dispatch.call_args_list[0].args[1]
        assert message_event["sender_filtered"] is True
        assert message_event["conversation_id"] == conversation.id

    async def test_a_driver_is_never_filtered(self, db: AsyncSession):
        carrier = await _carrier(db, "9450017")
        inbox = await _inbox(db, carrier)
        service, dispatcher = _service(db, inbox)
        # The driver writes in once, from an address nobody has ruled on yet...
        await service.process(_email("driver@other.com", "<0@d>"))
        contact = (await db.exec(select(UcContact))).one()
        contact.driver_id = 1
        await contact.save(db)
        # ...then the carrier blocks that whole domain.
        await _rule(db, carrier, "*@other.com", SenderRuleAction.block)
        dispatcher.dispatch.reset_mock()

        await service.process(_email("driver@other.com", "<1@d>"))

        conversation = (await db.exec(select(UcConversation))).one()
        assert conversation.ai_task_creation_enabled is True
        assert UcEventType.MESSAGE_CREATED in _events(dispatcher)


@pytest.mark.parametrize("sender", ["", "no-at-sign"])
async def test_an_unparseable_sender_is_never_filtered(db: AsyncSession, sender):
    from src.services.unifiedchat_service.sender_rules import resolve_sender_action

    carrier = await _carrier(db, "9450020")
    await _rule(db, carrier, "*@x.com", SenderRuleAction.block)

    assert await resolve_sender_action(db, carrier.id, sender) is None
    assert await resolve_sender_action(db, None, "a@x.com") is None
