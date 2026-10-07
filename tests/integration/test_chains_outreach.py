"""Integration tests for winter-chain driver outreach (ENG-805).

Covers the two routes under /api/v1/carriers/{client_id}/vehicles/chains-outreach
— refusals before anything is queued, RBAC, the hand-off to the send task, the
Inbox send and the results table — plus the host half of reply capture: the
listener that decides an inbound message is an answer, and the task that reads
it.

The SMS provider and the Celery hand-off are the only things stubbed; the send
task is then run against the same database, and contacts, conversations and
messages are the real UnifiedChat rows it writes.
"""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.chains_outreach import ChainsOutreach
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    DriverStatus,
    Vehicle,
    VehicleAssignment,
)
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import chains_outreach_service
from fleetmule_core.services.agent_identity_service import MOLLY_DISPLAY_NAME
from fleetmule_core.services.chains_reply_analysis import ChainsReplyVerdict
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

URL = "/api/v1/carriers/{client_id}/vehicles/chains-outreach"
ENABLED = {"winter_chains": {"enabled": True, "applies_to": ["tractor"]}}
TWILIO = "src.services.unifiedchat_service.sms.send.get_twilio_service_for_inbox"
DELAY = "src.workers.tasks.chains_outreach.send_outreach.delay"


@pytest.fixture(autouse=True)
def driver_sender():
    """What app startup does: install the Inbox sender in core's registry."""
    from src.services.unifiedchat_service import driver_outreach_channel

    driver_outreach_channel.register()
    yield
    chains_outreach_service.register_driver_message_sender(None)


def _twilio():
    service = MagicMock()
    service.send_sms = AsyncMock(return_value=SimpleNamespace(sid="SM123"))
    return MagicMock(return_value=service), service


async def _carrier(db, admin_user, *, settings=ENABLED, usdot="8050001") -> Client:
    carrier = Client(name="Chainline", usdot_number=usdot, settings=settings)
    await carrier.save(db)
    await UserClientMembership(
        user_id=admin_user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
    return carrier


async def _inbox(db, carrier, *, phone="+15550001111", email=None) -> UcInbox:
    inbox = UcInbox(carrier_id=carrier.id, name="Ops", phone_number=phone, email=email)
    await inbox.save(db)
    return inbox


async def _unit_with_driver(
    db, carrier, unit="101", *, phone="+15555550100", first="Mike"
) -> tuple[Vehicle, Driver]:
    vehicle = Vehicle(
        client_id=carrier.id, unit_number=unit, type="tractor", status="active"
    )
    await vehicle.save(db)
    driver = Driver(
        client_id=carrier.id,
        first_name=first,
        last_name="Driver",
        phone=phone,
        status=DriverStatus.active,
    )
    await driver.save(db)
    await VehicleAssignment(
        vehicle_id=vehicle.id,
        driver_id=driver.id,
        client_id=carrier.id,
        role=AssignmentRole.primary,
        status=AssignmentStatus.active,
    ).save(db)
    return vehicle, driver


async def _viewer_token(db, carrier, admin_user) -> str:
    user = User(
        email="chains-outreach-viewer@test.com",
        first_name="View",
        last_name="Only",
        hashed_password=get_password_hash("pw_viewer_123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name="viewer", actor=admin_user
    )
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


class _Session:
    """``ctx.db_session_factory()`` over the test session, left open."""

    def __init__(self, db):
        self.db = db

    async def __aenter__(self):
        return self.db

    async def __aexit__(self, *exc):
        return False


async def _start(client, carrier, token, json=None):
    """POST the start route, catching what it hands to the send task."""
    queued: list[dict] = []
    with patch(DELAY, side_effect=queued.append):
        kwargs = {} if json is None else {"json": json}
        resp = await client.post(
            URL.format(client_id=carrier.id), headers=_auth(token), **kwargs
        )
    return resp, queued


async def _send(db, queued: list[dict], factory) -> None:
    """What the worker does with each hand-off."""
    from src.workers.tasks import chains_outreach as task

    for payload in queued:
        with (
            patch(TWILIO, factory),
            patch.object(task, "get_async_db", lambda: _Session(db)),
        ):
            await task._send_outreach(payload)


class TestStartRefusals:
    async def test_winter_chains_off_is_400_and_sends_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, settings={})
        await _inbox(db, carrier)
        await _unit_with_driver(db, carrier)

        resp, queued = await _start(client, carrier, admin_token, json={})

        assert resp.status_code == 400
        assert "Winter chains is disabled" in resp.json()["detail"]
        assert queued == []

    async def test_no_inbox_is_400_naming_where_to_set_one_up(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        await _unit_with_driver(db, carrier)

        resp = await client.post(
            URL.format(client_id=carrier.id), json={}, headers=_auth(admin_token)
        )

        assert resp.status_code == 400
        assert "Settings → Inbox" in resp.json()["detail"]

    async def test_a_channel_the_inbox_cannot_send_on_is_400_naming_it(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        await _inbox(db, carrier, phone="+15550001111", email=None)
        await _unit_with_driver(db, carrier)

        resp = await client.post(
            URL.format(client_id=carrier.id),
            json={"channels": ["sms", "email"]},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400
        assert "an email address to send from" in resp.json()["detail"]

    async def test_a_role_barred_from_sms_on_the_inbox_is_refused_before_sending(
        self, client: AsyncClient, db: AsyncSession, admin_user
    ):
        carrier = await _carrier(db, admin_user)
        inbox = await _inbox(db, carrier)
        inbox.additional_attributes = {
            "channel_role_permissions": {"phone": {"fleet_manager": False}}
        }
        await inbox.save(db)
        await _unit_with_driver(db, carrier)
        user = User(
            email="chains-outreach-fm@test.com",
            first_name="Fleet",
            last_name="Manager",
            hashed_password=get_password_hash("pw_fleet_123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await user.save(db)
        await UserClientMembership(
            user_id=user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await assign_carrier_role(
            db,
            user=user,
            carrier_id=carrier.id,
            role_name="fleet_manager",
            actor=admin_user,
        )
        token = create_access_token(
            token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
        )

        resp, queued = await _start(client, carrier, token, json={})

        assert resp.status_code == 403
        assert "channel" in resp.json()["detail"]
        assert queued == []

    async def test_a_viewer_cannot_start_one(
        self, client: AsyncClient, db: AsyncSession, admin_user
    ):
        carrier = await _carrier(db, admin_user)
        await _inbox(db, carrier)
        token = await _viewer_token(db, carrier, admin_user)

        resp = await client.post(
            URL.format(client_id=carrier.id), json={}, headers=_auth(token)
        )

        assert resp.status_code == 403


class TestStartAndResults:
    async def test_asks_the_driver_through_the_inbox_and_reports_it(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        inbox = await _inbox(db, carrier)
        vehicle, driver = await _unit_with_driver(db, carrier)
        await Vehicle(
            client_id=carrier.id, unit_number="102", type="tractor", status="active"
        ).save(db)  # no driver
        factory, service = _twilio()

        # No body at all: the bare call is the common one, and the agent
        # surface sends none when it has no field to fill.
        resp, queued = await _start(client, carrier, admin_token)

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert (body["drivers_queued"], body["units_queued"]) == (1, 1)
        assert body["not_sent"] == {"no_driver": 1}
        assert body["summary"] == (
            "Queued a message to 1 driver about 1 unit; it goes out within a "
            "minute. 1 unit cannot be asked (no driver assigned: 1)."
        )
        # The request itself sent nothing; it handed the batch over.
        service.send_sms.assert_not_called()
        assert queued == [
            {"client_id": carrier.id, "batch_id": body["batch_id"], "message": None}
        ]

        await _send(db, queued, factory)

        sent = service.send_sms.await_args.kwargs
        assert sent["to_phone"] == "+15555550100"
        assert sent["from_phone"] == "+15550001111"
        assert "unit 101" in sent["body"]

        # The thread is a real conversation, on a contact linked to the driver
        # — the link the reply is matched by.
        contact = (
            await db.exec(select(UcContact).where(UcContact.carrier_id == carrier.id))
        ).one()
        assert contact.driver_id == driver.id
        conversation = (
            await db.exec(
                select(UcConversation).where(UcConversation.contact_id == contact.id)
            )
        ).one()
        assert conversation.inbox_id == inbox.id

        results = await client.get(
            URL.format(client_id=carrier.id), headers=_auth(admin_token)
        )
        assert results.status_code == 200
        report = results.json()
        assert report["batch_id"] == body["batch_id"]
        assert report["requested_by"]
        assert report["total"] == 2
        assert report["counts"]["sent"] == 1 and report["counts"]["not_sent"] == 1
        by_unit = {row["unit_number"]: row for row in report["rows"]}
        assert by_unit["101"]["uc_conversation_id"] == conversation.id
        assert by_unit["102"]["not_sent_reason"] == "no_driver"

    async def test_results_before_any_outreach_are_empty_not_missing(
        self, client: AsyncClient, db: AsyncSession, admin_user
    ):
        carrier = await _carrier(db, admin_user)
        token = await _viewer_token(db, carrier, admin_user)

        resp = await client.get(URL.format(client_id=carrier.id), headers=_auth(token))

        assert resp.status_code == 200
        assert resp.json()["batch_id"] is None
        assert resp.json()["rows"] == []

    async def test_an_unknown_batch_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)

        resp = await client.get(
            URL.format(client_id=carrier.id) + "?batch_id=nope",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 404

    async def test_a_queue_outage_sends_nothing_and_says_so(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        await _inbox(db, carrier)
        await _unit_with_driver(db, carrier)

        with patch(DELAY, side_effect=ConnectionError("broker down")):
            resp = await client.post(
                URL.format(client_id=carrier.id), json={}, headers=_auth(admin_token)
            )

        assert resp.status_code == 503
        assert "none were sent" in resp.json()["detail"]
        report = (
            await client.get(
                URL.format(client_id=carrier.id), headers=_auth(admin_token)
            )
        ).json()
        [row] = report["rows"]
        assert (row["status"], row["not_sent_reason"]) == ("not_sent", "send_failed")
        # Closed rather than left queued, so asking again is not blocked.
        resp, queued = await _start(client, carrier, admin_token, json={})
        assert (resp.json()["units_queued"], resp.json()["already_asked"]) == (1, 0)

    async def test_a_worker_that_cannot_send_closes_the_batch(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        await _inbox(db, carrier)
        await _unit_with_driver(db, carrier)
        resp, queued = await _start(client, carrier, admin_token, json={})
        assert resp.json()["units_queued"] == 1
        factory, service = _twilio()
        # A worker process that never registered the sender (UnifiedChat off).
        chains_outreach_service.register_driver_message_sender(None)

        await _send(db, queued, factory)

        service.send_sms.assert_not_called()
        report = (
            await client.get(
                URL.format(client_id=carrier.id), headers=_auth(admin_token)
            )
        ).json()
        [row] = report["rows"]
        assert (row["status"], row["not_sent_reason"]) == ("not_sent", "send_failed")

    async def test_a_blocked_contact_is_never_messaged(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        await _inbox(db, carrier)
        _, driver = await _unit_with_driver(db, carrier)
        await UcContact(
            carrier_id=carrier.id,
            phone_number="+15555550100",
            driver_id=driver.id,
            is_blocked=True,
        ).save(db)
        resp, queued = await _start(client, carrier, admin_token, json={})
        assert resp.json()["units_queued"] == 1
        factory, service = _twilio()
        carrier_id = carrier.id

        # Core rolls the session back after a failed send; in production the
        # batch is already committed, here it lives in the test transaction.
        with patch.object(db, "rollback", AsyncMock()):
            await _send(db, queued, factory)

        service.send_sms.assert_not_called()
        report = (
            await client.get(
                URL.format(client_id=carrier_id), headers=_auth(admin_token)
            )
        ).json()
        [row] = report["rows"]
        assert (row["status"], row["not_sent_reason"]) == ("not_sent", "send_failed")

    async def test_a_number_linked_to_another_driver_is_not_messaged(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        # Team drivers sharing a phone: the contact is linked to the other
        # one, whose reply would otherwise confirm this driver's unit.
        carrier = await _carrier(db, admin_user)
        await _inbox(db, carrier)
        _, driver = await _unit_with_driver(db, carrier)
        other = Driver(
            client_id=carrier.id,
            first_name="Team",
            last_name="Mate",
            phone="+15555550100",
            status=DriverStatus.active,
        )
        await other.save(db)
        await UcContact(
            carrier_id=carrier.id, phone_number="+15555550100", driver_id=other.id
        ).save(db)
        resp, queued = await _start(client, carrier, admin_token, json={})
        assert resp.json()["units_queued"] == 1
        factory, service = _twilio()
        carrier_id, driver_id = carrier.id, driver.id

        # Core rolls the session back after a failed send; in production the
        # batch is already committed, here it lives in the test transaction.
        with patch.object(db, "rollback", AsyncMock()):
            await _send(db, queued, factory)

        service.send_sms.assert_not_called()
        report = (
            await client.get(
                URL.format(client_id=carrier_id), headers=_auth(admin_token)
            )
        ).json()
        [row] = report["rows"]
        assert (row["status"], row["not_sent_reason"]) == ("not_sent", "send_failed")
        assert row["driver_id"] == driver_id

    async def test_an_outreach_molly_started_is_credited_to_her(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        molly = User(
            email="molly@agents.fleetmule.internal",
            first_name="",
            last_name="",
            role=SystemRoleEnum.user,
            is_active=True,
            is_service=True,
        )
        await molly.save(db)
        vehicle, _ = await _unit_with_driver(db, carrier)
        await ChainsOutreach(
            client_id=carrier.id,
            batch_id="b",
            vehicle_id=vehicle.id,
            status="queued",
            requested_by_user_id=molly.id,
        ).save(db)

        report = (
            await client.get(
                URL.format(client_id=carrier.id), headers=_auth(admin_token)
            )
        ).json()

        assert report["requested_by"] == MOLLY_DISPLAY_NAME

    async def test_email_goes_out_escaped_with_a_plain_preview(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        from src.services.unifiedchat_service import driver_outreach_channel

        carrier = await _carrier(db, admin_user)
        carrier.name = "A&B <Freight>"
        await carrier.save(db)
        await _inbox(db, carrier, phone=None, email="ops@chainline.test")
        _, driver = await _unit_with_driver(db, carrier)
        captured = {}

        async def fake_send_text(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(id=1)

        with patch(
            "src.services.unifiedchat_service.email.send.SendEmailService.send_text",
            fake_send_text,
        ):
            conversation_id = await driver_outreach_channel.send_to_driver(
                db,
                client_id=carrier.id,
                driver=SimpleNamespace(
                    driver_id=driver.id,
                    email="d@example.com",
                    phone=None,
                    name="Mike Driver",
                ),
                channel="email",
                body="Hi Mike, A&B <Freight> is checking winter chains.",
                subject="Winter chains — unit 101",
                sender_user_id=admin_user.id,
            )

        assert conversation_id is not None
        assert (
            captured["content"] == "Hi Mike, A&B <Freight> is checking winter chains."
        )
        assert captured["content_attributes"] == {
            "subject": "Winter chains — unit 101",
            "body_html": "<p>Hi Mike, A&amp;B &lt;Freight&gt; is checking winter "
            "chains.</p>",
        }


async def _incoming_from(db, carrier, inbox, driver, text="yes", **fields) -> UcMessage:
    """The driver's reply, in the thread the question went out in if there is one."""
    from src.services.unifiedchat_service.builders.conversation_builder import (
        ConversationBuilder,
    )

    contact = (
        await db.exec(select(UcContact).where(UcContact.driver_id == driver.id))
    ).first()
    if contact is None:
        contact = UcContact(
            carrier_id=carrier.id, phone_number=driver.phone, driver_id=driver.id
        )
        await contact.save(db)
    conversation, _ = await ConversationBuilder(
        db=db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=carrier.id
    ).find_or_create()
    message = UcMessage(
        carrier_id=carrier.id,
        conversation_id=conversation.id,
        inbox_id=inbox.id,
        contact_id=contact.id,
        message_type="incoming",
        **({"channel_type": "sms", "content": text} | fields),
    )
    await message.save(db)
    return message


class TestReplyCapture:
    async def _asked(self, client, db, admin_user, admin_token):
        carrier = await _carrier(db, admin_user)
        inbox = await _inbox(db, carrier)
        vehicle, driver = await _unit_with_driver(db, carrier)
        factory, _ = _twilio()
        resp, queued = await _start(client, carrier, admin_token, json={})
        assert resp.json()["units_queued"] == 1
        await _send(db, queued, factory)
        return carrier, inbox, vehicle, driver

    def _ctx(self, db):
        return SimpleNamespace(
            redis=SimpleNamespace(set=AsyncMock(return_value=True)),
            celery=MagicMock(),
            db_session_factory=lambda: _Session(db),
            event_type=None,
        )

    async def test_an_asked_drivers_message_is_enqueued_as_an_answer(
        self, client, db, admin_user, admin_token
    ):
        from src.events.listeners.chains_outreach_reply import (
            REPLY_TASK_NAME,
            on_message_event_for_chains_reply,
        )

        carrier, inbox, _, driver = await self._asked(
            client, db, admin_user, admin_token
        )
        message = await _incoming_from(db, carrier, inbox, driver)
        ctx = self._ctx(db)

        await on_message_event_for_chains_reply(
            {"message_id": message.id, "message_type": "incoming"}, ctx
        )

        ctx.celery.send_task.assert_called_once()
        name = ctx.celery.send_task.call_args.args[0]
        assert name == REPLY_TASK_NAME
        assert ctx.celery.send_task.call_args.kwargs["args"] == [
            {"message_id": message.id}
        ]

    async def test_a_driver_nobody_asked_enqueues_nothing(self, db, admin_user):
        from src.events.listeners.chains_outreach_reply import (
            on_message_event_for_chains_reply,
        )

        carrier = await _carrier(db, admin_user)
        inbox = await _inbox(db, carrier)
        _, driver = await _unit_with_driver(db, carrier)
        message = await _incoming_from(db, carrier, inbox, driver)
        ctx = self._ctx(db)

        await on_message_event_for_chains_reply({"message_id": message.id}, ctx)

        ctx.celery.send_task.assert_not_called()
        ctx.redis.set.assert_not_called()

    async def test_a_call_back_is_read_once_its_transcript_lands(
        self, client, db, admin_user, admin_token
    ):
        from src.events.listeners.chains_outreach_reply import (
            on_message_event_for_chains_reply,
        )

        carrier, inbox, _, driver = await self._asked(
            client, db, admin_user, admin_token
        )
        call = await _incoming_from(
            db,
            carrier,
            inbox,
            driver,
            channel_type="phone_call",
            content_type="voice_call",
            content="Incoming call from +15555550100",
            content_attributes={},
        )
        ctx = self._ctx(db)

        # Ringing: nothing to read yet, and the key is not spent on it.
        await on_message_event_for_chains_reply({"message_id": call.id}, ctx)
        ctx.celery.send_task.assert_not_called()
        ctx.redis.set.assert_not_called()

        call.content_attributes = {
            "data": {"transcript": {"dialogue": "Driver: yes, chains are in"}}
        }
        await call.save(db)
        await on_message_event_for_chains_reply({"message_id": call.id}, ctx)

        ctx.celery.send_task.assert_called_once()

    async def test_our_own_outgoing_message_enqueues_nothing(
        self, client, db, admin_user, admin_token
    ):
        from src.events.listeners.chains_outreach_reply import (
            on_message_event_for_chains_reply,
        )

        carrier, inbox, _, driver = await self._asked(
            client, db, admin_user, admin_token
        )
        message = await _incoming_from(db, carrier, inbox, driver)
        message.message_type = "outgoing"
        await message.save(db)
        ctx = self._ctx(db)

        await on_message_event_for_chains_reply({"message_id": message.id}, ctx)

        ctx.celery.send_task.assert_not_called()

    async def test_the_task_reads_the_reply_and_tags_the_unit(
        self, client, db, admin_user, admin_token
    ):
        from src.workers.tasks import chains_outreach as task

        carrier, inbox, vehicle, driver = await self._asked(
            client, db, admin_user, admin_token
        )
        message = await _incoming_from(
            db, carrier, inbox, driver, text="Yes, two sets in the box"
        )
        analyze = AsyncMock(
            return_value=ChainsReplyVerdict(
                verdict="has_chains", recommend_record=True, summary="Has chains."
            )
        )

        with (
            patch.object(task, "get_async_db", lambda: _Session(db)),
            patch.object(chains_outreach_service, "analyze_chains_reply", analyze),
        ):
            await task._process_driver_reply({"message_id": message.id})

        assert analyze.await_args.kwargs["reply_text"] == "Yes, two sets in the box"
        await db.refresh(vehicle)
        assert vehicle.has_chains is True
        assert "by SMS reply" in vehicle.chains_note
        report = await client.get(
            URL.format(client_id=carrier.id), headers=_auth(admin_token)
        )
        [row] = report.json()["rows"]
        assert (row["status"], row["auto_tagged"]) == ("confirmed", True)
        assert row["reply_text"] == "Yes, two sets in the box"


@pytest.mark.parametrize("path", ["", "?batch_id=x"])
async def test_the_path_is_not_taken_by_the_vehicle_detail_route(
    client: AsyncClient, db: AsyncSession, admin_user, admin_token, path
):
    """``/{vehicle_id}`` on the vehicles router would 422 here if mounted first."""
    carrier = await _carrier(db, admin_user)

    resp = await client.get(
        URL.format(client_id=carrier.id) + path, headers=_auth(admin_token)
    )

    assert resp.status_code in (200, 404)
    assert resp.status_code != 422


@pytest.mark.parametrize(("retries", "abandoned"), [(0, False), (2, True)])
def test_the_send_task_closes_the_batch_only_when_it_gives_up(retries, abandoned):
    from src.workers.tasks import chains_outreach as task

    payload = {"client_id": 1, "batch_id": "b", "message": None}
    abandon = AsyncMock()
    with (
        patch.object(task, "_send_outreach", AsyncMock(side_effect=OSError("db"))),
        patch.object(task, "_abandon", abandon),
    ):
        task.send_outreach.push_request(retries=retries)
        try:
            with pytest.raises(OSError):
                task.send_outreach.run(payload)
        finally:
            task.send_outreach.pop_request()

    assert abandon.await_count == (1 if abandoned else 0)
