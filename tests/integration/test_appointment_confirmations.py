"""Integration tests for orientation and road-test confirmations (ENG-811).

Covers the host half: the schedule routes taking a time, the settings block and
its contact check, the sweep task sending a reminder through the carrier's
Inbox, the listener deciding an inbound message is an answer, and the task
reading it. What a reply *means* is fleetmule-core's and tested there.

The SMS provider and the reply model are the only things stubbed; the sweep
runs against the same database, through the real driver sender, and writes
real UnifiedChat rows.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.appointment_confirmation import AppointmentConfirmation
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import (
    appointment_confirmation_service,
    chains_outreach_service,
)
from fleetmule_core.services.appointment_reply_analysis import (
    AppointmentReplyVerdict,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token
from src.events.types import UcEventType

SETTINGS = "/api/v1/carriers/{carrier_id}/settings"
CANDIDATE = "/api/v1/carriers/{carrier_id}/candidates/{candidate_id}"
TWILIO = "src.services.unifiedchat_service.sms.send.get_twilio_service_for_inbox"
ENABLED = {"appointment_confirmations": {"enabled": True}}


@pytest.fixture(autouse=True)
def driver_sender():
    """What app and worker startup do: install the Inbox sender in core."""
    from src.services.unifiedchat_service import driver_outreach_channel

    driver_outreach_channel.register()
    yield
    chains_outreach_service.register_driver_message_sender(None)


def _twilio():
    service = MagicMock()
    service.send_sms = AsyncMock(return_value=SimpleNamespace(sid="SM123"))
    return MagicMock(return_value=service), service


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


class _Session:
    """``get_async_db()`` / ``db_session_factory()`` over the test session."""

    def __init__(self, db):
        self.db = db

    async def __aenter__(self):
        return self.db

    async def __aexit__(self, *exc):
        return False


async def _carrier(db, admin_user, *, settings=ENABLED, usdot="8110001") -> Client:
    carrier = Client(name="Roadline", usdot_number=usdot, settings=settings)
    await carrier.save(db)
    await UserClientMembership(
        user_id=admin_user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
    return carrier


async def _candidate(db, carrier) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Akbar",
        last_name="Karimov",
        phone="+15555550100",
        status=DriverStatus.onboarding,
    )
    await driver.save(db)
    return driver


async def _book(client, token, carrier, driver, at: datetime, tz="America/Chicago"):
    return await client.post(
        CANDIDATE.format(carrier_id=carrier.id, candidate_id=driver.id)
        + "/road-test/schedule",
        headers=_auth(token),
        json={"scheduled_at": at.isoformat(), "timezone": tz},
    )


def _midday_zone() -> str:
    """A fixed-offset zone where it is about midday now, whatever the clock.

    The sweep reads the real clock, and reminders wait out the night where
    the appointment is; a booking in a zone where it happens to be night when
    the suite runs would be held, and the test would fail on a day nobody
    chose.
    """
    hours = (12 - datetime.now(UTC).hour + 12) % 24 - 12
    return f"{'-' if hours < 0 else '+'}{abs(hours):02d}:00"


async def _rows(db, driver_id) -> list[AppointmentConfirmation]:
    return list(
        (
            await db.exec(
                select(AppointmentConfirmation)
                .where(AppointmentConfirmation.driver_id == driver_id)
                .execution_options(populate_existing=True)
            )
        ).all()
    )


class TestSchedule:
    async def test_a_time_books_the_appointment_and_arms_it(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        driver = await _candidate(db, carrier)
        at = datetime(2026, 11, 3, 20, 0, tzinfo=UTC)

        resp = await _book(client, admin_token, carrier, driver, at)

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["road_test_status"] == "scheduled"
        assert body["road_test_date"] == "2026-11-03"
        # UTC; the test database hands it back without the offset.
        returned = datetime.fromisoformat(body["road_test_at"])
        assert returned.replace(tzinfo=returned.tzinfo or UTC) == at
        (row,) = await _rows(db, driver.id)
        assert (row.status, row.timezone) == ("awaiting", "America/Chicago")

    async def test_the_webs_wall_clock_time_is_placed_in_the_yards_zone(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        """The schedule form's own shape: the time as typed, and the zone."""
        carrier = await _carrier(db, admin_user)
        driver = await _candidate(db, carrier)

        resp = await client.post(
            CANDIDATE.format(carrier_id=carrier.id, candidate_id=driver.id)
            + "/road-test/schedule",
            headers=_auth(admin_token),
            json={
                "scheduled_date": "2026-11-03",
                "scheduled_at": "2026-11-03T14:00:00",
                "timezone": "America/Chicago",
            },
        )

        assert resp.status_code == 200, resp.text
        returned = datetime.fromisoformat(resp.json()["road_test_at"])
        # 2 PM Central (standard time by November) is 20:00 UTC.
        assert returned.replace(tzinfo=returned.tzinfo or UTC) == datetime(
            2026, 11, 3, 20, 0, tzinfo=UTC
        )
        assert resp.json()["road_test_notes"]["timezone"] == "America/Chicago"

    async def test_a_bare_day_still_books(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        driver = await _candidate(db, carrier)

        resp = await client.post(
            CANDIDATE.format(carrier_id=carrier.id, candidate_id=driver.id)
            + "/orientation/schedule",
            headers=_auth(admin_token),
            json={"scheduled_date": "2026-11-03"},
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["orientation_date"] == "2026-11-03"
        assert resp.json()["orientation_at"] is None
        assert await _rows(db, driver.id) == []

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"scheduled_at": "2026-11-03T14:00:00"},
            {"scheduled_at": "2026-11-03T14:00:00Z", "timezone": "Mars/Olympus"},
        ],
        ids=["nothing", "naive-without-zone", "unknown-zone"],
    )
    async def test_a_time_that_cannot_be_placed_is_422(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, body
    ):
        carrier = await _carrier(db, admin_user)
        driver = await _candidate(db, carrier)

        resp = await client.post(
            CANDIDATE.format(carrier_id=carrier.id, candidate_id=driver.id)
            + "/road-test/schedule",
            headers=_auth(admin_token),
            json=body,
        )

        assert resp.status_code == 422

    async def test_a_road_test_no_show_can_be_recorded(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user)
        driver = await _candidate(db, carrier)
        await _book(client, admin_token, carrier, driver, datetime.now(UTC))

        resp = await client.put(
            CANDIDATE.format(carrier_id=carrier.id, candidate_id=driver.id)
            + "/road-test/result",
            headers=_auth(admin_token),
            json={"result": "no_show"},
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["road_test_status"] == "no_show"
        # Confirmations are on for this carrier, so a no-show goes back to Lead.
        assert resp.json()["status"] == "lead"
        # And the board's list carries what its "No answer / No-show" mark reads.
        listed = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/", headers=_auth(admin_token)
        )
        (row,) = [c for c in listed.json()["items"] if c["id"] == driver.id]
        assert row["road_test_status"] == "no_show"

    async def test_a_no_show_with_the_form_filled_attaches_no_certificate(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, settings=None)
        driver = await _candidate(db, carrier)

        with patch(
            "fleetmule_core.services.screening_report_service.attach_screening_report",
            new=AsyncMock(),
        ) as attach:
            resp = await client.put(
                CANDIDATE.format(carrier_id=carrier.id, candidate_id=driver.id)
                + "/road-test/result",
                headers=_auth(admin_token),
                json={
                    "result": "no_show",
                    "examiner_name": "Akbar Karimov",
                    "examiner_signature": "AK",
                    "examiner_signature_date": "2026-11-03",
                },
            )

        assert resp.status_code == 200, resp.text
        attach.assert_not_awaited()
        # Confirmations are off for this carrier: the no-show moves nobody.
        assert resp.json()["status"] == "onboarding"
        assert (
            resp.json()["road_test_notes"]["form"]["examiner_name"] == "Akbar Karimov"
        )


class TestSettings:
    """The switch has its own untagged route; the tagged PATCH refuses it."""

    async def _put(self, client, token, carrier_id, block):
        return await client.put(
            SETTINGS.format(carrier_id=carrier_id) + "/appointment-confirmations",
            headers=_auth(token),
            json=block,
        )

    async def _user(self, db, email, *, active=True) -> User:
        user = User(
            email=email,
            first_name="Yard",
            last_name="Person",
            role=SystemRoleEnum.user,
            is_active=active,
        )
        await user.save(db)
        return user

    async def test_defaults_to_off_with_a_complete_shape(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, settings=None)

        resp = await client.get(
            SETTINGS.format(carrier_id=carrier.id), headers=_auth(admin_token)
        )

        assert resp.json()["appointment_confirmations"] == {
            "enabled": False,
            "contact_user_id": None,
        }

    async def test_a_member_contact_is_saved_and_audited(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, settings=None)

        resp = await self._put(
            client,
            admin_token,
            carrier.id,
            {"enabled": True, "contact_user_id": admin_user.id},
        )

        assert resp.status_code == 200, resp.text
        assert resp.json() == {"enabled": True, "contact_user_id": admin_user.id}
        await db.refresh(carrier)
        assert carrier.settings["appointment_confirmations"] == resp.json()
        (entry,) = (
            await db.exec(
                select(AuditLog).where(
                    AuditLog.action == "carrier.appointment_confirmations_updated"
                )
            )
        ).all()
        assert entry.metadata_["enabled"] is True

    @pytest.mark.parametrize("who", ["outsider", "inactive member"])
    async def test_a_contact_who_is_not_an_active_member_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, who
    ):
        carrier = await _carrier(db, admin_user, settings=None)
        user = await self._user(db, f"{who.replace(' ', '-')}@test.com")
        if who == "inactive member":
            await assign_carrier_role(
                db,
                user=user,
                carrier_id=carrier.id,
                role_name="recruiter",
                actor=admin_user,
            )
            user.is_active = False
            await user.save(db)

        resp = await self._put(
            client,
            admin_token,
            carrier.id,
            {"enabled": True, "contact_user_id": user.id},
        )

        assert resp.status_code == 422
        await db.refresh(carrier)
        assert carrier.settings is None

    async def test_a_contact_who_left_does_not_stop_it_being_switched_off(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        gone = await self._user(db, "gone-811@test.com", active=False)
        carrier = await _carrier(
            db,
            admin_user,
            settings={
                "appointment_confirmations": {
                    "enabled": True,
                    "contact_user_id": gone.id,
                }
            },
        )

        resp = await self._put(
            client,
            admin_token,
            carrier.id,
            {"enabled": False, "contact_user_id": gone.id},
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["enabled"] is False

    async def test_the_agent_tagged_patch_refuses_the_block(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, settings=None)

        resp = await client.patch(
            SETTINGS.format(carrier_id=carrier.id),
            headers=_auth(admin_token),
            json={"appointment_confirmations": {"enabled": True}},
        )

        assert resp.status_code == 422
        assert "Molly cannot change them" in resp.text
        await db.refresh(carrier)
        assert carrier.settings is None

    async def test_a_viewer_cannot_switch_it(
        self, client: AsyncClient, db: AsyncSession, admin_user
    ):
        carrier = await _carrier(db, admin_user, settings=None)
        viewer = await self._user(db, "viewer-811@test.com")
        await UserClientMembership(
            user_id=viewer.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await assign_carrier_role(
            db,
            user=viewer,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )
        token = create_access_token(subject=viewer.id, expires_delta=timedelta(hours=1))

        resp = await self._put(client, token, carrier.id, {"enabled": True})

        assert resp.status_code == 403


class TestReminderAndReply:
    async def _reminded(self, client, db, admin_user, admin_token):
        carrier = await _carrier(db, admin_user)
        inbox = UcInbox(carrier_id=carrier.id, name="Ops", phone_number="+15550001111")
        await inbox.save(db)
        driver = await _candidate(db, carrier)
        start = datetime.now(UTC) + timedelta(hours=20)
        booked = await _book(
            client, admin_token, carrier, driver, start, tz=_midday_zone()
        )
        assert booked.is_success, booked.text

        from src.workers.tasks import appointment_confirmations as task

        factory, twilio = _twilio()
        with (
            patch(TWILIO, factory),
            patch.object(task, "get_async_db", lambda: _Session(db)),
        ):
            await task._sweep()
        return carrier, inbox, driver, twilio

    def _ctx(self, db, event_type=UcEventType.MESSAGE_CREATED):
        return SimpleNamespace(
            redis=SimpleNamespace(set=AsyncMock(return_value=True)),
            celery=MagicMock(),
            db_session_factory=lambda: _Session(db),
            event_type=event_type,
        )

    async def _incoming(self, db, carrier, driver, text="yes") -> UcMessage:
        """The driver's reply, in the thread the reminder went out in."""
        contact = (
            await db.exec(select(UcContact).where(UcContact.driver_id == driver.id))
        ).one()
        (row,) = await _rows(db, driver.id)
        conversation = await db.get(UcConversation, row.uc_conversation_id)
        message = UcMessage(
            carrier_id=carrier.id,
            conversation_id=conversation.id,
            inbox_id=conversation.inbox_id,
            contact_id=contact.id,
            message_type="incoming",
            channel_type="sms",
            content=text,
        )
        await message.save(db)
        return message

    async def test_the_sweep_texts_the_reminder_through_the_inbox(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier, _, driver, twilio = await self._reminded(
            client, db, admin_user, admin_token
        )

        twilio.send_sms.assert_awaited_once()
        sent = str(twilio.send_sms.await_args)
        assert "road test with Roadline" in sent
        assert "Reply YES to confirm" in sent
        (row,) = await _rows(db, driver.id)
        assert row.day_reminder_outcome == "sent"
        assert row.uc_conversation_id is not None
        # The reply is matched by this link.
        contact = (
            await db.exec(select(UcContact).where(UcContact.driver_id == driver.id))
        ).one()
        assert contact.carrier_id == carrier.id

    async def test_a_reminded_drivers_message_is_enqueued_as_an_answer(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        from src.events.listeners.appointment_reply import (
            REPLY_TASK_NAME,
            on_message_event_for_appointment_reply,
        )

        carrier, _, driver, _ = await self._reminded(
            client, db, admin_user, admin_token
        )
        message = await self._incoming(db, carrier, driver)
        ctx = self._ctx(db)

        await on_message_event_for_appointment_reply(
            {"message_id": message.id, "message_type": "incoming"}, ctx
        )

        ctx.celery.send_task.assert_called_once()
        assert ctx.celery.send_task.call_args.args[0] == REPLY_TASK_NAME
        assert ctx.celery.send_task.call_args.kwargs["args"] == [
            {"message_id": message.id}
        ]

    async def test_a_driver_with_no_reminder_out_enqueues_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        from src.events.listeners.appointment_reply import (
            on_message_event_for_appointment_reply,
        )

        carrier, _, driver, _ = await self._reminded(
            client, db, admin_user, admin_token
        )
        message = await self._incoming(db, carrier, driver)
        for row in await _rows(db, driver.id):
            row.day_reminder_outcome = None
            await row.save(db)
        ctx = self._ctx(db)

        await on_message_event_for_appointment_reply({"message_id": message.id}, ctx)

        ctx.celery.send_task.assert_not_called()
        ctx.redis.set.assert_not_called()

    @pytest.mark.parametrize(
        "attributes",
        [None, {"data": {"summary": "Driver called back."}}],
        ids=["no-content", "call-summary"],
    )
    async def test_an_update_bringing_no_new_answer_enqueues_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, attributes
    ):
        from src.events.listeners.appointment_reply import (
            on_message_event_for_appointment_reply,
        )

        carrier, _, driver, _ = await self._reminded(
            client, db, admin_user, admin_token
        )
        message = await self._incoming(db, carrier, driver)
        ctx = self._ctx(db, UcEventType.MESSAGE_UPDATED)

        await on_message_event_for_appointment_reply(
            {"message_id": message.id, "content_attributes": attributes}, ctx
        )

        ctx.celery.send_task.assert_not_called()
        ctx.redis.set.assert_not_called()

    async def test_a_worker_with_no_sender_claims_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        from src.workers.tasks import appointment_confirmations as task

        carrier = await _carrier(db, admin_user)
        driver = await _candidate(db, carrier)
        start = datetime.now(UTC) + timedelta(hours=20)
        assert (
            await _book(client, admin_token, carrier, driver, start, tz=_midday_zone())
        ).is_success
        chains_outreach_service.register_driver_message_sender(None)

        with patch.object(task, "get_async_db", lambda: _Session(db)):
            await task._sweep()

        (row,) = await _rows(db, driver.id)
        assert row.day_reminder_outcome is None

    async def test_the_task_reads_the_reply_and_confirms(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        from src.workers.tasks import appointment_confirmations as task

        carrier, _, driver, _ = await self._reminded(
            client, db, admin_user, admin_token
        )
        message = await self._incoming(db, carrier, driver, "Yes I'll be there")
        analyze = AsyncMock(
            return_value=AppointmentReplyVerdict(
                verdict="confirmed", recommend_apply=True, summary="Coming."
            )
        )

        with (
            patch.object(task, "get_async_db", lambda: _Session(db)),
            patch.object(
                appointment_confirmation_service, "analyze_appointment_reply", analyze
            ),
        ):
            await task._process_driver_reply({"message_id": message.id})

        assert analyze.await_args.kwargs["reply_text"] == "Yes I'll be there"
        (row,) = await _rows(db, driver.id)
        assert row.status == "confirmed"
        assert row.reply_message_id == message.id


def test_the_sweep_is_on_the_beat_and_its_module_is_loaded():
    from src.workers.celery_app import app

    entry = app.conf.beat_schedule["appointment-confirmations-sweep"]
    assert entry["task"] == "src.workers.tasks.appointment_confirmations.sweep"
    assert "src.workers.tasks.appointment_confirmations" in app.conf.include
