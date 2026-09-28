"""Integration tests for the PEV page's Inbox call history.

A call placed to a previous employer from the platform number is already a
complete record in UnifiedChat. These cover the matching that puts it on the
candidate's PEV log without anyone typing a note:

  GET  /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/
  GET  /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}

plus the two rules that keep the match honest — a call belongs to one carrier,
and to the window in which the request was open — and the transcript-ready hook
that buys a PEV call its AI summary up front.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.driver_application import (
    DriverApplication,
    EmploymentHistory,
)
from fleetmule_core.models.pev import PevRequest, PevRequestStatus, PevResponse
from fleetmule_core.models.task import Task
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

EMPLOYER_PHONE = "555-111-2222"
EMPLOYER_E164 = "+15551112222"

_usdot_counter = 9500


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, user: User) -> Client:
    carrier = Client(
        name="PEV Call History Carrier",
        usdot_number=_next_usdot(),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_pev(
    db: AsyncSession,
    carrier: Client,
    *,
    employer_phone: str | None = EMPLOYER_PHONE,
    status: PevRequestStatus = PevRequestStatus.sent,
    created_at: datetime | None = None,
    completed_at: datetime | None = None,
) -> tuple[Driver, PevRequest]:
    driver = Driver(
        client_id=carrier.id,
        first_name="Jane",
        last_name="Candidate",
        lifecycle_stage=LifecycleStage.onboarding,
    )
    await driver.save(db)
    application = DriverApplication(
        driver_id=driver.id,
        first_name="Jane",
        last_name="Candidate",
    )
    await application.save(db)
    entry = EmploymentHistory(
        driver_application_id=application.id,
        employer_name="Old Trucking Co",
        employer_email="hr@oldtrucking.example.com",
        employer_phone=employer_phone,
        position_held="Driver",
    )
    await entry.save(db)
    pev = PevRequest(
        driver_id=driver.id,
        client_id=carrier.id,
        employment_history_id=entry.id,
        employer_name="Old Trucking Co",
        employer_email="hr@oldtrucking.example.com",
        status=status,
        completed_at=completed_at,
    )
    await pev.save(db)
    if created_at is not None:
        pev.created_at = created_at
        await pev.save(db)
    return driver, pev


async def _make_call(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    phone: str = EMPLOYER_E164,
    call_sid: str = "CA-pev-1",
    direction: str = "outbound",
    data: dict | None = None,
    created_at: datetime | None = None,
    contact: UcContact | None = None,
) -> UcMessage:
    """Persist a voice_call message the way the call pipeline would."""
    if contact is None:
        contact = UcContact(
            name="Old Trucking Co HR",
            phone_number=phone,
            carrier_id=carrier_id,
            is_guest=True,
        )
        await contact.save(db)

    inbox = UcInbox(name="Platform Voice", type=UcInboxType.primary, carrier_id=None)
    await inbox.save(db)

    existing = (await db.exec(select(UcConversation))).all()
    conversation = UcConversation(
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=carrier_id,
        status="open",
        display_id=max((c.display_id for c in existing), default=0) + 1,
    )
    await conversation.save(db)

    payload = {
        "status": "completed",
        "call_direction": direction,
        "from": "+15559876543",
        "to": phone,
        "call_duration": 134,
    }
    payload.update(data or {})

    message = UcMessage(
        conversation_id=conversation.id,
        inbox_id=inbox.id,
        carrier_id=carrier_id,
        contact_id=contact.id,
        content=f"Outgoing call to {phone}",
        source_id=call_sid,
        message_type=(
            MessageType.outgoing if direction == "outbound" else MessageType.incoming
        ),
        content_type=ContentType.voice_call,
        channel_type=ChannelType.phone_call,
        status=MessageStatus.delivered,
        content_attributes={"data": payload},
    )
    await message.save(db)
    if created_at is not None:
        message.created_at = created_at
        await message.save(db)
    return message


def _call_events(payload: dict) -> list[dict]:
    return [e for e in payload["timeline_events"] if e["type"] == "call_history"]


def molly_reads(
    verdict: str = "confirmed",
    recommend: bool = True,
    summary: str = "HR confirmed the dates of employment.",
    actions: list[str] | None = None,
):
    """Stub the one model call the rolling summary makes.

    There is only one to stub now: per-message verdicts are gone, and the whole
    history is read in a single pass by ``analyse_contact_history``.
    """
    from fleetmule_core.services.pev_contact_analysis import PevContactRead

    return patch(
        "fleetmule_core.services.pev_contact_analysis.analyse_contact_history",
        AsyncMock(
            return_value=PevContactRead(
                summary=summary,
                verdict=verdict,
                recommend_complete=recommend,
                suggested_actions=actions
                if actions is not None
                else (["Mark this PEV verified"] if recommend else ["Call again"]),
            )
        ),
    )


async def _record_verification(
    db: AsyncSession,
    pev: PevRequest,
    message: UcMessage,
    actor: User,
) -> PevResponse:
    """Record a call answer and refresh the PEV's summary, as the hook does."""
    from fleetmule_core.services.pev_service import pev_service

    from src.services.pev_contact_history import refresh_pev_summary

    with molly_reads():
        response = await pev_service.record_call_verification(
            db,
            pev.id,
            uc_message_id=message.id,
            call_sid=message.source_id,
            transcript="Recruiter: dates? HR: 2021 to 2023, rehireable.",
            contact_name="Old Trucking Co HR",
            phone_number=EMPLOYER_E164,
        )
        await refresh_pev_summary(db, pev.id)
    assert response is not None
    return response


# ---------------------------------------------------------------------------
# TestPevCallHistoryMatching
# ---------------------------------------------------------------------------


class TestPevCallHistoryMatching:
    """Which Inbox calls reach a PEV request's log."""

    @pytest.mark.asyncio
    async def test_call_to_employer_phone_appears_on_pev_log(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier)
        await _make_call(
            db,
            carrier_id=carrier.id,
            data={
                "summary": {
                    "status": "ready",
                    "summary": "HR confirmed Jane drove for them 2021–2023.",
                    "key_points": ["Eligible for rehire", "No accidents"],
                },
                "transcript": {"status": "ready", "dialogue": "…"},
                "call_recording_url": "https://example.test/rec.mp3",
            },
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        payload = resp.json()[0]
        assert len(payload["calls"]) == 1
        call = payload["calls"][0]
        assert call["direction"] == "outbound"
        assert call["duration_seconds"] == 134
        assert call["summary"] == "HR confirmed Jane drove for them 2021–2023."
        assert call["key_points"] == ["Eligible for rehire", "No accidents"]
        assert call["has_recording"] is True

        events = _call_events(payload)
        assert len(events) == 1
        assert events[0]["title"] == "Called employer"
        # The summary stands in for the note a recruiter used to have to type.
        assert events[0]["description"] == (
            "HR confirmed Jane drove for them 2021–2023."
        )
        assert events[0]["call"]["call_sid"] == "CA-pev-1"

    @pytest.mark.asyncio
    async def test_dialled_number_matches_regardless_of_formatting(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The application says "555-111-2222"; the dialler stored E.164."""
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier, employer_phone="(555) 111-2222")
        await _make_call(db, carrier_id=carrier.id, phone="+15551112222")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert len(resp.json()[0]["calls"]) == 1

    @pytest.mark.asyncio
    async def test_call_without_summary_still_completes_the_log_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An entry is never blank while the summary is still catching up."""
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier)
        await _make_call(
            db,
            carrier_id=carrier.id,
            data={
                "status": "no-answer",
                "call_duration": None,
                "transcript": {"status": "processing"},
            },
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        events = _call_events(resp.json()[0])
        assert len(events) == 1
        assert events[0]["title"] == "Call not answered"
        assert events[0]["description"] is not None
        assert events[0]["call"]["summary"] is None

    @pytest.mark.asyncio
    async def test_inbound_call_from_employer_is_surfaced_as_incoming(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier)
        await _make_call(
            db,
            carrier_id=carrier.id,
            direction="inbound",
            data={"from": EMPLOYER_E164, "to": "+15559876543"},
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        events = _call_events(resp.json()[0])
        assert len(events) == 1
        assert events[0]["title"] == "Employer called"
        assert events[0]["call"]["phone_number"] == EMPLOYER_E164

    @pytest.mark.asyncio
    async def test_detail_endpoint_carries_the_same_calls(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        await _make_call(db, carrier_id=carrier.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert len(resp.json()["calls"]) == 1

    @pytest.mark.asyncio
    async def test_request_without_employer_phone_matches_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier, employer_phone=None)
        await _make_call(db, carrier_id=carrier.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.json()[0]["calls"] == []


class TestPevCallHistoryBoundaries:
    """The two rules that stop a phone number matching too much."""

    @pytest.mark.asyncio
    async def test_another_carriers_call_to_the_same_employer_is_not_shown(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        other = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier)
        # Same employer, same number — but the call belongs to the other tenant.
        await _make_call(db, carrier_id=other.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.json()[0]["calls"] == []

    @pytest.mark.asyncio
    async def test_call_placed_before_the_request_existed_is_not_shown(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(
            db, carrier, created_at=datetime.now(UTC) - timedelta(days=1)
        )
        await _make_call(
            db,
            carrier_id=carrier.id,
            created_at=datetime.now(UTC) - timedelta(days=30),
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.json()[0]["calls"] == []

    @pytest.mark.asyncio
    async def test_call_after_the_request_was_verified_is_not_shown(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(
            db,
            carrier,
            status=PevRequestStatus.completed,
            created_at=datetime.now(UTC) - timedelta(days=10),
            completed_at=datetime.now(UTC) - timedelta(days=5),
        )
        await _make_call(db, carrier_id=carrier.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.json()[0]["calls"] == []


class TestManualCallLogStillWorks:
    """The manual note is unchanged — the two kinds sit side by side."""

    @pytest.mark.asyncio
    async def test_manual_note_and_matched_call_both_appear(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        await _make_call(db, carrier_id=carrier.id)

        log_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}"
            f"/pev/{pev.id}/call-logs",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"phone_number": EMPLOYER_PHONE, "note": "Left a voicemail"},
        )
        assert log_resp.status_code == 200

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        events = resp.json()[0]["timeline_events"]
        assert {e["type"] for e in events} >= {"call_log", "call_history"}
        manual = next(e for e in events if e["type"] == "call_log")
        assert manual["description"] == "Left a voicemail"


class TestPevCallTranscriptHandling:
    """What a finished transcript sets in motion for a PEV call.

    Two things, and they are independent: the summary the log entry reads, and
    the verification bookkeeping — verdict, follow-up task, PEV completion —
    that an emailed reply has always had.
    """

    @pytest.mark.asyncio
    async def test_transcript_ready_on_a_pev_call_enqueues_the_summary(
        self,
        db: AsyncSession,
        admin_user: User,
    ):
        from src.services.pev_contact_history import handle_pev_call_transcript

        carrier = await _make_carrier(db, admin_user)
        await _make_pev(db, carrier)
        message = await _make_call(
            db,
            carrier_id=carrier.id,
            data={
                "transcript": {"status": "ready", "dialogue": "Yes, he worked here."}
            },
        )

        celery = MagicMock()
        with (
            patch("src.workers.celery_app.app", celery),
            molly_reads(),
        ):
            assert await handle_pev_call_transcript(db, message) is True

        celery.send_task.assert_called_once_with(
            "src.workers.tasks.uc_calls.process_call_summary",
            args=[{"CallSid": "CA-pev-1"}],
        )

    @pytest.mark.asyncio
    async def test_call_matching_no_pev_request_pays_nothing(
        self,
        db: AsyncSession,
        admin_user: User,
    ):
        from src.services.pev_contact_history import handle_pev_call_transcript

        carrier = await _make_carrier(db, admin_user)
        await _make_pev(db, carrier, employer_phone="555-999-0000")
        message = await _make_call(
            db,
            carrier_id=carrier.id,
            data={"transcript": {"status": "ready", "dialogue": "…"}},
        )

        celery = MagicMock()
        with patch("src.workers.celery_app.app", celery):
            assert await handle_pev_call_transcript(db, message) is False
        celery.send_task.assert_not_called()

        responses = (await db.exec(select(PevResponse))).all()
        assert responses == []

    @pytest.mark.asyncio
    async def test_existing_summary_is_not_regenerated(
        self,
        db: AsyncSession,
        admin_user: User,
    ):
        from src.services.pev_contact_history import handle_pev_call_transcript

        carrier = await _make_carrier(db, admin_user)
        await _make_pev(db, carrier)
        message = await _make_call(
            db,
            carrier_id=carrier.id,
            data={
                "transcript": {"status": "ready", "dialogue": "Yes, he worked here."},
                "summary": {"status": "ready", "summary": "Already done."},
            },
        )

        celery = MagicMock()
        with (
            patch("src.workers.celery_app.app", celery),
            molly_reads(),
        ):
            await handle_pev_call_transcript(db, message)
        celery.send_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_transcript_is_recorded_as_an_employer_response_with_a_task(
        self,
        db: AsyncSession,
        admin_user: User,
    ):
        """The call half of the email path: response row, verdict, task."""
        from src.services.pev_contact_history import handle_pev_call_transcript

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)
        message = await _make_call(
            db,
            carrier_id=carrier.id,
            data={
                "transcript": {
                    "status": "ready",
                    "dialogue": "Recruiter: dates? HR: 2021 to 2023, rehireable.",
                }
            },
        )

        with (
            patch("src.workers.celery_app.app", MagicMock()),
            molly_reads(),
        ):
            await handle_pev_call_transcript(db, message)

        response = (
            await db.exec(
                select(PevResponse).where(PevResponse.pev_request_id == pev.id)
            )
        ).one()
        assert response.channel == "call"
        assert response.uc_message_id == message.id
        assert response.provider_message_id == "CA-pev-1"
        # The transcript is the evidence, not the AI summary of it.
        assert "2021 to 2023" in response.body_text
        # The verdict and the task are the PEV's, not this message's.
        assert response.task_id is None
        await db.refresh(pev)
        assert pev.contact_verdict == "confirmed"
        assert pev.contact_recommend_complete is True
        assert pev.contact_task_id is not None

        task = await Task.find(db, pev.contact_task_id)
        # Linked exactly as the email path's task was — which is what makes
        # completing it complete the PEV, through the same unchanged hook.
        assert task.linked_entity_type == "pev_request"
        assert task.linked_entity_id == pev.id
        assert task.title == "PEV: Old Trucking Co"
        # One task for the PEV, whatever channel answered.
        assert len((await db.exec(select(Task))).all()) == 1

    @pytest.mark.asyncio
    async def test_redelivered_transcript_does_not_raise_a_second_task(
        self,
        db: AsyncSession,
        admin_user: User,
    ):
        from src.services.pev_contact_history import handle_pev_call_transcript

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)
        message = await _make_call(
            db,
            carrier_id=carrier.id,
            data={
                "transcript": {"status": "ready", "dialogue": "Yes, he worked here."}
            },
        )

        with (
            patch("src.workers.celery_app.app", MagicMock()),
            molly_reads(),
        ):
            await handle_pev_call_transcript(db, message)
            await handle_pev_call_transcript(db, message)

        responses = (
            await db.exec(
                select(PevResponse).where(PevResponse.pev_request_id == pev.id)
            )
        ).all()
        assert len(responses) == 1

    @pytest.mark.asyncio
    async def test_call_with_no_dialogue_records_nothing(
        self,
        db: AsyncSession,
        admin_user: User,
    ):
        """Voicemail and dead air verify nothing, so they raise no task."""
        from src.services.pev_contact_history import handle_pev_call_transcript

        carrier = await _make_carrier(db, admin_user)
        await _make_pev(db, carrier)
        message = await _make_call(
            db,
            carrier_id=carrier.id,
            data={"transcript": {"status": "ready", "dialogue": "   "}},
        )

        with patch("src.workers.celery_app.app", MagicMock()):
            await handle_pev_call_transcript(db, message)

        assert (await db.exec(select(PevResponse))).all() == []


class TestVerifiedCallOnThePevLog:
    """The recorded verdict and task reach the page the recruiter reads."""

    @pytest.mark.asyncio
    async def test_call_event_carries_the_verdict_and_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        message = await _make_call(db, carrier_id=carrier.id)
        response = await _record_verification(db, pev, message, admin_user)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        payload = resp.json()[0]
        events = _call_events(payload)
        assert len(events) == 1
        assert events[0]["call"]["response_id"] == response.id

        # The verdict and the task belong to the PEV, not to the entry.
        summary = payload["verification_summary"]
        assert summary["verdict"] == "confirmed"
        assert summary["recommend_complete"] is True
        assert summary["task_status"] == "todo"
        assert summary["task_id"] is not None
        assert "Mark this PEV verified" in summary["suggested_actions"]

        # And it is not also rendered as an email reply.
        assert [
            e for e in payload["timeline_events"] if e["type"] == "email_reply"
        ] == []

    @pytest.mark.asyncio
    async def test_completing_the_task_completes_the_pev(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The same hook the email reply's task goes through."""
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        message = await _make_call(db, carrier_id=carrier.id)
        await _record_verification(db, pev, message, admin_user)
        await db.refresh(pev)

        done = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{pev.contact_task_id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert done.status_code == 200

        await db.refresh(pev)
        assert pev.status == PevRequestStatus.completed
        assert pev.completed_at is not None

    @pytest.mark.asyncio
    async def test_verified_call_survives_an_edited_employer_phone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The live match is on a field a recruiter can retype; the record is not."""
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        message = await _make_call(db, carrier_id=carrier.id)
        await _record_verification(db, pev, message, admin_user)

        entry = await EmploymentHistory.find(db, pev.employment_history_id)
        entry.employer_phone = "555-777-8888"
        await entry.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        payload = resp.json()[0]
        assert len(_call_events(payload)) == 1
        assert payload["verification_summary"]["verdict"] == "confirmed"


class TestPevReportIncludesMatchedCalls:
    """The DOT log is the reason the match is worth making."""

    @pytest.mark.asyncio
    async def test_matched_call_becomes_a_phone_row_in_the_pdf(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier)
        await _make_call(
            db,
            carrier_id=carrier.id,
            data={
                "summary": {
                    "status": "ready",
                    "summary": "HR confirmed the dates of employment.",
                },
                "transcript": {"status": "ready", "dialogue": "…"},
                "call_recording_url": "https://example.test/rec.mp3",
            },
        )

        s3 = MagicMock()
        s3.upload_file.return_value = True
        s3.get_presigned_download_url.return_value = "https://s3.example.com/r.pdf"

        with (
            patch("fleetmule_core.integrations.s3.get_s3_service", return_value=s3),
            patch("fleetmule_core.services.docs.pdf.pdf_service") as pdf,
        ):
            pdf.generate_pev_log_report_pdf.return_value = b"fake-pdf"
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/report",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        kwargs = pdf.generate_pev_log_report_pdf.call_args.kwargs
        attempts = kwargs["pev_requests"][0]["attempts"]
        assert len(attempts) == 1
        assert attempts[0]["method"] == "phone_call"
        assert attempts[0]["phone_number"] == EMPLOYER_E164
        # Duration is folded into the note: the report has no column for it.
        assert attempts[0]["note"] == (
            "Called employer (2:14) — HR confirmed the dates of employment."
        )


async def _make_sms(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    body: str,
    inbound: bool = True,
    conversation: UcConversation | None = None,
    contact: UcContact | None = None,
    phone: str = EMPLOYER_E164,
) -> UcMessage:
    """Persist an SMS the way the inbound/outbound pipeline would."""
    if conversation is None:
        contact = UcContact(
            name="Old Trucking Co HR",
            phone_number=phone,
            carrier_id=carrier_id,
            is_guest=True,
        )
        await contact.save(db)
        inbox = UcInbox(name="Platform SMS", type=UcInboxType.primary, carrier_id=None)
        await inbox.save(db)
        existing = (await db.exec(select(UcConversation))).all()
        conversation = UcConversation(
            inbox_id=inbox.id,
            contact_id=contact.id,
            carrier_id=carrier_id,
            status="open",
            display_id=max((c.display_id for c in existing), default=0) + 1,
        )
        await conversation.save(db)

    message = UcMessage(
        conversation_id=conversation.id,
        inbox_id=conversation.inbox_id,
        carrier_id=carrier_id,
        contact_id=conversation.contact_id,
        content=body,
        message_type=MessageType.incoming if inbound else MessageType.outgoing,
        content_type=ContentType.text,
        channel_type=ChannelType.sms,
        status=MessageStatus.delivered,
    )
    await message.save(db)
    return message


def _sms_events(payload: dict) -> list[dict]:
    return [e for e in payload["timeline_events"] if e["type"] == "sms_thread"]


class TestPevSmsVerification:
    """A text exchange is one answer, however many messages it takes."""

    @pytest.mark.asyncio
    async def test_inbound_text_raises_one_response_and_task(
        self, db: AsyncSession, admin_user: User
    ):
        from src.services.pev_contact_history import handle_pev_sms

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)
        message = await _make_sms(db, carrier_id=carrier.id, body="Yes, 2021 to 2023.")

        with molly_reads():
            assert await handle_pev_sms(db, message) is True

        response = (
            await db.exec(
                select(PevResponse).where(PevResponse.pev_request_id == pev.id)
            )
        ).one()
        assert response.channel == "sms"
        assert response.uc_conversation_id == message.conversation_id
        # The verdict and the task are the PEV's.
        assert response.task_id is None
        await db.refresh(pev)
        assert pev.contact_verdict == "confirmed"
        assert pev.contact_task_id is not None

        task = await Task.find(db, pev.contact_task_id)
        assert task.linked_entity_type == "pev_request"
        assert task.linked_entity_id == pev.id
        assert task.title == "PEV: Old Trucking Co"

    @pytest.mark.asyncio
    async def test_a_three_text_answer_is_one_task_not_three(
        self, db: AsyncSession, admin_user: User
    ):
        """The whole reason SMS is keyed on the conversation."""
        from src.services.pev_contact_history import handle_pev_sms

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)

        first = await _make_sms(db, carrier_id=carrier.id, body="yes he worked here")
        conversation = await UcConversation.find(db, first.conversation_id)
        second = await _make_sms(
            db, carrier_id=carrier.id, body="2021 to 2023", conversation=conversation
        )
        third = await _make_sms(
            db, carrier_id=carrier.id, body="rehireable", conversation=conversation
        )

        with molly_reads():
            for m in (first, second, third):
                await handle_pev_sms(db, m)

        responses = (
            await db.exec(
                select(PevResponse).where(PevResponse.pev_request_id == pev.id)
            )
        ).all()
        assert len(responses) == 1
        tasks = (await db.exec(select(Task))).all()
        assert len(tasks) == 1
        # The row holds the whole exchange, which is what the verdict was
        # formed from — not just the newest text.
        assert "yes he worked here" in responses[0].body_text
        assert "rehireable" in responses[0].body_text

    @pytest.mark.asyncio
    async def test_outbound_text_alone_records_nothing(
        self, db: AsyncSession, admin_user: User
    ):
        """The recruiter talking is not the employer answering."""
        from src.services.pev_contact_history import handle_pev_sms

        carrier = await _make_carrier(db, admin_user)
        await _make_pev(db, carrier)
        message = await _make_sms(
            db, carrier_id=carrier.id, body="Hi, calling about a PEV", inbound=False
        )

        with molly_reads():
            assert await handle_pev_sms(db, message) is False
        assert (await db.exec(select(PevResponse))).all() == []

    @pytest.mark.asyncio
    async def test_exchange_appears_on_the_pev_log_with_verdict_and_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from src.services.pev_contact_history import handle_pev_sms

        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier)
        outbound = await _make_sms(
            db, carrier_id=carrier.id, body="Did Jane work for you?", inbound=False
        )
        conversation = await UcConversation.find(db, outbound.conversation_id)
        inbound = await _make_sms(
            db,
            carrier_id=carrier.id,
            body="Yes, 2021 to 2023.",
            conversation=conversation,
        )

        with molly_reads():
            await handle_pev_sms(db, inbound)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        payload = resp.json()[0]
        events = _sms_events(payload)
        assert len(events) == 1
        assert events[0]["title"] == "Employer replied by text"
        summary = payload["verification_summary"]
        assert summary["verdict"] == "confirmed"
        assert summary["task_id"] is not None
        # Both messages, attributed, so the dialog can show the exchange.
        assert events[0]["sms"]["message_count"] == 2
        assert events[0]["sms"]["inbound_count"] == 1
        assert events[0]["sms"]["last_preview"] == "Yes, 2021 to 2023."
        # And not duplicated as an email reply.
        assert [
            e for e in payload["timeline_events"] if e["type"] == "email_reply"
        ] == []

    @pytest.mark.asyncio
    async def test_completing_the_text_task_completes_the_pev(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from src.services.pev_contact_history import handle_pev_sms

        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        message = await _make_sms(db, carrier_id=carrier.id, body="Yes, 2021 to 2023.")
        with molly_reads():
            await handle_pev_sms(db, message)
        await db.refresh(pev)

        done = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{pev.contact_task_id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert done.status_code == 200

        await db.refresh(pev)
        assert pev.status == PevRequestStatus.completed


class TestPevEmployerPhoneOverride:
    """The PEV keeps its own number, and it is what gets matched."""

    @pytest.mark.asyncio
    async def test_patch_sets_the_pev_phone_without_touching_the_application(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_phone": "555-444-3333"},
        )
        assert resp.status_code == 200
        assert resp.json()["employer_phone"] == "555-444-3333"

        entry = await EmploymentHistory.find(db, pev.employment_history_id)
        assert entry.employer_phone == EMPLOYER_PHONE

    @pytest.mark.asyncio
    async def test_the_overridden_number_is_what_matches_contact(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Dialled number and matched number are one field, or the log lies."""
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        pev.employer_phone = "555-444-3333"
        await pev.save(db)
        await _make_call(db, carrier_id=carrier.id, phone="+15554443333")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        payload = resp.json()[0]
        assert payload["employer_phone"] == "555-444-3333"
        assert len(_call_events(payload)) == 1

    @pytest.mark.asyncio
    async def test_clearing_it_restores_the_application_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        pev.employer_phone = "555-444-3333"
        await pev.save(db)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_phone": ""},
        )
        assert resp.status_code == 200
        assert resp.json()["employer_phone"] == EMPLOYER_PHONE


class TestNoResponseSummary:
    """The state most PEVs are in — and it costs no model call."""

    @pytest.mark.asyncio
    async def test_sends_with_no_reply_are_summarised_without_the_model(
        self, db: AsyncSession, admin_user: User
    ):
        from fleetmule_core.models.pev import PevAttempt, PevAttemptMethod

        from src.services.pev_contact_history import refresh_pev_summary

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)
        for i in range(3):
            await PevAttempt(
                pev_request_id=pev.id,
                email_sent_to="hr@oldtrucking.example.com",
                method=PevAttemptMethod.auto,
                sent_at=datetime.now(UTC) - timedelta(days=3 - i),
                success=True,
            ).save(db)

        model = AsyncMock()
        with patch(
            "fleetmule_core.services.pev_contact_analysis.analyse_contact_history",
            model,
        ):
            await refresh_pev_summary(db, pev.id)

        model.assert_not_called()
        await db.refresh(pev)
        assert pev.contact_verdict == "no_response"
        assert "3 verification requests" in pev.contact_summary
        assert "has not responded" in pev.contact_summary
        assert pev.contact_recommend_complete is False
        assert pev.contact_suggested_actions

    @pytest.mark.asyncio
    async def test_unanswered_call_says_so(self, db: AsyncSession, admin_user: User):
        """A call nobody picked up leaves no transcript — the summary still says it."""
        from src.services.pev_contact_history import refresh_pev_summary

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)
        await _make_call(
            db,
            carrier_id=carrier.id,
            data={"status": "no-answer", "call_duration": None},
        )

        model = AsyncMock()
        with patch(
            "fleetmule_core.services.pev_contact_analysis.analyse_contact_history",
            model,
        ):
            await refresh_pev_summary(db, pev.id)

        model.assert_not_called()
        await db.refresh(pev)
        assert pev.contact_verdict == "no_response"
        assert "Placed 1 call" in pev.contact_summary
        assert "no answer" in pev.contact_summary

    @pytest.mark.asyncio
    async def test_an_unchanged_history_is_not_re_analysed(
        self, db: AsyncSession, admin_user: User
    ):
        """The digest is what stops every webhook paying for the same paragraph."""
        from src.services.pev_contact_history import refresh_pev_summary

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)
        message = await _make_call(db, carrier_id=carrier.id)
        await _record_verification(db, pev, message, admin_user)

        model = AsyncMock()
        with patch(
            "fleetmule_core.services.pev_contact_analysis.analyse_contact_history",
            model,
        ):
            await refresh_pev_summary(db, pev.id)
            await refresh_pev_summary(db, pev.id)

        model.assert_not_called()

    @pytest.mark.asyncio
    async def test_summary_reaches_the_pev_tab(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from fleetmule_core.models.pev import PevAttempt, PevAttemptMethod

        from src.services.pev_contact_history import refresh_pev_summary

        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        await PevAttempt(
            pev_request_id=pev.id,
            email_sent_to="hr@oldtrucking.example.com",
            method=PevAttemptMethod.manual,
            sent_at=datetime.now(UTC),
            success=True,
        ).save(db)
        await refresh_pev_summary(db, pev.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        summary = resp.json()[0]["verification_summary"]
        assert summary["verdict"] == "no_response"
        assert "has not responded" in summary["summary"]
        assert summary["suggested_actions"]
        # No task yet: nothing has come back and the retry ladder is not spent,
        # so there is nothing for a person to decide.
        assert summary["task_id"] is None
        assert summary["contact_count"] >= 1


OFF_RECORD_E164 = "+15557770000"


class TestConversationLink:
    """A thread opened from the PEV screen is tied to it by statement.

    The link survives the employer's number being edited and ignores the
    request's window, but never the carrier: only the carrier's own
    conversation can be linked, and only the carrier's own messages in it are
    read. The shared platform inbox is refused. Its threads carry no carrier
    and one is reused per employer contact by every carrier's admins, so a link
    to one would show one carrier's verification to another.
    """

    def _url(self, carrier, driver, pev) -> str:
        return (
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}"
            f"/pev/{pev.id}/conversations"
        )

    @pytest.mark.asyncio
    async def test_a_call_off_the_employer_number_is_invisible_without_a_link(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """What the link adds: the phone match alone cannot find this call."""
        carrier = await _make_carrier(db, admin_user)
        driver, _pev = await _make_pev(db, carrier)
        await _make_call(db, carrier_id=carrier.id, phone=OFF_RECORD_E164)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert _call_events(resp.json()[0]) == []

    @pytest.mark.asyncio
    async def test_linking_the_conversation_surfaces_the_call(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        message = await _make_call(db, carrier_id=carrier.id, phone=OFF_RECORD_E164)

        link = await client.post(
            self._url(carrier, driver, pev),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"conversation_id": message.conversation_id},
        )
        assert link.status_code == 200
        assert link.json()["uc_conversation_id"] == message.conversation_id

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        events = _call_events(resp.json()[0])
        assert len(events) == 1
        assert events[0]["call"]["conversation_id"] == message.conversation_id

    @pytest.mark.asyncio
    async def test_linking_is_idempotent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        message = await _make_call(db, carrier_id=carrier.id, phone=OFF_RECORD_E164)
        url = self._url(carrier, driver, pev)
        headers = {"Authorization": f"Bearer {admin_token}"}

        first = await client.post(
            url, headers=headers, json={"conversation_id": message.conversation_id}
        )
        second = await client.post(
            url, headers=headers, json={"conversation_id": message.conversation_id}
        )
        assert first.status_code == second.status_code == 200
        assert first.json()["id"] == second.json()["id"]

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers=headers,
        )
        # One entry, not two.
        assert len(_call_events(resp.json()[0])) == 1

    @pytest.mark.asyncio
    async def test_an_inbound_text_on_a_linked_thread_verifies_the_pev(
        self, db: AsyncSession, admin_user: User
    ):
        """The write path honours the link too, not just the read path."""
        from fleetmule_core.services.pev_service import pev_service

        from src.services.pev_contact_history import handle_pev_sms

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)
        message = await _make_sms(
            db, carrier_id=carrier.id, body="Yes, 2021 to 2023.", phone=OFF_RECORD_E164
        )
        await pev_service.link_conversation(db, pev.id, message.conversation_id)

        with molly_reads():
            assert await handle_pev_sms(db, message) is True

        response = (
            await db.exec(
                select(PevResponse).where(PevResponse.pev_request_id == pev.id)
            )
        ).one()
        assert response.channel == "sms"
        await db.refresh(pev)
        assert pev.contact_verdict == "confirmed"
        assert pev.contact_task_id is not None

    @pytest.mark.asyncio
    async def test_a_platform_inbox_conversation_cannot_be_linked(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Any carrier could otherwise claim a platform thread by guessing its id."""
        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        message = await _make_call(db, carrier_id=None)

        resp = await client.post(
            self._url(carrier, driver, pev),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"conversation_id": message.conversation_id},
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_another_carriers_conversation_cannot_be_linked(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        other = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        message = await _make_call(db, carrier_id=other.id)

        resp = await client.post(
            self._url(carrier, driver, pev),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"conversation_id": message.conversation_id},
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    @pytest.mark.parametrize("owner", ["platform", "other carrier"])
    async def test_a_link_row_never_reads_messages_outside_the_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        owner: str,
    ):
        """The read side holds on its own, whatever a link row says.

        The row is written directly, as one made before the route checked the
        carrier would have been.
        """
        from fleetmule_core.models.pev import PevConversationLink

        carrier = await _make_carrier(db, admin_user)
        driver, pev = await _make_pev(db, carrier)
        carrier_id = (
            None if owner == "platform" else (await _make_carrier(db, admin_user)).id
        )
        call = await _make_call(db, carrier_id=carrier_id)
        text = await _make_sms(db, carrier_id=carrier_id, body="Yes, 2021 to 2023.")
        for conversation_id in (call.conversation_id, text.conversation_id):
            await PevConversationLink(
                pev_request_id=pev.id, uc_conversation_id=conversation_id
            ).save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        payload = resp.json()[0]
        assert _call_events(payload) == []
        assert _sms_events(payload) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("owner", ["platform", "other carrier"])
    async def test_a_text_outside_the_carrier_is_never_recorded_as_its_answer(
        self, db: AsyncSession, admin_user: User, owner: str
    ):
        from fleetmule_core.models.pev import PevConversationLink

        from src.services.pev_contact_history import handle_pev_sms

        carrier = await _make_carrier(db, admin_user)
        _driver, pev = await _make_pev(db, carrier)
        carrier_id = (
            None if owner == "platform" else (await _make_carrier(db, admin_user)).id
        )
        message = await _make_sms(db, carrier_id=carrier_id, body="Yes, 2021 to 2023.")
        await PevConversationLink(
            pev_request_id=pev.id, uc_conversation_id=message.conversation_id
        ).save(db)

        with molly_reads():
            assert await handle_pev_sms(db, message) is False

        responses = await db.exec(
            select(PevResponse).where(PevResponse.pev_request_id == pev.id)
        )
        assert responses.all() == []
