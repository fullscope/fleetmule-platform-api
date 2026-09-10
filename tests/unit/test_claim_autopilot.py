"""Tests for the claim autopilot — PRD §9, end to end.

Runs against the real service with the LLM already out of the picture: the
classifier's verdict is written straight into a ``MessageClassification`` row,
which is exactly what ``process_claim_message`` consumes. So these exercise the
whole materialize → continue → task → escalate → prepare-resolution path without
a model call.

The escalation fan-out is patched, since it reaches the notification service and
this module's job is deciding *whether* to escalate, not delivering it.
"""

from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.autopilot import (
    AutopilotActionEvent,
    AutopilotActionStatus,
    AutopilotActionType,
    AutopilotActor,
    ClaimThreadLink,
    MessageCategory,
    MessageClassification,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimEventType,
    ClaimLiability,
    ClaimStage,
    Incident,
    IncidentAdjuster,
    IncidentClaim,
    IncidentOtherParticipant,
    IncidentSeverity,
    IncidentTimezone,
    IncidentVehicle,
    IncidentVehicleRole,
    MatterType,
    VehicleCondition,
)
from fleetmule_core.models.task import Task, TaskCreatedSource, TaskStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services.autopilot import config_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.autopilot import claim_autopilot
from src.settings.settings import get_settings

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _pilot_allowlist(monkeypatch):
    """A fresh, empty pilot allowlist per test; ``_carrier`` opts a carrier in.

    Replaced rather than mutated because the set is a live object on a cached
    settings instance — a carrier added by one test would otherwise still be
    listed in the next.

    The live list is replaced too, even though nothing here adds to it: the
    sweep's shadow test asserts a carrier is *absent* from it, and reading the
    process-wide object would make that assertion depend on what the rest of
    the suite did to it.
    """
    monkeypatch.setattr(get_settings(), "AUTOPILOT_CARRIER_ALLOWLIST", set())
    monkeypatch.setattr(get_settings(), "AUTOPILOT_LIVE_CARRIERS", set())


# ──────────────────────────────────────────────
# Fixtures / helpers
# ──────────────────────────────────────────────


async def _carrier(
    db: AsyncSession, usdot: str = "8880001", *, autopilot: bool = True
) -> Client:
    carrier = Client(name="Acme Freight", usdot_number=usdot)
    await carrier.save(db)
    if autopilot:
        # The switches ship off, so anything that reads the policy back out of
        # the database — the SLA sweep, chiefly — needs the carrier opted in.
        # The sweep also filters on the pilot allowlist, which is ops's half of
        # the same decision, so an opted-in carrier needs both.
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        await config_service.upsert(
            db, carrier.id, {"enabled": True, "claim_autopilot_enabled": True}
        )
    return carrier


async def _conversation(db: AsyncSession, carrier: Client) -> UcConversation:
    inbox = UcInbox(carrier_id=carrier.id, name="claims@", channel_type="email")
    await inbox.save(db)
    contact = UcContact(
        carrier_id=carrier.id, name="Gale Adjusting", email="claims@gale.example"
    )
    await contact.save(db)
    conversation = UcConversation(
        carrier_id=carrier.id,
        inbox_id=inbox.id,
        contact_id=contact.id,
        display_id=1,
    )
    await conversation.save(db)
    return conversation


async def _message(
    db: AsyncSession,
    carrier: Client,
    conversation: UcConversation,
    content: str = "Claim notice attached.",
    *,
    channel_type: str = "email",
    content_type: str = "text",
    content_attributes: dict | None = None,
) -> UcMessage:
    message = UcMessage(
        carrier_id=carrier.id,
        conversation_id=conversation.id,
        inbox_id=conversation.inbox_id,
        contact_id=conversation.contact_id,
        message_type="incoming",
        channel_type=channel_type,
        content_type=content_type,
        content_attributes=content_attributes,
        content=content,
        sender_name="Gale Adjusting",
        sender_email="claims@gale.example",
    )
    await message.save(db)
    return message


async def _classification(
    db: AsyncSession,
    carrier: Client,
    conversation: UcConversation,
    message: UcMessage,
    *,
    subtype: str = "new-claim-notice",
    fields: dict | None = None,
    confidence: float = 0.95,
    category: MessageCategory = MessageCategory.claims,
) -> MessageClassification:
    row = MessageClassification(
        carrier_id=carrier.id,
        message_id=message.id,
        conversation_id=conversation.id,
        category=category,
        subtype=subtype,
        confidence=confidence,
        extracted_fields=fields or {},
        model_version="test",
        above_confidence_floor=True,
    )
    await row.save(db)
    return row


def _policy(carrier_id: int, **overrides) -> AutopilotPolicy:
    """A carrier that has opted in — the switches default off, so say so."""
    return AutopilotPolicy(
        carrier_id=carrier_id,
        **{"enabled": True, "claim_autopilot_enabled": True, **overrides},
    )


def _in_days(days: int) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


async def _run(db, carrier, conversation, message, classification, policy=None):
    """Call the autopilot with the escalation fan-out stubbed out."""
    with patch(
        "src.services.autopilot.claim_autopilot.escalate_claim_deadline",
        new=AsyncMock(return_value=1),
    ) as escalate:
        result = await claim_autopilot.process_claim_message(
            db,
            carrier_id=carrier.id,
            message=message,
            conversation=conversation,
            classification=classification,
            policy=policy or _policy(carrier.id),
        )
    return result, escalate


# ──────────────────────────────────────────────
# §9.4 — materialize
# ──────────────────────────────────────────────


class TestMaterializeNewClaim:
    async def test_opens_incident_claim_event_and_thread_binding(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "CLM-2026-00481",
                "claimant": "Rivera Trucking",
                "incident_date": "2026-07-04",
                "response_deadline": _in_days(20),
                "amount": 48000,
                "matter_type": "auto_liability",
                "summary": "Third-party property damage claim.",
            },
        )

        result, _escalate = await _run(
            db, carrier, conversation, message, classification
        )

        assert result.created_incident is True
        assert result.created_claim is True
        assert result.matched_by == "created"

        claim = await IncidentClaim.find(db, result.claim_id)
        # Stored as the insurer wrote it — matching runs off the normalized
        # token on the thread link, so display never has to be mangled.
        assert claim.claim_number == "CLM-2026-00481"
        assert claim.matter_type is MatterType.auto_liability
        assert claim.stage is ClaimStage.intake
        # The matter type's suggested workflow is seeded, not left empty.
        assert len(claim.stage_plan) > 0
        assert claim.current_step_id is not None

        incident = await Incident.find(db, claim.incident_id)
        assert incident.client_id == carrier.id
        assert incident.incident_number.startswith("INC-")
        assert incident.created_by_id is None  # AI-authored

        events = (
            await db.exec(select(ClaimEvent).where(ClaimEvent.claim_id == claim.id))
        ).all()
        assert len(list(events)) == 1
        assert "Claim notice received" in list(events)[0].body

        links = list(
            (
                await db.exec(
                    select(ClaimThreadLink).where(ClaimThreadLink.claim_id == claim.id)
                )
            ).all()
        )
        assert [link.conversation_id for link in links] == [conversation.id]
        # The link holds the normalized key — that is the matching index.
        assert links[0].claim_number_normalized == "CLM202600481"

    async def test_captures_the_adjuster_when_named(self, db: AsyncSession):
        carrier = await _carrier(db, "8880002")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "A-1",
                "adjuster_name": "Dana Fields",
                "adjuster_email": "dana@gale.example",
                "insurer": "Gale Mutual",
                "response_deadline": _in_days(20),
            },
        )
        result, _e = await _run(db, carrier, conversation, message, classification)

        adjusters = (
            await db.exec(
                select(IncidentAdjuster).where(
                    IncidentAdjuster.incident_id == result.incident_id
                )
            )
        ).all()
        assert [a.name for a in adjusters] == ["Dana Fields"]
        assert list(adjusters)[0].company == "Gale Mutual"

    async def test_links_the_driver_when_the_name_resolves_exactly(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8880003")
        driver = Driver(client_id=carrier.id, first_name="Marcus", last_name="Webb")
        await driver.save(db)
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "A-2",
                "driver_name": "Marcus Webb",
                "response_deadline": _in_days(20),
            },
        )
        result, _e = await _run(db, carrier, conversation, message, classification)

        incident = await Incident.find(db, result.incident_id)
        assert incident.driver_id == driver.id

    async def test_leaves_the_driver_unlinked_when_ambiguous(self, db: AsyncSession):
        # Linking a claim to the wrong driver puts an incident on an innocent
        # person's record — "no link" must always be the safer failure.
        carrier = await _carrier(db, "8880004")
        for _ in range(2):
            await Driver(
                client_id=carrier.id, first_name="Marcus", last_name="Webb"
            ).save(db)
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "A-3",
                "driver_name": "Marcus Webb",
                "response_deadline": _in_days(20),
            },
        )
        result, _e = await _run(db, carrier, conversation, message, classification)

        incident = await Incident.find(db, result.incident_id)
        assert incident.driver_id is None

    async def test_claims_chatter_does_not_open_a_matter(self, db: AsyncSession):
        # No claim number, no deadline, no amount, not an intake subtype: this
        # is a question about claims, not a notice.
        carrier = await _carrier(db, "8880005")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation, "How do I file a claim?")
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="claim-status-update",
            fields={"summary": "General question about the claims process."},
        )
        result, _e = await _run(db, carrier, conversation, message, classification)

        assert result.created_claim is False
        assert result.claim_id is None
        assert (await db.exec(select(IncidentClaim))).first() is None

    async def test_a_notice_with_no_deadline_still_gets_one(self, db: AsyncSession):
        # An untracked deadline is the exact failure this workflow exists to
        # prevent, so a provisional date beats no date.
        carrier = await _carrier(db, "8880006")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db, carrier, conversation, message, fields={"claim_number": "A-4"}
        )
        result, _e = await _run(db, carrier, conversation, message, classification)

        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim.response_deadline is not None
        assert result.task_created is True


class TestOpeningAClaimIsAnnounced:
    """A claim Molly opens must not land silently.

    The response task is created unassigned and carries no notification of its
    own, and the deadline escalation only speaks once the deadline is close — so
    without this a claim opened three weeks out is invisible until the sweep
    drags it into the escalation window.
    """

    async def test_opening_a_claim_notifies(self, db: AsyncSession):
        carrier = await _carrier(db, "8880031")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "CLM-2026-991",
                "claimant": "R. Okonkwo",
                "response_deadline": _in_days(21),
            },
        )

        with patch(
            "src.services.autopilot.claim_autopilot.notify_claim_created",
            new=AsyncMock(return_value=2),
        ) as notify:
            result, _e = await _run(db, carrier, conversation, message, classification)

        notify.assert_awaited_once()
        kwargs = notify.await_args.kwargs
        assert kwargs["carrier_id"] == carrier.id
        assert kwargs["claim"].id == result.claim_id
        assert kwargs["claimant"] == "R. Okonkwo"
        # The notice stated a deadline, so nothing is being guessed at.
        assert kwargs["deadline_assumed"] is False
        assert result.notified == 2

    async def test_an_assumed_deadline_is_flagged_to_the_reader(self, db: AsyncSession):
        # The assumed date is the one field on a Molly-opened claim that is a
        # guess, and the whole SLA machinery then runs on it — so the person
        # reading the notification has to be told.
        carrier = await _carrier(db, "8880032")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db, carrier, conversation, message, fields={"claim_number": "CLM-NO-DATE"}
        )

        with patch(
            "src.services.autopilot.claim_autopilot.notify_claim_created",
            new=AsyncMock(return_value=1),
        ) as notify:
            await _run(db, carrier, conversation, message, classification)

        assert notify.await_args.kwargs["deadline_assumed"] is True

    async def test_a_follow_up_on_an_open_claim_does_not_notify_again(
        self, db: AsyncSession
    ):
        # Intake only. A reply appends to a timeline somebody is already
        # watching, and re-announcing every follow-up is how a useful
        # notification becomes one people mute.
        carrier = await _carrier(db, "8880033")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c1 = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-88", "response_deadline": _in_days(20)},
        )
        second = await _message(db, carrier, conversation, "Adjuster assigned.")
        c2 = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={"claim_number": "CLM-88"},
        )

        with patch(
            "src.services.autopilot.claim_autopilot.notify_claim_created",
            new=AsyncMock(return_value=1),
        ) as notify:
            await _run(db, carrier, conversation, first, c1)
            second_result, _e = await _run(db, carrier, conversation, second, c2)

        assert notify.await_count == 1
        assert second_result.notified == 0

    async def test_claims_chatter_that_opens_nothing_notifies_nobody(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8880034")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation, "Who handles claims?")
        classification = await _classification(
            db, carrier, conversation, message, subtype="claim-status-update"
        )

        with patch(
            "src.services.autopilot.claim_autopilot.notify_claim_created",
            new=AsyncMock(return_value=1),
        ) as notify:
            result, _e = await _run(db, carrier, conversation, message, classification)

        notify.assert_not_awaited()
        assert result.claim_id is None
        assert result.notified == 0

    async def test_a_delivery_failure_does_not_cost_the_claim(self, db: AsyncSession):
        # The claim, its timeline entry and its task are worth more than the
        # announcement — a notification service that is down must not roll back
        # the work that produced it.
        carrier = await _carrier(db, "8880035")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-BOOM", "response_deadline": _in_days(20)},
        )

        with patch(
            "src.services.autopilot.escalation.notification_service."
            "notify_client_users_rbac",
            new=AsyncMock(side_effect=RuntimeError("notification service down")),
        ):
            result, _e = await _run(db, carrier, conversation, message, classification)

        assert result.created_claim is True
        assert result.notified == 0
        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim is not None


# ──────────────────────────────────────────────
# §9.7 — thread continuity
# ──────────────────────────────────────────────


class TestThreadContinuity:
    async def test_reply_on_the_same_conversation_appends(self, db: AsyncSession):
        carrier = await _carrier(db, "8880010")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c1 = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-77", "response_deadline": _in_days(20)},
        )
        first_result, _e = await _run(db, carrier, conversation, first, c1)

        second = await _message(db, carrier, conversation, "Adjuster assigned.")
        c2 = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={"summary": "Adjuster assigned to the file."},
        )
        second_result, _e = await _run(db, carrier, conversation, second, c2)

        assert second_result.created_claim is False
        assert second_result.matched_by == "conversation"
        assert second_result.claim_id == first_result.claim_id
        # One claim, two timeline entries — not two claims.
        assert len(list((await db.exec(select(IncidentClaim))).all())) == 1
        events = (
            await db.exec(
                select(ClaimEvent).where(ClaimEvent.claim_id == first_result.claim_id)
            )
        ).all()
        assert len(list(events)) == 2

    async def test_matches_by_claim_number_on_a_new_conversation(
        self, db: AsyncSession
    ):
        # A claim that starts by email and continues by SMS is one claim.
        carrier = await _carrier(db, "8880011")
        conv_a = await _conversation(db, carrier)
        msg_a = await _message(db, carrier, conv_a)
        c_a = await _classification(
            db,
            carrier,
            conv_a,
            msg_a,
            fields={"claim_number": "CLM-2026-0099", "response_deadline": _in_days(20)},
        )
        first, _e = await _run(db, carrier, conv_a, msg_a, c_a)

        conv_b = await _conversation(db, carrier)
        msg_b = await _message(db, carrier, conv_b, "Re: claim clm 2026 0099")
        c_b = await _classification(
            db,
            carrier,
            conv_b,
            msg_b,
            subtype="claim-status-update",
            # Reformatted number — normalization must still match it.
            fields={"claim_number": "clm 2026 0099"},
        )
        second, _e = await _run(db, carrier, conv_b, msg_b, c_b)

        assert second.matched_by == "claim_number"
        assert second.claim_id == first.claim_id
        # The second conversation is now bound too, so the *next* message on it
        # resolves without needing the number at all.
        links = (
            await db.exec(
                select(ClaimThreadLink).where(
                    ClaimThreadLink.claim_id == first.claim_id
                )
            )
        ).all()
        assert {link.conversation_id for link in links} == {conv_a.id, conv_b.id}

    async def test_an_earlier_deadline_wins_but_a_later_one_does_not(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8880012")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c1 = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-88", "response_deadline": _in_days(20)},
        )
        result, _e = await _run(db, carrier, conversation, first, c1)

        # A follow-up that tightens the deadline moves it.
        second = await _message(db, carrier, conversation, "Please respond sooner.")
        c2 = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={"response_deadline": _in_days(5)},
        )
        await _run(db, carrier, conversation, second, c2)
        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim.response_deadline.date() == date.today() + timedelta(days=5)

        # A later one does not — acting on the later of two stated dates is how
        # a deadline gets missed.
        third = await _message(db, carrier, conversation, "Extension discussion.")
        c3 = await _classification(
            db,
            carrier,
            conversation,
            third,
            subtype="claim-status-update",
            fields={"response_deadline": _in_days(40)},
        )
        await _run(db, carrier, conversation, third, c3)
        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim.response_deadline.date() == date.today() + timedelta(days=5)

    async def test_backfills_a_claim_number_that_arrives_later(self, db: AsyncSession):
        carrier = await _carrier(db, "8880013")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c1 = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"response_deadline": _in_days(20), "amount": 1000},
        )
        result, _e = await _run(db, carrier, conversation, first, c1)
        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim.claim_number is None

        second = await _message(db, carrier, conversation, "Our file is CLM-99.")
        c2 = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={"claim_number": "CLM-99"},
        )
        await _run(db, carrier, conversation, second, c2)
        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim.claim_number == "CLM-99"


# ──────────────────────────────────────────────
# §9.5 / §9.6 — task and escalation
# ──────────────────────────────────────────────


class TestResponseTaskAndEscalation:
    async def test_task_is_due_business_days_before_the_deadline(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8880020")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        deadline = date.today() + timedelta(days=30)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "CLM-100",
                "response_deadline": deadline.isoformat(),
            },
        )
        result, _e = await _run(db, carrier, conversation, message, classification)

        task = await Task.find(db, result.task_id)
        assert task.created_source is TaskCreatedSource.ai_agent
        assert task.module == "claims"
        assert task.ai_dedup_key == f"claim-response-{result.claim_id}"
        assert task.due_date < deadline
        # Three business days back from the deadline, weekends skipped.
        expected = deadline
        remaining = 3
        while remaining:
            expected -= timedelta(days=1)
            if expected.weekday() < 5:
                remaining -= 1
        assert task.due_date == expected

    async def test_task_is_not_duplicated_by_follow_ups(self, db: AsyncSession):
        carrier = await _carrier(db, "8880021")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c1 = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-101", "response_deadline": _in_days(30)},
        )
        result, _e = await _run(db, carrier, conversation, first, c1)

        second = await _message(db, carrier, conversation, "Bumping this.")
        c2 = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={"response_deadline": _in_days(10)},
        )
        second_result, _e = await _run(db, carrier, conversation, second, c2)

        tasks = (
            await db.exec(
                select(Task).where(
                    Task.ai_dedup_key == f"claim-response-{result.claim_id}"
                )
            )
        ).all()
        assert len(list(tasks)) == 1
        # The one task moved rather than a second one appearing.
        assert second_result.task_created is False
        assert list(tasks)[0].due_date < date.today() + timedelta(days=10)

    async def test_never_schedules_the_task_in_the_past(self, db: AsyncSession):
        # A notice that arrives with one day left should be due today, not
        # two days ago.
        carrier = await _carrier(db, "8880022")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-102", "response_deadline": _in_days(1)},
        )
        result, _e = await _run(db, carrier, conversation, message, classification)

        task = await Task.find(db, result.task_id)
        assert task.due_date >= date.today()

    async def test_a_near_deadline_escalates(self, db: AsyncSession):
        carrier = await _carrier(db, "8880023")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-103", "response_deadline": _in_days(1)},
        )
        result, escalate = await _run(
            db, carrier, conversation, message, classification
        )

        assert result.escalated is True
        escalate.assert_awaited_once()
        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim.sla_last_escalated_at is not None

    async def test_a_distant_deadline_does_not_escalate(self, db: AsyncSession):
        carrier = await _carrier(db, "8880024")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-104", "response_deadline": _in_days(30)},
        )
        result, escalate = await _run(
            db, carrier, conversation, message, classification
        )

        assert result.escalated is False
        escalate.assert_not_awaited()

    async def test_escalation_respects_the_repeat_interval(self, db: AsyncSession):
        carrier = await _carrier(db, "8880025")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c1 = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-105", "response_deadline": _in_days(1)},
        )
        result, _e = await _run(db, carrier, conversation, first, c1)
        assert result.escalated is True

        second = await _message(db, carrier, conversation, "Following up again.")
        c2 = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={},
        )
        second_result, escalate = await _run(db, carrier, conversation, second, c2)
        # Inside the reminder window — one alert, not two.
        assert second_result.escalated is False
        escalate.assert_not_awaited()


# ──────────────────────────────────────────────
# §9.9 / §7.4 — resolution is Tier B
# ──────────────────────────────────────────────


class TestResolutionIsPreparedNotPerformed:
    async def test_resolution_language_never_closes_the_claim(self, db: AsyncSession):
        carrier = await _carrier(db, "8880030")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c1 = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-200", "response_deadline": _in_days(20)},
        )
        result, _e = await _run(db, carrier, conversation, first, c1)

        second = await _message(db, carrier, conversation, "We have settled.")
        c2 = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-closed",
            fields={
                "is_resolution": True,
                "resolution_summary": "Settled for $12,000.",
                "amount": 12000,
            },
        )
        second_result, _e = await _run(db, carrier, conversation, second, c2)

        assert second_result.resolution_detected is True
        claim = await IncidentClaim.find(db, result.claim_id)
        # The claim is untouched — no stage advance, nothing closed.
        assert claim.stage is ClaimStage.intake

        # A confirmation task is waiting for a human instead.
        tasks = (
            await db.exec(
                select(Task).where(
                    Task.ai_dedup_key == f"claim-resolution-confirm-{claim.id}"
                )
            )
        ).all()
        assert len(list(tasks)) == 1
        assert list(tasks)[0].status is TaskStatus.todo

        # …and the action event says "prepared", not "executed".
        events = (
            await db.exec(
                select(AutopilotActionEvent).where(
                    AutopilotActionEvent.action_type
                    == AutopilotActionType.resolve_claim
                )
            )
        ).all()
        assert len(list(events)) == 1
        assert list(events)[0].status is AutopilotActionStatus.prepared

    async def test_a_settlement_offer_is_not_a_resolution(self, db: AsyncSession):
        carrier = await _carrier(db, "8880031")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c1 = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-201", "response_deadline": _in_days(20)},
        )
        await _run(db, carrier, conversation, first, c1)

        second = await _message(db, carrier, conversation, "We offer $5,000.")
        c2 = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="settlement-offer",
            fields={"is_resolution": False, "amount": 5000},
        )
        second_result, _e = await _run(db, carrier, conversation, second, c2)

        assert second_result.resolution_detected is False


# ──────────────────────────────────────────────
# Action logging
# ──────────────────────────────────────────────


class TestActionLogging:
    async def test_every_step_is_recorded_as_an_action_event(self, db: AsyncSession):
        carrier = await _carrier(db, "8880040")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-300", "response_deadline": _in_days(1)},
        )
        result, _e = await _run(db, carrier, conversation, message, classification)

        events = list(
            (
                await db.exec(
                    select(AutopilotActionEvent).where(
                        AutopilotActionEvent.carrier_id == carrier.id
                    )
                )
            ).all()
        )
        actions = {e.action_type for e in events}
        assert AutopilotActionType.create_claim in actions
        assert AutopilotActionType.create_task in actions
        assert AutopilotActionType.escalate in actions

        for event in events:
            assert event.performed_by is AutopilotActor.molly
            assert event.conversation_id == conversation.id
            assert event.classification_id == classification.id

        # The create_claim event carries the ids undo needs to reverse it.
        create = next(
            e for e in events if e.action_type is AutopilotActionType.create_claim
        )
        assert create.result["claim_id"] == result.claim_id
        assert create.result["incident_id"] == result.incident_id


class TestIncidentReuse:
    async def test_a_second_claim_on_the_same_event_reuses_the_incident(
        self, db: AsyncSession
    ):
        # Two claims from one collision (auto liability + cargo) should hang off
        # one incident, not two.
        carrier = await _carrier(db, "8880050")
        driver = Driver(client_id=carrier.id, first_name="Ida", last_name="Nolan")
        await driver.save(db)
        incident_date = (date.today() - timedelta(days=5)).isoformat()

        conv_a = await _conversation(db, carrier)
        msg_a = await _message(db, carrier, conv_a)
        c_a = await _classification(
            db,
            carrier,
            conv_a,
            msg_a,
            fields={
                "claim_number": "AL-1",
                "driver_name": "Ida Nolan",
                "incident_date": incident_date,
                "response_deadline": _in_days(20),
            },
        )
        first, _e = await _run(db, carrier, conv_a, msg_a, c_a)

        conv_b = await _conversation(db, carrier)
        msg_b = await _message(db, carrier, conv_b)
        c_b = await _classification(
            db,
            carrier,
            conv_b,
            msg_b,
            subtype="cargo-claim",
            fields={
                "claim_number": "CG-1",
                "driver_name": "Ida Nolan",
                "incident_date": incident_date,
                "response_deadline": _in_days(20),
            },
        )
        second, _e = await _run(db, carrier, conv_b, msg_b, c_b)

        assert second.claim_id != first.claim_id
        assert second.incident_id == first.incident_id
        assert second.created_incident is False

    async def test_a_date_alone_does_not_merge_incidents(self, db: AsyncSession):
        # Without a shared driver or unit, two same-day notices are two events.
        carrier = await _carrier(db, "8880051")
        incident_date = (date.today() - timedelta(days=5)).isoformat()

        conv_a = await _conversation(db, carrier)
        msg_a = await _message(db, carrier, conv_a)
        c_a = await _classification(
            db,
            carrier,
            conv_a,
            msg_a,
            fields={
                "claim_number": "X-1",
                "incident_date": incident_date,
                "response_deadline": _in_days(20),
            },
        )
        first, _e = await _run(db, carrier, conv_a, msg_a, c_a)

        conv_b = await _conversation(db, carrier)
        msg_b = await _message(db, carrier, conv_b)
        c_b = await _classification(
            db,
            carrier,
            conv_b,
            msg_b,
            fields={
                "claim_number": "X-2",
                "incident_date": incident_date,
                "response_deadline": _in_days(20),
            },
        )
        second, _e = await _run(db, carrier, conv_b, msg_b, c_b)

        assert second.incident_id != first.incident_id


class TestSlaSweep:
    async def test_a_quiet_claim_near_its_deadline_escalates(self, db: AsyncSession):
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880060")
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00001",
            incident_datetime=datetime.now(UTC) - timedelta(days=10),
        )
        await incident.save(db)
        claim = IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-1",
            response_deadline=datetime.now(UTC) + timedelta(hours=12),
        )
        await claim.save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ) as escalate:
            result = await sweep_claim_deadlines(db)

        assert result.escalated == 1
        escalate.assert_awaited_once()
        await db.refresh(claim)
        assert claim.sla_last_escalated_at is not None

    async def test_a_carrier_outside_the_pilot_is_never_escalated(
        self, db: AsyncSession
    ):
        """A proactive outbound send on a timer, otherwise gated only by two
        switches on a page the carrier controls.

        Without the allowlist here, flipping ``APP_AUTOPILOT_ENABLED`` on for
        the pilot would start alerting every carrier who happens to have turned
        claim autopilot on — the exact reading the pilot precondition exists to
        close, one path over from triage.
        """
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880075")
        # Ops takes them back out; the carrier's own switches stay on.
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.discard(carrier.id)
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00075",
            incident_datetime=datetime.now(UTC) - timedelta(days=10),
        )
        await incident.save(db)
        claim = IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-75",
            response_deadline=datetime.now(UTC) + timedelta(hours=12),
        )
        await claim.save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ) as escalate:
            result = await sweep_claim_deadlines(db)

        # Not merely un-escalated: never examined, because the filter is in the
        # SQL. A budget-capped sweep must not spend its budget on carriers that
        # can never escalate.
        assert result.examined == 0
        assert result.escalated == 0
        escalate.assert_not_awaited()
        await db.refresh(claim)
        assert claim.sla_last_escalated_at is None

    async def test_a_shadow_carrier_is_still_escalated(self, db: AsyncSession):
        """Shadow deliberately does *not* gate this, and the other side of that
        decision needs pinning too.

        Shadow governs what Molly does with an inbound message. The deadline
        on a claim is the carrier's own whoever opened it, so suppressing the
        alert would let a real date pass in silence — the failure this module
        exists to prevent.
        """
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880076")
        # In the pilot, and not in the live list: shadow, by default.
        assert carrier.id not in get_settings().AUTOPILOT_LIVE_CARRIERS
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00076",
            incident_datetime=datetime.now(UTC) - timedelta(days=10),
        )
        await incident.save(db)
        claim = IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-76",
            response_deadline=datetime.now(UTC) + timedelta(hours=12),
        )
        await claim.save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ) as escalate:
            result = await sweep_claim_deadlines(db)

        assert result.escalated == 1
        escalate.assert_awaited_once()

    async def test_a_claim_alerted_recently_is_skipped(self, db: AsyncSession):
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880061")
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00002",
            incident_datetime=datetime.now(UTC) - timedelta(days=10),
        )
        await incident.save(db)
        claim = IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-2",
            response_deadline=datetime.now(UTC) + timedelta(hours=12),
            sla_last_escalated_at=datetime.now(UTC) - timedelta(hours=1),
        )
        await claim.save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ) as escalate:
            result = await sweep_claim_deadlines(db)

        assert result.escalated == 0
        assert result.skipped_recent_alert == 1
        escalate.assert_not_awaited()

    async def test_a_distant_deadline_is_left_alone(self, db: AsyncSession):
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880062")
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00003",
            incident_datetime=datetime.now(UTC),
        )
        await incident.save(db)
        await IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-3",
            response_deadline=datetime.now(UTC) + timedelta(days=20),
        ).save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ) as escalate:
            result = await sweep_claim_deadlines(db)

        assert result.escalated == 0
        escalate.assert_not_awaited()

    async def test_a_switched_off_carriers_claims_never_reach_the_loop(
        self, db: AsyncSession
    ):
        """Not merely skipped — never selected.

        The sweep is budget-capped (``MAX_CLAIMS_PER_SWEEP``) and ordered by
        deadline, and both carrier switches ship off. Filtering in the loop
        instead of the query means that at launch the whole budget is spent on
        rows that can never escalate, ``examined`` counts them, and the
        truncation warning fires about work that was never eligible. So the
        assertion is on ``examined``, not on ``escalated``.
        """
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880063", autopilot=False)
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00004",
            incident_datetime=datetime.now(UTC) - timedelta(days=10),
        )
        await incident.save(db)
        await IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-4",
            response_deadline=datetime.now(UTC) + timedelta(hours=12),
        ).save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ) as escalate:
            result = await sweep_claim_deadlines(db)

        assert result.examined == 0
        assert result.escalated == 0
        escalate.assert_not_awaited()

    async def test_claim_autopilot_off_alone_is_enough_to_exclude_it(
        self, db: AsyncSession
    ):
        # The master switch on, the claim switch off: escalating here would push
        # a claim alert at a carrier that asked for triage and nothing more.
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880064", autopilot=False)
        await config_service.upsert(
            db, carrier.id, {"enabled": True, "claim_autopilot_enabled": False}
        )
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00005",
            incident_datetime=datetime.now(UTC) - timedelta(days=10),
        )
        await incident.save(db)
        await IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-5",
            response_deadline=datetime.now(UTC) + timedelta(hours=12),
        ).save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ):
            result = await sweep_claim_deadlines(db)

        assert result.examined == 0

    async def test_the_platform_switch_stops_the_sweep(self, db: AsyncSession):
        """``APP_AUTOPILOT_ENABLED`` off has to stop the timer-driven path too.

        Every other autopilot action starts from an inbound message, and the
        listener refuses to enqueue while the switch is off. This one starts
        from Celery beat, so flipping the switch — the emergency lever — would
        otherwise leave Molly escalating claims on carriers that have their own
        two switches on. The guard is in the task rather than the sweep so the
        sweep stays callable and testable on its own.
        """
        from src.settings import get_settings
        from src.workers.tasks.autopilot import _sweep_claim_deadlines_async

        settings = get_settings()
        original = settings.AUTOPILOT_ENABLED
        settings.AUTOPILOT_ENABLED = False
        try:
            with patch(
                "src.services.autopilot.claim_sla.sweep_claim_deadlines",
                new=AsyncMock(),
            ) as sweep:
                await _sweep_claim_deadlines_async()
        finally:
            settings.AUTOPILOT_ENABLED = original

        sweep.assert_not_awaited()

    async def test_the_stage_filter_can_rely_on_stage_being_set(self):
        """The sweep filters stages with ``NOT IN``, which is NULL-propagating.

        That is only safe because ``incident_claims.stage`` is NOT NULL with a
        server default — a nullable ``stage`` would make every stageless claim
        invisible to the sweep, and a claim nobody has moved out of intake is
        the least likely one to have somebody watching its deadline. Pinned
        here so making the column nullable fails loudly rather than quietly
        shrinking what gets swept.
        """
        assert IncidentClaim.__table__.c.stage.nullable is False

    async def test_a_stage_outside_the_terminal_list_is_swept(self, db: AsyncSession):
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880065")
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00006",
            incident_datetime=datetime.now(UTC) - timedelta(days=10),
        )
        await incident.save(db)
        await IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-6",
            response_deadline=datetime.now(UTC) + timedelta(hours=12),
            stage=ClaimStage.investigation,
        ).save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ) as escalate:
            result = await sweep_claim_deadlines(db)

        assert result.escalated == 1
        escalate.assert_awaited_once()

    async def test_a_closed_claim_is_left_alone(self, db: AsyncSession):
        from src.services.autopilot.claim_sla import sweep_claim_deadlines

        carrier = await _carrier(db, "8880066")
        incident = Incident(
            client_id=carrier.id,
            incident_number="INC-2026-00007",
            incident_datetime=datetime.now(UTC) - timedelta(days=10),
        )
        await incident.save(db)
        await IncidentClaim(
            incident_id=incident.id,
            claim_number="SLA-7",
            response_deadline=datetime.now(UTC) + timedelta(hours=12),
            stage=ClaimStage.closed,
        ).save(db)

        with patch(
            "src.services.autopilot.claim_sla.escalate_claim_deadline",
            new=AsyncMock(return_value=1),
        ) as escalate:
            result = await sweep_claim_deadlines(db)

        assert result.examined == 0
        escalate.assert_not_awaited()


# ──────────────────────────────────────────────
# Opening a matter without a claim number
# ──────────────────────────────────────────────


class TestAccidentReportOpensTheMatter:
    """The driver's report is the first notice of loss, so it opens the file.

    Modelled on the real messages that exposed this: an accident report naming
    unit U-100 and driver John Max, followed by the insurer writing in about the
    same crash on a different thread and quoting no claim number.
    """

    async def test_an_accident_report_opens_an_incident_and_claim(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8880070")
        driver = Driver(client_id=carrier.id, first_name="John", last_name="Max")
        await driver.save(db)
        loss_date = (date.today() - timedelta(days=3)).isoformat()

        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            category=MessageCategory.safety,
            subtype="accident-report",
            # A safety extraction: no claim number, no deadline, no amount, and
            # the date of loss under 'inspection_date' rather than
            # 'incident_date'.
            fields={
                "driver_name": "john Max",
                "unit_number": "U-100",
                "inspection_date": loss_date,
                "summary": "Unit U-100 struck a pole; property damage.",
            },
        )

        result, _e = await _run(db, carrier, conversation, message, classification)

        assert result.created_claim is True
        assert result.created_incident is True
        assert result.claim_id is not None

        incident = await Incident.find(db, result.incident_id)
        assert incident.driver_id == driver.id
        assert incident.incident_datetime.date() == date.fromisoformat(loss_date)

    async def test_the_insurers_follow_up_lands_on_the_same_claim(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8880071")
        driver = Driver(client_id=carrier.id, first_name="John", last_name="Max")
        await driver.save(db)
        loss_date = (date.today() - timedelta(days=3)).isoformat()

        conv_a = await _conversation(db, carrier)
        msg_a = await _message(db, carrier, conv_a)
        report = await _classification(
            db,
            carrier,
            conv_a,
            msg_a,
            category=MessageCategory.safety,
            subtype="accident-report",
            fields={
                "driver_name": "john Max",
                "unit_number": "U-100",
                "inspection_date": loss_date,
            },
        )
        first, _e = await _run(db, carrier, conv_a, msg_a, report)

        # A different thread, no claim number quoted — only the driver and the
        # date tie it to the report.
        conv_b = await _conversation(db, carrier)
        msg_b = await _message(db, carrier, conv_b)
        update = await _classification(
            db,
            carrier,
            conv_b,
            msg_b,
            subtype="claim-status-update",
            fields={
                "driver_name": "John Max",
                "incident_date": loss_date,
                "insurer": "National General",
                "summary": "Adjuster assigned; repairs authorised.",
            },
        )
        second, _e = await _run(db, carrier, conv_b, msg_b, update)

        assert second.claim_id == first.claim_id
        assert second.created_claim is False
        assert second.created_incident is False
        assert second.matched_by == "incident_identity"
        assert second.event_ids  # the update is on the claim's timeline

    async def test_a_status_update_about_an_unknown_matter_opens_one(
        self, db: AsyncSession
    ):
        # The real msg 2604: an attorney's update naming a claimant, a driver
        # and a date of loss — no claim number, no deadline, no amount. Before,
        # this produced nothing at all.
        carrier = await _carrier(db, "8880072")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="claim-status-update",
            fields={
                "claimant": "Antoinette Valenti",
                "driver_name": "Pierre Elionord",
                "incident_date": "2024-10-29",
                "matter_type": "auto_liability",
                "summary": "Case is open, in discovery, heading to mediation.",
            },
        )

        result, _e = await _run(db, carrier, conversation, message, classification)

        assert result.created_claim is True
        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim.matter_type is MatterType.auto_liability

    async def test_claims_chatter_with_no_subject_still_opens_nothing(
        self, db: AsyncSession
    ):
        # The guard the widened gate must not break: a general enquiry naming
        # nobody, dated nothing, demanding nothing.
        carrier = await _carrier(db, "8880073")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="coverage-question",
            fields={"summary": "Does our policy cover rented trailers?"},
        )

        result, _e = await _run(db, carrier, conversation, message, classification)

        assert result.claim_id is None
        assert result.created_claim is False
        assert (await db.exec(select(Incident))).all() == []

    async def test_a_different_matter_type_does_not_merge(self, db: AsyncSession):
        # Same driver, same day, neither side quoting a number — but a cargo
        # claim is not the auto-liability matter, so it gets its own file under
        # the one incident.
        carrier = await _carrier(db, "8880074")
        driver = Driver(client_id=carrier.id, first_name="Ida", last_name="Nolan")
        await driver.save(db)
        loss_date = (date.today() - timedelta(days=4)).isoformat()

        conv_a = await _conversation(db, carrier)
        msg_a = await _message(db, carrier, conv_a)
        c_a = await _classification(
            db,
            carrier,
            conv_a,
            msg_a,
            fields={
                "driver_name": "Ida Nolan",
                "incident_date": loss_date,
                "matter_type": "auto_liability",
            },
        )
        first, _e = await _run(db, carrier, conv_a, msg_a, c_a)

        conv_b = await _conversation(db, carrier)
        msg_b = await _message(db, carrier, conv_b)
        c_b = await _classification(
            db,
            carrier,
            conv_b,
            msg_b,
            subtype="cargo-claim",
            fields={
                "driver_name": "Ida Nolan",
                "incident_date": loss_date,
                "matter_type": "cargo_damage",
            },
        )
        second, _e = await _run(db, carrier, conv_b, msg_b, c_b)

        assert second.claim_id != first.claim_id
        assert second.incident_id == first.incident_id
        assert second.created_incident is False


# ──────────────────────────────────────────────
# Every channel, not just email
# ──────────────────────────────────────────────


class TestEveryChannelReachesTheClaim:
    """A claim notice is a claim notice whichever channel carried it.

    What differs per channel is only how the timeline names it: email and phone
    calls have their own ``ClaimEventType``, a text or a Telegram message does
    not and says so in the body instead.
    """

    async def test_a_phone_call_opens_the_claim_and_logs_a_call(self, db: AsyncSession):
        carrier = await _carrier(db, "8890001")
        conversation = await _conversation(db, carrier)
        message = await _message(
            db,
            carrier,
            conversation,
            content="Incoming call from +15551234567",
            channel_type="phone_call",
            content_type="voice_call",
            content_attributes={
                "data": {
                    "call_sid": "CA1",
                    "transcript": {
                        "status": "ready",
                        "dialogue": (
                            "Adjuster: calling about claim CLM-2026-00902, "
                            "we need your driver's statement."
                        ),
                    },
                }
            },
        )
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "CLM-2026-00902",
                "response_deadline": _in_days(15),
                "summary": "Adjuster called requesting the driver's statement.",
            },
        )

        result, _escalate = await _run(
            db, carrier, conversation, message, classification
        )

        assert result.created_claim is True
        events = list(
            (
                await db.exec(
                    select(ClaimEvent).where(ClaimEvent.claim_id == result.claim_id)
                )
            ).all()
        )
        assert len(events) == 1
        assert events[0].event_type is ClaimEventType.call_logged
        assert "by phone call" in events[0].body

    async def test_a_text_message_says_so_on_the_timeline(self, db: AsyncSession):
        carrier = await _carrier(db, "8890002")
        conversation = await _conversation(db, carrier)
        message = await _message(
            db,
            carrier,
            conversation,
            content="Got your claim, adjuster assigned. Ref CLM-77.",
            channel_type="sms",
        )
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-77", "response_deadline": _in_days(12)},
        )

        result, _escalate = await _run(
            db, carrier, conversation, message, classification
        )

        events = list(
            (
                await db.exec(
                    select(ClaimEvent).where(ClaimEvent.claim_id == result.claim_id)
                )
            ).all()
        )
        # No ClaimEventType member for a text, so the body carries the channel.
        assert events[0].event_type is ClaimEventType.internal_note
        assert "by text message" in events[0].body
        assert events[0].payload["channel"] == "sms"

    async def test_a_telegram_follow_up_names_its_channel(self, db: AsyncSession):
        carrier = await _carrier(db, "8890003")
        conversation = await _conversation(db, carrier)
        first = await _message(db, carrier, conversation)
        c_first = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-88", "response_deadline": _in_days(20)},
        )
        opened, _e = await _run(db, carrier, conversation, first, c_first)

        follow_up = await _message(
            db,
            carrier,
            conversation,
            content="Photos of the trailer damage sent through.",
            channel_type="telegram",
        )
        c_follow = await _classification(
            db,
            carrier,
            conversation,
            follow_up,
            subtype="claim-update",
            fields={"summary": "Driver sent damage photos."},
        )
        result, _e = await _run(db, carrier, conversation, follow_up, c_follow)

        assert result.claim_id == opened.claim_id
        assert result.created_claim is False
        events = list(
            (
                await db.exec(
                    select(ClaimEvent)
                    .where(ClaimEvent.claim_id == result.claim_id)
                    .order_by(ClaimEvent.id)
                )
            ).all()
        )
        assert len(events) == 2
        assert events[1].event_type is ClaimEventType.internal_note
        assert events[1].body.startswith("Telegram message received.")

    async def test_the_same_message_is_never_logged_twice(self, db: AsyncSession):
        # A call is triaged when its transcript lands; a second event on the
        # same message (a later update, a redelivered ingest) must not give the
        # claim a second timeline entry for one piece of correspondence.
        carrier = await _carrier(db, "8890004")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation, channel_type="sms")
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-99", "response_deadline": _in_days(9)},
        )

        first, _e = await _run(db, carrier, conversation, message, classification)
        second, _e = await _run(db, carrier, conversation, message, classification)

        assert second.claim_id == first.claim_id
        assert second.created_claim is False
        assert second.acted is False
        events = list(
            (
                await db.exec(
                    select(ClaimEvent).where(ClaimEvent.claim_id == first.claim_id)
                )
            ).all()
        )
        assert len(events) == 1


class TestSourceFilesReachTheIncident:
    """The photo of the wreck belongs on the claim, not only in the thread.

    MMS media is already in our bucket by the time the message is persisted, so
    it lands on the incident as a server-side copy rather than a re-download.
    """

    async def test_mms_media_is_copied_onto_the_incident(self, db: AsyncSession):
        from fleetmule_core.models.incident import IncidentAttachment

        carrier = await _carrier(db, "8891001")
        conversation = await _conversation(db, carrier)
        message = await _message(
            db,
            carrier,
            conversation,
            content="Photos from the scene.",
            channel_type="sms",
            content_type="image",
            content_attributes={
                "attachments": [
                    {
                        "attachment_id": "abc123",
                        "s3_key": "carriers/1/inboxes/2/mms/received/abc123/photo.jpg",
                        "filename": "photo.jpg",
                        "mime_type": "image/jpeg",
                        "size": 51200,
                    }
                ],
                "num_media": 1,
            },
        )
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="accident-report",
            fields={"response_deadline": _in_days(10)},
        )

        s3 = MagicMock()
        s3.copy_object = MagicMock(return_value=True)
        with patch(
            "src.services.autopilot.attachments.get_s3_service", return_value=s3
        ):
            result, _e = await _run(db, carrier, conversation, message, classification)

        s3.copy_object.assert_called_once()
        source_key, dest_key = s3.copy_object.call_args[0]
        assert source_key == "carriers/1/inboxes/2/mms/received/abc123/photo.jpg"
        # Its own copy under the incident: message media follows the
        # conversation's retention, a claim's evidence must outlive the thread.
        assert dest_key.startswith(
            f"clients/{carrier.id}/incidents/{result.incident_id}/"
        )
        assert dest_key.endswith("photo.jpg")

        rows = list(
            (
                await db.exec(
                    select(IncidentAttachment).where(
                        IncidentAttachment.incident_id == result.incident_id
                    )
                )
            ).all()
        )
        assert len(rows) == 1
        assert rows[0].filename == "photo.jpg"
        assert rows[0].mime_type == "image/jpeg"
        assert rows[0].size_bytes == 51200

    async def test_a_failed_copy_never_costs_the_claim(self, db: AsyncSession):
        from fleetmule_core.models.incident import IncidentAttachment

        carrier = await _carrier(db, "8891002")
        conversation = await _conversation(db, carrier)
        message = await _message(
            db,
            carrier,
            conversation,
            channel_type="sms",
            content_attributes={
                "attachments": [
                    {"attachment_id": "x", "s3_key": "k/photo.jpg", "filename": "p.jpg"}
                ]
            },
        )
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-31", "response_deadline": _in_days(6)},
        )

        s3 = MagicMock()
        s3.copy_object = MagicMock(return_value=False)
        with patch(
            "src.services.autopilot.attachments.get_s3_service", return_value=s3
        ):
            result, _e = await _run(db, carrier, conversation, message, classification)

        assert result.created_claim is True
        rows = list(
            (
                await db.exec(
                    select(IncidentAttachment).where(
                        IncidentAttachment.incident_id == result.incident_id
                    )
                )
            ).all()
        )
        assert rows == []


# ──────────────────────────────────────────────
# §9.4 — the loss event, not just the matter
# ──────────────────────────────────────────────


#: The shape a driver's own accident report actually arrives in: labelled
#: lines, an explicit negative for damage, and a compound location. Every one
#: of these lines is the only record of that fact anyone will ever write.
_ACCIDENT_REPORT_FIELDS = {
    "summary": "Driver reported a collision and asked us to log it.",
    "incident_description": "Struck a guardrail merging onto SR-99.",
    "unit_number": "U-101",
    "driver_name": "Maxim Feb",
    "cargo_present": True,
    "cargo_condition": "no_damage",
    "incident_date": "2026-07-31",
    "incident_time": "09:10",
    "timezone": "EST",
    "location": "3JVV+VWF",
    "city": "Tulare",
    "state": "California",
}


class TestTheIncidentRecordIsFilledIn:
    """A claim without its scene is a deadline with no case behind it."""

    async def test_an_accident_report_populates_the_whole_incident(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8892001")
        conversation = await _conversation(db, carrier)
        driver = Driver(client_id=carrier.id, first_name="Maxim", last_name="Feb")
        await driver.save(db)
        vehicle = Vehicle(client_id=carrier.id, unit_number="U-101")
        await vehicle.save(db)

        message = await _message(db, carrier, conversation, channel_type="telegram")
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="accident-report",
            category=MessageCategory.safety,
            fields=dict(_ACCIDENT_REPORT_FIELDS),
        )

        result, _escalate = await _run(
            db, carrier, conversation, message, classification
        )

        incident = await Incident.find(db, result.incident_id)
        # Where — split into its own columns, so the Details tab and every
        # location filter can read it rather than a blob of prose.
        assert incident.location == "3JVV+VWF"
        assert incident.city == "Tulare"
        assert incident.state == "California"
        # When — 09:10 Eastern on a July date is 13:10 UTC, and the zone the
        # report stated is kept alongside it. (SQLite drops tzinfo on the way
        # back out, so compare the wall clock the service stored.)
        assert incident.incident_datetime.replace(tzinfo=UTC) == datetime(
            2026, 7, 31, 13, 10, tzinfo=UTC
        )
        assert incident.timezone is IncidentTimezone.EST
        # What was aboard — "cargo: yes" with no commodity named is still an
        # answer, and "damaged: no" is a finding, not a blank.
        assert incident.cargo_type == "Not specified"
        assert incident.cargo_condition == VehicleCondition.no_damage
        # Who — resolved against the roster, not just quoted.
        assert incident.driver_id == driver.id
        # What happened, in the report's own terms rather than a summary of
        # the message that carried it.
        assert "guardrail" in incident.description

        linked = list(
            (
                await db.exec(
                    select(IncidentVehicle).where(
                        IncidentVehicle.incident_id == incident.id
                    )
                )
            ).all()
        )
        assert [v.vehicle_id for v in linked] == [vehicle.id]

    async def test_a_tractor_and_trailer_are_linked_with_their_own_damage(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8892002")
        conversation = await _conversation(db, carrier)
        tractor = Vehicle(client_id=carrier.id, unit_number="T-9")
        await tractor.save(db)
        trailer = Vehicle(client_id=carrier.id, unit_number="TR-44")
        await trailer.save(db)

        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="accident-report",
            fields={
                "unit_number": "T-9",
                "tractor_condition": "repairable",
                "trailer_number": "TR-44",
                "trailer_condition": "total_loss",
                "incident_date": "2026-07-31",
            },
        )

        result, _escalate = await _run(
            db, carrier, conversation, message, classification
        )

        rows = list(
            (
                await db.exec(
                    select(IncidentVehicle)
                    .where(IncidentVehicle.incident_id == result.incident_id)
                    .order_by(IncidentVehicle.id)
                )
            ).all()
        )
        # Two rows, not one: the units are separately owned and separately
        # damaged, and a single row could not say a trailer was written off
        # while the tractor drove away.
        by_role = {row.role: row for row in rows}
        assert by_role[IncidentVehicleRole.tractor].vehicle_id == tractor.id
        assert (
            by_role[IncidentVehicleRole.tractor].condition
            == VehicleCondition.repairable
        )
        assert by_role[IncidentVehicleRole.trailer].vehicle_id == trailer.id
        assert (
            by_role[IncidentVehicleRole.trailer].condition
            == VehicleCondition.total_loss
        )

    async def test_the_other_party_becomes_a_participant_row(self, db: AsyncSession):
        carrier = await _carrier(db, "8892003")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "CLM-77",
                "other_party_description": "2019 Honda Civic",
                "other_party_condition": "total_loss",
                "other_party_owner_name": "J. Vasquez",
            },
        )

        result, _escalate = await _run(
            db, carrier, conversation, message, classification
        )

        rows = list(
            (
                await db.exec(
                    select(IncidentOtherParticipant).where(
                        IncidentOtherParticipant.incident_id == result.incident_id
                    )
                )
            ).all()
        )
        assert len(rows) == 1
        assert rows[0].asset_description == "2019 Honda Civic"
        assert rows[0].owner_name == "J. Vasquez"

    async def test_an_injury_raises_severity_above_the_default(self, db: AsyncSession):
        carrier = await _carrier(db, "8892004")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="accident-report",
            fields={
                "driver_name": "A B",
                "incident_date": "2026-07-31",
                "driver_condition": "fatality",
            },
        )

        result, _escalate = await _run(
            db, carrier, conversation, message, classification
        )

        incident = await Incident.find(db, result.incident_id)
        # No amount has been demanded yet and no matter type is known — the
        # only signal is the person, and it is the one that matters most.
        assert incident.severity is IncidentSeverity.critical

    async def test_the_intake_timeline_entry_names_the_scene(self, db: AsyncSession):
        carrier = await _carrier(db, "8892005")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="accident-report",
            fields=dict(_ACCIDENT_REPORT_FIELDS),
        )

        result, _escalate = await _run(
            db, carrier, conversation, message, classification
        )

        event = await ClaimEvent.find(db, result.event_ids[0])
        assert "3JVV+VWF, Tulare, California" in event.body
        assert "Not specified (no damage)" in event.body


class TestAFollowUpFillsTheGaps:
    """One crash is described by three people, and each knows something new."""

    async def test_a_later_message_backfills_blank_incident_columns(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8893001")
        conversation = await _conversation(db, carrier)

        first = await _message(db, carrier, conversation, content="Claim opened.")
        opening = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-90", "response_deadline": _in_days(20)},
        )
        result, _e = await _run(db, carrier, conversation, first, opening)
        incident_id = result.incident_id

        second = await _message(db, carrier, conversation, content="Scene details.")
        followup = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={
                "claim_number": "CLM-90",
                "location": "I-5 MM 214",
                "city": "Tulare",
                "state": "CA",
                "cargo_present": True,
            },
        )
        result2, _e = await _run(db, carrier, conversation, second, followup)

        incident = await Incident.find(db, incident_id)
        assert incident.location == "I-5 MM 214"
        assert incident.city == "Tulare"
        # An abbreviation is normalized to the name the drawer's picker offers.
        assert incident.state == "California"
        assert incident.cargo_type == "Not specified"
        assert set(result2.incident_fields_updated) >= {"location", "city", "state"}
        # And the timeline says so, rather than leaving it to a payload diff.
        event = await ClaimEvent.find(db, result2.event_ids[-1])
        assert "Filled in on the incident" in event.body

    async def test_a_later_message_never_overwrites_what_is_on_file(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8893002")
        conversation = await _conversation(db, carrier)

        first = await _message(db, carrier, conversation)
        opening = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-91", "location": "I-5 MM 214"},
        )
        result, _e = await _run(db, carrier, conversation, first, opening)

        second = await _message(
            db, carrier, conversation, content="Vague recollection."
        )
        followup = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={"claim_number": "CLM-91", "location": "somewhere near Tulare"},
        )
        result2, _e = await _run(db, carrier, conversation, second, followup)

        incident = await Incident.find(db, result.incident_id)
        # The earlier message was closer to the event, and an operator may have
        # corrected the field by hand since.
        assert incident.location == "I-5 MM 214"
        assert result2.incident_fields_updated == []

    async def test_files_on_a_follow_up_reach_the_incident(self, db: AsyncSession):
        from fleetmule_core.models.incident import IncidentAttachment

        carrier = await _carrier(db, "8893003")
        conversation = await _conversation(db, carrier)

        first = await _message(db, carrier, conversation)
        opening = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-92", "response_deadline": _in_days(15)},
        )
        result, _e = await _run(db, carrier, conversation, first, opening)

        # The police report arrives days later, on the same thread.
        second = await _message(
            db,
            carrier,
            conversation,
            content="Police report attached.",
            content_attributes={
                "attachments": [
                    {
                        "attachment_id": "att-9",
                        "filename": "police-report.pdf",
                        "content_type": "application/pdf",
                    }
                ]
            },
        )
        followup = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={"claim_number": "CLM-92"},
        )

        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)
        with (
            patch("src.services.autopilot.attachments.get_s3_service", return_value=s3),
            patch(
                "src.services.autopilot.attachments.fetch_email_attachment_bytes",
                new=AsyncMock(
                    return_value=(b"%PDF-1.4", "application/pdf", "police-report.pdf")
                ),
            ),
        ):
            result2, _e = await _run(db, carrier, conversation, second, followup)

        rows = list(
            (
                await db.exec(
                    select(IncidentAttachment).where(
                        IncidentAttachment.incident_id == result.incident_id
                    )
                )
            ).all()
        )
        # Evidence that arrives after intake is the same evidence. Before this,
        # attachments were only ever pulled when the claim was opened.
        assert [row.filename for row in rows] == ["police-report.pdf"]
        assert result2.attachments_added == 1

    async def test_a_stated_fault_position_lands_on_the_claim(self, db: AsyncSession):
        carrier = await _carrier(db, "8893004")
        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-93", "liability": "other_fault"},
        )

        result, _e = await _run(db, carrier, conversation, message, classification)

        claim = await IncidentClaim.find(db, result.claim_id)
        assert claim.liability == ClaimLiability.other_fault


class TestSeverityIsRevisedButNeverDowngraded:
    async def test_a_follow_up_reporting_an_injury_raises_it(self, db: AsyncSession):
        carrier = await _carrier(db, "8894001")
        conversation = await _conversation(db, carrier)

        first = await _message(db, carrier, conversation)
        opening = await _classification(
            db,
            carrier,
            conversation,
            first,
            fields={"claim_number": "CLM-95", "response_deadline": _in_days(20)},
        )
        result, _e = await _run(db, carrier, conversation, first, opening)
        incident = await Incident.find(db, result.incident_id)
        assert incident.severity is IncidentSeverity.moderate

        second = await _message(db, carrier, conversation, content="Update.")
        followup = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={
                "claim_number": "CLM-95",
                "other_party_condition": "injured_hospitalized",
            },
        )
        result2, _e = await _run(db, carrier, conversation, second, followup)

        incident = await Incident.find(db, result.incident_id)
        # A major matter parked at moderate is one nobody prioritises.
        assert incident.severity is IncidentSeverity.major
        assert "severity" in result2.incident_fields_updated


class TestEveryChannelsFilesReachTheIncident:
    """Email, Telegram and SMS each reference their files differently."""

    async def test_a_telegram_photo_is_pulled_onto_the_incident(self, db: AsyncSession):
        from fleetmule_core.models.incident import IncidentAttachment

        carrier = await _carrier(db, "8895001")
        conversation = await _conversation(db, carrier)
        # A single-file Telegram message keeps its reference at the top level;
        # only an album carries an ``attachments`` array.
        message = await _message(
            db,
            carrier,
            conversation,
            content="Scene photo.",
            channel_type="telegram",
            content_type="image",
            content_attributes={
                "telegram_file_id": "AgACAgEAAx",
                "file_name": "scene.jpg",
                "mime_type": "image/jpeg",
            },
        )
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            subtype="accident-report",
            fields={"driver_name": "A B", "incident_date": "2026-07-31"},
        )

        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)
        with (
            patch("src.services.autopilot.attachments.get_s3_service", return_value=s3),
            patch(
                "src.services.autopilot.attachments.fetch_telegram_file_bytes",
                new=AsyncMock(
                    return_value=(b"\xff\xd8jpeg", "image/jpeg", "scene.jpg")
                ),
            ) as fetch,
        ):
            result, _e = await _run(db, carrier, conversation, message, classification)

        fetch.assert_awaited_once()
        rows = list(
            (
                await db.exec(
                    select(IncidentAttachment).where(
                        IncidentAttachment.incident_id == result.incident_id
                    )
                )
            ).all()
        )
        assert [row.filename for row in rows] == ["scene.jpg"]
        assert result.attachments_added == 1

    async def test_a_routine_follow_up_leaves_a_human_set_severity_alone(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8894002")
        conversation = await _conversation(db, carrier)

        first = await _message(db, carrier, conversation)
        opening = await _classification(
            db, carrier, conversation, first, fields={"claim_number": "CLM-96"}
        )
        result, _e = await _run(db, carrier, conversation, first, opening)

        # An operator reads it and decides it is minor.
        incident = await Incident.find(db, result.incident_id)
        incident.severity = IncidentSeverity.minor
        await incident.save(db)

        second = await _message(db, carrier, conversation, content="Ack.")
        followup = await _classification(
            db,
            carrier,
            conversation,
            second,
            subtype="claim-status-update",
            fields={"claim_number": "CLM-96"},
        )
        result2, _e = await _run(db, carrier, conversation, second, followup)

        incident = await Incident.find(db, result.incident_id)
        # Nothing in that email said the crash was worse than the operator
        # judged, so nothing overrules them.
        assert incident.severity is IncidentSeverity.minor
        assert "severity" not in result2.incident_fields_updated


# ──────────────────────────────────────────────
# Entity resolution: LLM-supplied text is not a pattern
# ──────────────────────────────────────────────


class TestWildcardsInExtractedFieldsMatchNobody:
    """``%`` and ``_`` are characters in a name, never SQL wildcards.

    ``driver_name`` and ``unit_number`` are read out of an inbound email body by
    the classifier, so whoever wrote the email chooses them. Under ``ILIKE`` a
    driver_name of ``"% %"`` matched the entire roster and the two-row probe
    then resolved to whichever single driver came back — not failing closed,
    picking one at random.

    The consequence is worse here than in ``document_filing``, because a
    resolved party is the signal ``_find_matching_incident`` matches on: a
    wildcard that lands appends a claim notice to somebody else's incident
    file, and a vehicle is enough on its own — the incident query only
    constrains ``driver_id`` when a driver also resolved.
    """

    async def test_a_wildcard_name_resolves_no_driver(self, db: AsyncSession):
        carrier = await _carrier(db, "8895001")
        driver = Driver(client_id=carrier.id, first_name="Marcus", last_name="Webb")
        await driver.save(db)

        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={
                "claim_number": "CLM-WILD-1",
                "driver_name": "% %",
                "incident_date": date.today().isoformat(),
            },
        )

        result, _e = await _run(db, carrier, conversation, message, classification)

        # The claim still opens — a claim notice we cannot attribute is exactly
        # what must not be dropped. It just names nobody.
        assert result.created_claim is True
        incident = await Incident.find(db, result.incident_id)
        assert incident.driver_id is None

    async def test_a_single_char_wildcard_resolves_no_driver(self, db: AsyncSession):
        # ``_`` is the other ILIKE metacharacter and far likelier than ``%`` to
        # turn up in a real name field.
        carrier = await _carrier(db, "8895002")
        await Driver(client_id=carrier.id, first_name="Marcus", last_name="Webb").save(
            db
        )

        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            fields={"claim_number": "CLM-WILD-2", "driver_name": "M_____ W___"},
        )

        result, _e = await _run(db, carrier, conversation, message, classification)

        incident = await Incident.find(db, result.incident_id)
        assert incident.driver_id is None

    async def test_a_wildcard_unit_number_resolves_no_vehicle(self, db: AsyncSession):
        carrier = await _carrier(db, "8895003")
        await Vehicle(client_id=carrier.id, unit_number="U-100").save(db)

        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            category=MessageCategory.safety,
            subtype="accident-report",
            fields={
                "unit_number": "%",
                "inspection_date": date.today().isoformat(),
                "summary": "Reported damage.",
            },
        )

        result, _e = await _run(db, carrier, conversation, message, classification)

        linked = list(
            (
                await db.exec(
                    select(IncidentVehicle).where(
                        IncidentVehicle.incident_id == result.incident_id
                    )
                )
            ).all()
        )
        assert linked == []

    async def test_a_wildcard_cannot_merge_into_another_drivers_incident(
        self, db: AsyncSession
    ):
        """The failure the escaping actually prevents.

        Ida Nolan has an open incident. A second, unrelated claim notice quotes
        the same date of loss and a driver_name of ``"% %"``. Under ILIKE that
        resolved to Ida — the only driver on the roster — and
        ``_match_by_identity`` appended the notice to her file.
        """
        carrier = await _carrier(db, "8895004")
        ida = Driver(client_id=carrier.id, first_name="Ida", last_name="Nolan")
        await ida.save(db)
        loss_date = (date.today() - timedelta(days=2)).isoformat()

        conv_a = await _conversation(db, carrier)
        msg_a = await _message(db, carrier, conv_a)
        hers = await _classification(
            db,
            carrier,
            conv_a,
            msg_a,
            fields={
                "claim_number": "CLM-IDA-1",
                "driver_name": "Ida Nolan",
                "incident_date": loss_date,
            },
        )
        first, _e = await _run(db, carrier, conv_a, msg_a, hers)
        assert first.created_incident is True

        conv_b = await _conversation(db, carrier)
        msg_b = await _message(db, carrier, conv_b)
        wildcard = await _classification(
            db,
            carrier,
            conv_b,
            msg_b,
            subtype="claim-status-update",
            fields={"driver_name": "% %", "incident_date": loss_date},
        )
        second, _e = await _run(db, carrier, conv_b, msg_b, wildcard)

        assert second.incident_id != first.incident_id
        assert second.matched_by != "incident_identity"
        stranger = await Incident.find(db, second.incident_id)
        assert stranger.driver_id is None

    async def test_a_real_unit_number_still_matches_in_any_case(self, db: AsyncSession):
        # Equality, but not a stricter match than ILIKE was: a unit number typed
        # in lower case off a phone still finds the truck.
        carrier = await _carrier(db, "8895005")
        vehicle = Vehicle(client_id=carrier.id, unit_number="U-101")
        await vehicle.save(db)

        conversation = await _conversation(db, carrier)
        message = await _message(db, carrier, conversation)
        classification = await _classification(
            db,
            carrier,
            conversation,
            message,
            category=MessageCategory.safety,
            subtype="accident-report",
            fields={
                "unit_number": "u-101",
                "inspection_date": date.today().isoformat(),
                "summary": "Reported damage.",
            },
        )

        result, _e = await _run(db, carrier, conversation, message, classification)

        linked = list(
            (
                await db.exec(
                    select(IncidentVehicle).where(
                        IncidentVehicle.incident_id == result.incident_id
                    )
                )
            ).all()
        )
        assert [v.vehicle_id for v in linked] == [vehicle.id]
