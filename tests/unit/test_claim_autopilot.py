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
from unittest.mock import AsyncMock, patch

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
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimStage,
    Incident,
    IncidentAdjuster,
    IncidentClaim,
    MatterType,
)
from fleetmule_core.models.task import Task, TaskCreatedSource, TaskStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.autopilot import claim_autopilot

pytestmark = pytest.mark.asyncio


# ──────────────────────────────────────────────
# Fixtures / helpers
# ──────────────────────────────────────────────


async def _carrier(db: AsyncSession, usdot: str = "8880001") -> Client:
    carrier = Client(name="Acme Freight", usdot_number=usdot)
    await carrier.save(db)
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
) -> UcMessage:
    message = UcMessage(
        carrier_id=carrier.id,
        conversation_id=conversation.id,
        inbox_id=conversation.inbox_id,
        contact_id=conversation.contact_id,
        message_type="incoming",
        channel_type="email",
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
) -> MessageClassification:
    row = MessageClassification(
        carrier_id=carrier.id,
        message_id=message.id,
        conversation_id=conversation.id,
        category=MessageCategory.claims,
        subtype=subtype,
        confidence=confidence,
        extracted_fields=fields or {},
        model_version="test",
        above_confidence_floor=True,
    )
    await row.save(db)
    return row


def _policy(carrier_id: int, **overrides) -> AutopilotPolicy:
    return AutopilotPolicy(carrier_id=carrier_id, **overrides)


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
        assert links[0].claim_number == "CLM202600481"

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
