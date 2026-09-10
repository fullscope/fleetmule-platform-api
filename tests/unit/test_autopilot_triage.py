"""Tests for the triage orchestrator — the front door, with the LLM stubbed.

``classify_message`` is patched to return a canned verdict, so what these
exercise is everything around it: the guards on what gets triaged at all, how a
verdict is persisted, and the decision-engine handoff that decides whether Molly
acts or leaves the message for a human.

The generic (non-claims) path matters most here: it is the one that must *not*
act until the carrier's team has taught it what to do, which is the difference
between the learning ladder and a guess.
"""

from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.autopilot import (
    AutopilotActionEvent,
    AutopilotActionType,
    AutopilotActor,
    AutopilotRuleStatus,
    MessageCategory,
    MessageClassification,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.services.autopilot import config_service, pattern_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.autopilot import triage_service
from src.services.autopilot.classifier import ClaimFields, MessageTriageOutput
from src.settings.settings import get_settings
from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _pilot_allowlist(monkeypatch):
    """Fresh, empty pilot lists for every test.

    Reading a carrier takes three yeses — the platform switch, ops adding the
    carrier to ``APP_AUTOPILOT_CARRIER_ALLOWLIST``, and the carrier's own
    ``enabled`` column — and *acting* on one takes a fourth,
    ``APP_AUTOPILOT_LIVE_CARRIERS``. ``conftest`` gives the suite the platform
    switch; ``_setup`` gives a carrier the rest.

    Replaced per test rather than mutated globally: these are live objects on a
    cached settings instance, so a carrier added by one test would otherwise
    still be listed in the next.

    Empty by default on purpose. A test that wants a carrier read and acted on
    says so by going through ``_setup``; the gates' own tests are free to leave
    a list empty and assert nothing happened.
    """
    monkeypatch.setattr(get_settings(), "AUTOPILOT_CARRIER_ALLOWLIST", set())
    monkeypatch.setattr(get_settings(), "AUTOPILOT_LIVE_CARRIERS", set())


_USAGE = {"input_tokens": 100, "output_tokens": 20, "model_spec": "test"}


async def _member(db: AsyncSession, carrier: Client, email: str) -> User:
    """A real user with a carrier role — the only kind a route may target.

    Routing re-checks membership at execution time, so a rule pointing at a
    bare integer resolves to nobody and falls back to the queue. Tests that
    expect an assignment need a person who is actually on the carrier.
    """
    user = User(
        email=email,
        first_name="Ops",
        last_name="Person",
        hashed_password="x",
        is_active=True,
        role=SystemRoleEnum.user,
    )
    await user.save(db)
    await give_carrier_access(db, user, carrier)
    return user


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────


async def _setup(
    db: AsyncSession,
    usdot: str,
    *,
    message_type: str = "incoming",
    autopilot: bool = True,
) -> tuple[Client, UcConversation, UcMessage]:
    carrier = Client(name="Triage Carrier", usdot_number=usdot)
    await carrier.save(db)
    if autopilot:
        # Autopilot ships off, so a carrier that is supposed to act has to be
        # opted in the same way a real one is: ops puts it in the pilot
        # allowlist *and* the live list, and the carrier turns its own switch
        # on. All three, because any one alone leaves the message unread or
        # unacted-on — shadow is what an allowlisted carrier gets by default.
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        get_settings().AUTOPILOT_LIVE_CARRIERS.add(carrier.id)
        await config_service.upsert(
            db, carrier.id, {"enabled": True, "claim_autopilot_enabled": True}
        )
    inbox = UcInbox(carrier_id=carrier.id, name="ops@", channel_type="email")
    await inbox.save(db)
    contact = UcContact(carrier_id=carrier.id, name="Broker", email="b@example.com")
    await contact.save(db)
    conversation = UcConversation(
        carrier_id=carrier.id, inbox_id=inbox.id, contact_id=contact.id, display_id=1
    )
    await conversation.save(db)
    message = UcMessage(
        carrier_id=carrier.id,
        conversation_id=conversation.id,
        inbox_id=inbox.id,
        message_type=message_type,
        channel_type="email",
        content="Rate confirmation for load 8811 attached.",
        sender_name="Broker Bob",
        sender_email="b@example.com",
    )
    await message.save(db)
    return carrier, conversation, message


def _verdict(
    *,
    category: MessageCategory = MessageCategory.dispatch,
    subtype: str = "rate-confirmation",
    confidence: float = 0.95,
    claim: ClaimFields | None = None,
) -> MessageTriageOutput:
    return MessageTriageOutput(
        category=category,
        subtype=subtype,
        confidence=confidence,
        summary="Rate confirmation for load 8811.",
        urgency="routine",
        claim=claim,
        fields=[],
        reasoning="Broker rate con.",
    )


def _patched(verdict: MessageTriageOutput):
    return patch(
        "src.services.autopilot.triage_service.classify_message",
        new=AsyncMock(return_value=(verdict, _USAGE)),
    )


# ──────────────────────────────────────────────
# Guards
# ──────────────────────────────────────────────


class TestTriageGuards:
    async def test_outgoing_messages_are_not_triaged(self, db: AsyncSession):
        # An operator's own reply is read by the conversation-analysis pass;
        # triaging it too would double-count every pattern.
        _c, _conv, message = await _setup(db, "6660001", message_type="outgoing")
        with _patched(_verdict()) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == "not_incoming"
        classify.assert_not_awaited()

    async def test_a_missing_message_is_a_no_op(self, db: AsyncSession):
        result = await triage_service.triage_message(db, message_id=999999)
        assert result.skipped_reason == "message_not_found"

    async def test_a_platform_inbox_message_is_skipped(self, db: AsyncSession):
        # NULL-carrier rows have no rules, claims or notification audience.
        inbox = UcInbox(name="platform@", channel_type="email")
        await inbox.save(db)
        contact = UcContact(name="Someone", email="s@example.com")
        await contact.save(db)
        conversation = UcConversation(
            inbox_id=inbox.id, contact_id=contact.id, display_id=1
        )
        await conversation.save(db)
        message = UcMessage(
            conversation_id=conversation.id,
            inbox_id=inbox.id,
            message_type="incoming",
            channel_type="email",
            content="hello",
        )
        await message.save(db)

        with _patched(_verdict()) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == "no_carrier"
        classify.assert_not_awaited()

    async def test_the_platform_switch_off_reads_nothing(
        self, db: AsyncSession, monkeypatch
    ):
        """``APP_AUTOPILOT_ENABLED`` is a spend switch, not a behaviour switch.

        The carrier here is fully opted in — both of its own switches are on.
        Reading is still a Gemini round-trip and a metered
        ``uc_autopilot_triage`` row per inbound message, so a platform that has
        not turned the feature on must not bill anybody for it. The assertion
        that matters is ``classify.assert_not_awaited()``: the short-circuit has
        to land *before* the model call, not after.
        """
        from src.settings import get_settings

        carrier, _conv, message = await _setup(db, "6660003")
        monkeypatch.setattr(get_settings(), "AUTOPILOT_ENABLED", False)

        with _patched(_verdict()) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == "autopilot_disabled_platform"
        classify.assert_not_awaited()
        # And nothing was written: no verdict, so nothing shows in the queue.
        assert result.classification_id is None
        rows = list(
            (
                await db.exec(
                    select(MessageClassification).where(
                        MessageClassification.carrier_id == carrier.id
                    )
                )
            ).all()
        )
        assert rows == []

    async def test_a_failed_usage_write_ends_the_run(self, db: AsyncSession):
        """The rollback discards the classification, so the run must stop.

        ``_track_usage`` rolls back rather than swallowing, because
        ``record_usage`` commits and a failure there leaves the session
        rejecting every further statement. Continuing past it hands the claim
        spine a ``message`` and ``conversation`` the rollback has expired, so
        the run dies several frames later on a lazy refresh, pointing at
        innocent code. Raising here is what makes the Celery retry the actual
        outcome instead of an accident.
        """
        _c, _conv, message = await _setup(db, "6660004")

        with (
            _patched(_verdict(category=MessageCategory.claims)),
            patch(
                "src.services.autopilot.triage_service.track_autopilot_triage_tokens",
                new=AsyncMock(side_effect=RuntimeError("usage table is gone")),
            ),
            patch(
                "src.services.autopilot.triage_service.claim_autopilot"
                ".process_claim_message",
                new=AsyncMock(),
            ) as claims,
            pytest.raises(RuntimeError, match="usage table is gone"),
        ):
            await triage_service.triage_message(db, message_id=message.id)

        # Nothing downstream ran on the rolled-back session.
        claims.assert_not_awaited()


# ──────────────────────────────────────────────
# Persisting the verdict
# ──────────────────────────────────────────────


class TestClassificationPersistence:
    async def test_verdict_is_stored_with_the_floor_decision(self, db: AsyncSession):
        carrier, conversation, message = await _setup(db, "6660010")
        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        row = await MessageClassification.find(db, result.classification_id)
        assert row.carrier_id == carrier.id
        assert row.message_id == message.id
        assert row.conversation_id == conversation.id
        assert row.category is MessageCategory.dispatch
        assert row.subtype == "rate-confirmation"
        assert row.confidence == 0.95
        assert row.above_confidence_floor is True
        assert row.extracted_fields["summary"] == "Rate confirmation for load 8811."
        assert row.model_version.startswith("google:")

    async def test_a_low_confidence_verdict_is_flagged_for_the_queue(
        self, db: AsyncSession
    ):
        _c, _conv, message = await _setup(db, "6660011")
        with _patched(_verdict(confidence=0.4)):
            result = await triage_service.triage_message(db, message_id=message.id)

        row = await MessageClassification.find(db, result.classification_id)
        assert row.above_confidence_floor is False
        assert result.disposition == "manual"
        assert result.actions_taken == []

    async def test_re_running_replaces_rather_than_duplicates(self, db: AsyncSession):
        # Celery retries must not stack verdicts — the classification a rule
        # fires on has to be the current one.
        _c, _conv, message = await _setup(db, "6660012")
        with _patched(_verdict()):
            first = await triage_service.triage_message(db, message_id=message.id)
        with _patched(_verdict(subtype="load-tender", confidence=0.9)):
            second = await triage_service.triage_message(db, message_id=message.id)

        assert first.classification_id == second.classification_id
        rows = list(
            (
                await db.exec(
                    select(MessageClassification).where(
                        MessageClassification.message_id == message.id
                    )
                )
            ).all()
        )
        assert len(rows) == 1
        assert rows[0].subtype == "load-tender"

    async def test_subtype_is_normalized_on_the_way_in(self, db: AsyncSession):
        _c, _conv, message = await _setup(db, "6660013")
        with _patched(_verdict(subtype="Rate Confirmation")):
            result = await triage_service.triage_message(db, message_id=message.id)

        row = await MessageClassification.find(db, result.classification_id)
        assert row.subtype == "rate-confirmation"

    async def test_unclassified_is_stored_and_never_actioned(self, db: AsyncSession):
        _c, _conv, message = await _setup(db, "6660014")
        with _patched(_verdict(category=MessageCategory.unclassified, confidence=0.0)):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.category == "unclassified"
        assert result.disposition == "manual"
        assert result.actions_taken == []


# ──────────────────────────────────────────────
# The generic (learned) path
# ──────────────────────────────────────────────


class TestGenericRouting:
    async def test_nothing_is_routed_before_a_rule_exists(self, db: AsyncSession):
        # Where a rate confirmation goes is a per-carrier judgment call. Acting
        # on it before the ladder has watched the team make that call is exactly
        # the black-box behaviour the design rules out.
        _c, conversation, message = await _setup(db, "6660020")
        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        assert result.actions_taken == []
        await db.refresh(conversation)
        assert conversation.assignee_id is None

    async def test_an_active_rule_routes_the_conversation(self, db: AsyncSession):
        carrier, conversation, message = await _setup(db, "6660021")
        ops = await _member(db, carrier, "ops21@example.com")
        policy = AutopilotPolicy(
            carrier_id=carrier.id, enabled=True, claim_autopilot_enabled=True
        )

        # Teach the ladder: ten human routings of this subtype to the same person.
        for _ in range(10):
            await pattern_service.record_action(
                db,
                carrier_id=carrier.id,
                category=MessageCategory.dispatch,
                subtype="rate-confirmation",
                action_type=AutopilotActionType.route,
                destination=f"user:{ops.id}",
                performed_by=AutopilotActor.human,
                policy=policy,
            )
        rule = await pattern_service.get_rule(
            db, carrier.id, f"dispatch:rate-confirmation:route:user:{ops.id}"
        )
        assert rule.status is AutopilotRuleStatus.active

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "autopilot"
        assert result.actions_taken == ["route"]
        await db.refresh(conversation)
        assert conversation.assignee_id == ops.id

        # The action event carries what undo needs to put it back.
        event = (
            await db.exec(
                select(AutopilotActionEvent).where(
                    AutopilotActionEvent.ran_from_rule.is_(True)
                )
            )
        ).first()
        assert event.performed_by is AutopilotActor.molly
        assert event.result["assignee_id"] == ops.id
        assert event.result["previous_assignee_id"] is None
        assert event.in_grace_window is True

    async def test_a_rule_naming_an_outsider_does_not_route(self, db: AsyncSession):
        # The destination on a rule outlives the membership it was approved
        # under, and it can also have been seeded from a request body. Either
        # way, assigning this carrier's conversation to somebody who is not on
        # this carrier is a tenant leak, so execution re-checks and falls back
        # to the queue.
        carrier, conversation, message = await _setup(db, "6660026")
        other = Client(name="Someone Else", usdot_number="6660027")
        await other.save(db)
        outsider = await _member(db, other, "outsider@example.com")
        policy = AutopilotPolicy(
            carrier_id=carrier.id, enabled=True, claim_autopilot_enabled=True
        )
        for _ in range(10):
            await pattern_service.record_action(
                db,
                carrier_id=carrier.id,
                category=MessageCategory.dispatch,
                subtype="rate-confirmation",
                action_type=AutopilotActionType.route,
                destination=f"user:{outsider.id}",
                performed_by=AutopilotActor.human,
                policy=policy,
            )
        rule = await pattern_service.get_rule(
            db, carrier.id, f"dispatch:rate-confirmation:route:user:{outsider.id}"
        )
        assert rule.status is AutopilotRuleStatus.active

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        assert result.actions_taken == []
        await db.refresh(conversation)
        assert conversation.assignee_id is None

    async def test_a_suggested_rule_does_not_act(self, db: AsyncSession):
        carrier, conversation, message = await _setup(db, "6660022")
        policy = AutopilotPolicy(
            carrier_id=carrier.id, enabled=True, claim_autopilot_enabled=True
        )
        for _ in range(5):
            await pattern_service.record_action(
                db,
                carrier_id=carrier.id,
                category=MessageCategory.dispatch,
                subtype="rate-confirmation",
                action_type=AutopilotActionType.route,
                destination="user:7",
                performed_by=AutopilotActor.human,
                policy=policy,
            )

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "suggest"
        assert result.actions_taken == []
        await db.refresh(conversation)
        assert conversation.assignee_id is None

    async def test_a_low_confidence_message_is_not_routed_by_an_active_rule(
        self, db: AsyncSession
    ):
        # The floor is absolute: a promoted rule cannot rescue a message the
        # classifier said it could not read.
        carrier, conversation, message = await _setup(db, "6660023")
        policy = AutopilotPolicy(
            carrier_id=carrier.id, enabled=True, claim_autopilot_enabled=True
        )
        for _ in range(10):
            await pattern_service.record_action(
                db,
                carrier_id=carrier.id,
                category=MessageCategory.dispatch,
                subtype="rate-confirmation",
                action_type=AutopilotActionType.route,
                destination="user:7",
                performed_by=AutopilotActor.human,
                policy=policy,
            )

        with _patched(_verdict(confidence=0.5)):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        await db.refresh(conversation)
        assert conversation.assignee_id is None

    async def test_an_unresolvable_destination_falls_back_to_the_queue(
        self, db: AsyncSession
    ):
        # A role-destination rule with no resolved user would silently drop the
        # message if it "acted"; it must land in the queue instead.
        carrier, conversation, message = await _setup(db, "6660024")
        policy = AutopilotPolicy(
            carrier_id=carrier.id, enabled=True, claim_autopilot_enabled=True
        )
        for _ in range(10):
            await pattern_service.record_action(
                db,
                carrier_id=carrier.id,
                category=MessageCategory.dispatch,
                subtype="rate-confirmation",
                action_type=AutopilotActionType.route,
                destination="role:dispatch",
                performed_by=AutopilotActor.human,
                policy=policy,
            )

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        assert result.actions_taken == []
        await db.refresh(conversation)
        assert conversation.assignee_id is None


# ──────────────────────────────────────────────
# Claims handoff
# ──────────────────────────────────────────────


class TestClaimsHandoff:
    async def test_a_claim_notice_reaches_the_claim_autopilot(self, db: AsyncSession):
        _c, _conv, message = await _setup(db, "6660030")
        verdict = _verdict(
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            claim=ClaimFields(claim_number="CLM-500"),
        )
        with (
            _patched(verdict),
            patch(
                "src.services.autopilot.claim_autopilot.escalate_claim_deadline",
                new=AsyncMock(return_value=1),
            ),
        ):
            result = await triage_service.triage_message(db, message_id=message.id)

        # Bootstrap: no ladder history needed, because the deadline will not
        # wait for the tenth occurrence.
        assert result.disposition == "autopilot"
        assert "create_claim" in result.actions_taken
        assert result.claim_id is not None

    async def test_a_carrier_that_never_opted_in_is_not_even_read(
        self, db: AsyncSession
    ):
        """The state every existing carrier is in the moment this deploys.

        No config row at all — nobody has been to the settings page. Molly does
        not read the message, and that is the change: she used to classify it
        and queue the reading, which cost a model call and a metered usage row
        per message on every carrier who had never asked for the feature.

        What it costs is the head start. A manual action is recorded against a
        classification, so a carrier with none has an empty triage queue and
        nothing for its operators to record against — the ladder starts from
        zero on the day they opt in rather than arriving already built. That is
        the trade the rollout precondition asks for: the alternative bills
        every carrier from the day the code deploys.
        """
        _c, _conv, message = await _setup(db, "6660033", autopilot=False)
        verdict = _verdict(
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            claim=ClaimFields(claim_number="CLM-503"),
        )
        with _patched(verdict) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == "autopilot_carrier_not_allowlisted"
        assert result.classification_id is None
        assert result.claim_id is None
        assert result.actions_taken == []
        # The assertion the acceptance criterion is written against: the
        # classifier is the cost, so "no rows" has to mean "never called".
        classify.assert_not_awaited()

    async def test_claim_autopilot_can_be_switched_off_per_carrier(
        self, db: AsyncSession
    ):
        carrier, _conv, message = await _setup(db, "6660031")
        await config_service.upsert(db, carrier.id, {"claim_autopilot_enabled": False})
        verdict = _verdict(
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            claim=ClaimFields(claim_number="CLM-501"),
        )
        with _patched(verdict):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        assert result.claim_id is None
        # The message is still classified and queued — switching autopilot off
        # turns off acting, not reading.
        assert result.classification_id is not None

    async def test_a_carrier_who_switched_it_off_is_not_read(self, db: AsyncSession):
        """Allowlisted by ops, switched off by the carrier — still no read.

        The three gates are an AND, and this is the one the carrier controls.
        Turning it off has to stop the spending as well as the acting, or
        "off" bills them anyway.
        """
        carrier, _conv, message = await _setup(db, "6660032")
        await config_service.upsert(db, carrier.id, {"enabled": False})
        verdict = _verdict(
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            claim=ClaimFields(claim_number="CLM-502"),
        )
        with _patched(verdict) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == "autopilot_disabled_for_carrier"
        assert result.classification_id is None
        assert result.actions_taken == []
        classify.assert_not_awaited()

    async def test_claim_fields_are_flattened_for_the_claim_autopilot(
        self, db: AsyncSession
    ):
        _c, _conv, message = await _setup(db, "6660033")
        verdict = _verdict(
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            claim=ClaimFields(
                claim_number="CLM-600",
                claimant="Rivera Trucking",
                amount=25000,
                matter_type="cargo_damage",
            ),
        )
        with (
            _patched(verdict),
            patch(
                "src.services.autopilot.claim_autopilot.escalate_claim_deadline",
                new=AsyncMock(return_value=1),
            ),
        ):
            result = await triage_service.triage_message(db, message_id=message.id)

        row = await MessageClassification.find(db, result.classification_id)
        # One flat dict downstream, whatever the category.
        assert row.extracted_fields["claim_number"] == "CLM-600"
        assert row.extracted_fields["claimant"] == "Rivera Trucking"
        assert row.extracted_fields["matter_type"] == "cargo_damage"
        assert row.extracted_fields["summary"]

    async def test_a_safety_accident_report_also_opens_the_matter(
        self, db: AsyncSession
    ):
        """The report is the first notice of loss, whatever category it lands in.

        It carries no claim number and no deadline, and it is classified
        ``safety`` — none of which stops it opening the file it describes.
        """
        from datetime import date, timedelta

        from fleetmule_core.models.driver import Driver

        from src.services.autopilot.classifier import ExtractedField

        carrier, _conv, message = await _setup(db, "6660040")
        driver = Driver(client_id=carrier.id, first_name="John", last_name="Max")
        await driver.save(db)
        verdict = _verdict(
            category=MessageCategory.safety,
            subtype="accident-report",
            confidence=0.9,
        ).model_copy(
            update={
                "fields": [
                    ExtractedField(name="driver_name", value="john Max"),
                    ExtractedField(name="unit_number", value="U-100"),
                    ExtractedField(
                        name="inspection_date",
                        value=(date.today() - timedelta(days=2)).isoformat(),
                    ),
                ]
            }
        )
        with (
            _patched(verdict),
            patch(
                "src.services.autopilot.claim_autopilot.escalate_claim_deadline",
                new=AsyncMock(return_value=1),
            ),
        ):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "autopilot"
        assert "create_claim" in result.actions_taken
        assert result.claim_id is not None

    async def test_a_learned_rule_still_fires_alongside_the_claim(
        self, db: AsyncSession
    ):
        """Opening the matter must not switch the ladder off for the subtype.

        An accident report opens the claim *and* still gets routed wherever this
        carrier has taught Molly to route accident reports.
        """
        from datetime import date, timedelta

        from src.services.autopilot.classifier import ExtractedField

        carrier, conversation, message = await _setup(db, "6660041")
        ops = await _member(db, carrier, "ops41@example.com")
        policy = AutopilotPolicy(
            carrier_id=carrier.id, enabled=True, claim_autopilot_enabled=True
        )
        for _ in range(10):
            await pattern_service.record_action(
                db,
                carrier_id=carrier.id,
                category=MessageCategory.safety,
                subtype="accident-report",
                action_type=AutopilotActionType.route,
                destination=f"user:{ops.id}",
                performed_by=AutopilotActor.human,
                policy=policy,
            )

        verdict = _verdict(
            category=MessageCategory.safety,
            subtype="accident-report",
            confidence=0.9,
        ).model_copy(
            update={
                "fields": [
                    ExtractedField(name="unit_number", value="U-100"),
                    ExtractedField(
                        name="inspection_date",
                        value=(date.today() - timedelta(days=2)).isoformat(),
                    ),
                ]
            }
        )
        with (
            _patched(verdict),
            patch(
                "src.services.autopilot.claim_autopilot.escalate_claim_deadline",
                new=AsyncMock(return_value=1),
            ),
        ):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert "create_claim" in result.actions_taken
        assert "route" in result.actions_taken
        await db.refresh(conversation)
        assert conversation.assignee_id == ops.id
        # The claim path decided this one; the filing rule does not downgrade it.
        assert result.disposition == "autopilot"


# ──────────────────────────────────────────────
# file_document (§8) — the "MVR → DQ file" case
# ──────────────────────────────────────────────


class TestDocumentFiling:
    """The PRD's own example of a repeated judgment call.

    Entity resolution is the risky half and fails closed: a drug test result
    filed against the wrong driver lands a false positive in a
    DOT-inspectable file that nothing will flag.
    """

    async def _teach_filing_rule(self, db, carrier, subtype="mvr-result"):
        from fleetmule_core.models.autopilot import AutopilotPatternRule

        policy = AutopilotPolicy(
            carrier_id=carrier.id, enabled=True, claim_autopilot_enabled=True
        )
        for _ in range(10):
            await pattern_service.record_action(
                db,
                carrier_id=carrier.id,
                category=MessageCategory.driver_qualification,
                subtype=subtype,
                action_type=AutopilotActionType.file_document,
                destination="none",
                performed_by=AutopilotActor.human,
                policy=policy,
            )
        rule = await pattern_service.get_rule(
            db,
            carrier.id,
            f"driver_qualification:{subtype}:file_document:none",
        )
        assert rule.status is AutopilotRuleStatus.active
        assert isinstance(rule, AutopilotPatternRule)
        return rule

    async def _with_attachment(self, db, message):
        message.content_attributes = {
            "attachments": [{"attachment_id": "att-1", "filename": "mvr.pdf"}],
            "agentmail_inbox_id": "ib-1",
            "agentmail_message_id": "msg-1",
        }
        await message.save(db)

    def _dq_verdict(self, driver_name="Marcus Webb"):
        from src.services.autopilot.classifier import ExtractedField

        out = _verdict(
            category=MessageCategory.driver_qualification, subtype="mvr-result"
        )
        return out.model_copy(
            update={"fields": [ExtractedField(name="driver_name", value=driver_name)]}
        )

    async def test_files_the_attachment_to_the_resolved_driver(self, db: AsyncSession):
        from fleetmule_core.models.document import EntityDocument, EntityType
        from fleetmule_core.models.driver import Driver

        carrier, _conv, message = await _setup(db, "6660040")
        driver = Driver(client_id=carrier.id, first_name="Marcus", last_name="Webb")
        await driver.save(db)
        await self._teach_filing_rule(db, carrier)
        await self._with_attachment(db, message)

        with (
            _patched(self._dq_verdict()),
            patch(
                "src.services.autopilot.document_filing.fetch_email_attachment_bytes",
                new=AsyncMock(
                    return_value=(b"%PDF-1.4 fake", "application/pdf", "mvr.pdf")
                ),
            ),
            patch("src.services.autopilot.document_filing.get_s3_service") as s3,
        ):
            s3.return_value.upload_file.return_value = True
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "autopilot"
        assert result.actions_taken == ["file_document"]
        assert result.document_id is not None

        doc = await EntityDocument.find(db, result.document_id)
        assert doc.entity_type is EntityType.driver
        assert doc.entity_id == driver.id
        assert doc.document_type == "MVR"
        # Molly can put the file in the right place; it cannot decide the
        # driver passed.
        assert doc.status.value == "pending_review"

    async def test_an_ambiguous_driver_name_files_nothing(self, db: AsyncSession):
        from fleetmule_core.models.document import EntityDocument
        from fleetmule_core.models.driver import Driver

        carrier, _conv, message = await _setup(db, "6660041")
        for _ in range(2):
            await Driver(
                client_id=carrier.id, first_name="Marcus", last_name="Webb"
            ).save(db)
        await self._teach_filing_rule(db, carrier)
        await self._with_attachment(db, message)

        with _patched(self._dq_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        # Falls back to the queue rather than guessing which Marcus Webb.
        assert result.disposition == "manual"
        assert result.actions_taken == []
        assert result.document_id is None
        assert (await db.exec(select(EntityDocument))).first() is None

    async def test_an_unknown_driver_files_nothing(self, db: AsyncSession):
        carrier, _conv, message = await _setup(db, "6660042")
        await self._teach_filing_rule(db, carrier)
        await self._with_attachment(db, message)

        with _patched(self._dq_verdict(driver_name="Nobody Here")):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        assert result.document_id is None

    async def test_a_wildcard_name_does_not_match_a_driver(self, db: AsyncSession):
        """``%`` is a character in a name, not a pattern.

        The name is extracted from an inbound message by an LLM, so a sender can
        put anything in it. Under ``ILIKE`` a name of "% %" matches every driver
        on the carrier, and the two-row probe then files an MVR or a drug-test
        result against whichever one came back first — a false positive in a
        DOT-inspectable file, chosen at random. Matching on equality means such
        a name simply matches nobody.
        """
        from fleetmule_core.models.document import EntityDocument
        from fleetmule_core.models.driver import Driver

        carrier, _conv, message = await _setup(db, "6660044")
        await Driver(client_id=carrier.id, first_name="Marcus", last_name="Webb").save(
            db
        )
        await self._teach_filing_rule(db, carrier)
        await self._with_attachment(db, message)

        with _patched(self._dq_verdict(driver_name="% %")):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        assert result.document_id is None
        assert (await db.exec(select(EntityDocument))).first() is None

    async def test_a_single_char_wildcard_does_not_match_a_driver(
        self, db: AsyncSession
    ):
        # ``_`` is the other ILIKE metacharacter, and it is far likelier to show
        # up in a real name field than ``%``.
        from fleetmule_core.models.driver import Driver

        carrier, _conv, message = await _setup(db, "6660045")
        await Driver(client_id=carrier.id, first_name="Marcus", last_name="Webb").save(
            db
        )
        await self._teach_filing_rule(db, carrier)
        await self._with_attachment(db, message)

        with _patched(self._dq_verdict(driver_name="M_____ W___")):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        assert result.document_id is None

    async def test_a_name_still_matches_case_insensitively(self, db: AsyncSession):
        # Equality, but not a stricter match than before: an all-caps name off a
        # scanned form still finds the driver.
        from fleetmule_core.models.document import EntityDocument, EntityType
        from fleetmule_core.models.driver import Driver

        carrier, _conv, message = await _setup(db, "6660046")
        driver = Driver(client_id=carrier.id, first_name="Marcus", last_name="Webb")
        await driver.save(db)
        await self._teach_filing_rule(db, carrier)
        await self._with_attachment(db, message)

        with (
            _patched(self._dq_verdict(driver_name="MARCUS WEBB")),
            patch(
                "src.services.autopilot.document_filing.fetch_email_attachment_bytes",
                new=AsyncMock(
                    return_value=(b"%PDF-1.4 fake", "application/pdf", "mvr.pdf")
                ),
            ),
            patch("src.services.autopilot.document_filing.get_s3_service") as s3,
        ):
            s3.return_value.upload_file.return_value = True
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.document_id is not None
        doc = await EntityDocument.find(db, result.document_id)
        assert doc.entity_type is EntityType.driver
        assert doc.entity_id == driver.id

    async def test_a_failed_download_leaves_no_empty_document(self, db: AsyncSession):
        from fleetmule_core.models.document import EntityDocument
        from fleetmule_core.models.driver import Driver

        carrier, _conv, message = await _setup(db, "6660043")
        await Driver(client_id=carrier.id, first_name="Marcus", last_name="Webb").save(
            db
        )
        await self._teach_filing_rule(db, carrier)
        await self._with_attachment(db, message)

        with (
            _patched(self._dq_verdict()),
            patch(
                "src.services.autopilot.document_filing.fetch_email_attachment_bytes",
                new=AsyncMock(side_effect=RuntimeError("provider down")),
            ),
        ):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.document_id is None
        # No shell document cluttering the driver's DQ file.
        assert (await db.exec(select(EntityDocument))).first() is None

    async def test_a_learned_filing_rule_is_not_executed_as_a_route(
        self, db: AsyncSession
    ):
        # The executor map must dispatch on the rule's own action. Running a
        # route here would assign the conversation to nobody in particular and
        # silently skip the filing the carrier actually approved.
        carrier, conversation, message = await _setup(db, "6660044")
        await self._teach_filing_rule(db, carrier)
        await self._with_attachment(db, message)

        with _patched(self._dq_verdict(driver_name="Nobody Here")):
            await triage_service.triage_message(db, message_id=message.id)

        await db.refresh(conversation)
        assert conversation.assignee_id is None


# ──────────────────────────────────────────────
# Each channel is read its own way
# ──────────────────────────────────────────────


class TestChannelsAreReadTheirOwnWay:
    """What the classifier is handed differs per channel.

    A call carries nothing in ``content`` — its text is the transcript written
    onto ``content_attributes`` minutes after the call is persisted — so reading
    it the way an email is read hands the model a placeholder.
    """

    async def _call(
        self,
        db: AsyncSession,
        carrier,
        conversation,
        *,
        dialogue: str,
        created_at=None,
    ) -> UcMessage:
        message = UcMessage(
            carrier_id=carrier.id,
            conversation_id=conversation.id,
            inbox_id=conversation.inbox_id,
            message_type="incoming",
            channel_type="phone_call",
            content_type="voice_call",
            content="Incoming call from +15551234567",
            content_attributes={
                "data": {"transcript": {"status": "ready", "dialogue": dialogue}}
            },
        )
        if created_at is not None:
            message.created_at = created_at
        await message.save(db)
        return message

    async def test_a_call_is_classified_from_its_transcript(self, db: AsyncSession):
        carrier, conversation, _email = await _setup(db, "6670001")
        call = await self._call(
            db,
            carrier,
            conversation,
            dialogue="Adjuster: this is about claim CLM-5510, we need the driver.",
        )

        with _patched(_verdict(category=MessageCategory.claims)) as classify:
            await triage_service.triage_message(db, message_id=call.id)

        body = classify.await_args.kwargs["body"]
        assert "CLM-5510" in body
        # Not the ring-time placeholder.
        assert "Incoming call from" not in body

    async def test_an_earlier_call_carries_into_the_thread_context(
        self, db: AsyncSession
    ):
        from datetime import UTC, datetime, timedelta

        carrier, conversation, email = await _setup(db, "6670002")
        await self._call(
            db,
            carrier,
            conversation,
            dialogue="Adjuster: we spoke about the Rivera collision.",
            created_at=datetime.now(UTC) - timedelta(hours=1),
        )

        with _patched(_verdict()) as classify:
            await triage_service.triage_message(db, message_id=email.id)

        context = classify.await_args.kwargs["thread_context"]
        assert "Rivera collision" in context
