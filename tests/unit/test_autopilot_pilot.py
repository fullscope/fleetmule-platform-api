"""The pilot gates: who Autopilot reads, and what it may do once it has.

Two questions, deliberately separate, and both answered by a list that is
empty by default.

``APP_AUTOPILOT_CARRIER_ALLOWLIST`` decides whether a message is read at all,
and reading is what costs — a model round-trip and a metered usage row per
inbound message. The acceptance criterion for that one is written in usage rows
rather than in call counts, so that is what these assert: a non-allowlisted
carrier produces none.

``APP_AUTOPILOT_LIVE_CARRIERS`` decides what happens after a read, and shadow
is what an allowlisted carrier gets until it is named there. That default is
the property most of these tests are really about: a carrier added to the pilot
and forgotten in the second list keeps classifying and stops, so a hurried edit
costs a measurement rather than an action on somebody's account.
"""

from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.autopilot import (
    AutopilotActionEvent,
    AutopilotActionStatus,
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
from fleetmule_core.models.usage_record import UsageRecord
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.services.autopilot import config_service, pattern_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, func, select

from src.services.autopilot import pilot, triage_service
from src.services.autopilot.classifier import ClaimFields, MessageTriageOutput
from src.services.unifiedchat_service.usage_tracking import (
    CATEGORY_UC_AUTOPILOT_TRIAGE,
)
from src.settings.settings import get_settings
from tests.conftest import give_carrier_access

# No ``pytestmark = pytest.mark.asyncio``: this repo runs ``asyncio_mode =
# auto``, so the coroutine tests are collected without it, and a module-level
# mark would be applied to the synchronous ones too — which pytest warns about,
# once per test.
_USAGE = {"input_tokens": 100, "output_tokens": 20, "model_spec": "test"}
_usdot = iter(range(7710001, 7719999))


@pytest.fixture(autouse=True)
def _empty_pilot(monkeypatch):
    """Both lists empty for every test, replaced rather than mutated.

    They are live objects on a cached settings instance, so a carrier added by
    one test would otherwise still be listed in the next.
    """
    monkeypatch.setattr(get_settings(), "AUTOPILOT_CARRIER_ALLOWLIST", set())
    monkeypatch.setattr(get_settings(), "AUTOPILOT_LIVE_CARRIERS", set())


async def _carrier_with_message(
    db: AsyncSession, *, enabled: bool = True
) -> tuple[Client, UcMessage]:
    carrier = Client(name="Pilot Carrier", usdot_number=str(next(_usdot)))
    await carrier.save(db)
    if enabled:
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
        message_type="incoming",
        content="Cargo arrived damaged, claim to follow. BOL 55123.",
    )
    await message.save(db)
    return carrier, message


def _verdict(
    *,
    category: MessageCategory = MessageCategory.dispatch,
    subtype: str = "rate-confirmation",
    claim: ClaimFields | None = None,
) -> MessageTriageOutput:
    return MessageTriageOutput(
        category=category,
        subtype=subtype,
        confidence=0.95,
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


async def _molly_events(db: AsyncSession, carrier_id: int) -> list:
    """Molly's own action events. The ladder's teaching actions are human."""
    return list(
        (
            await db.exec(
                select(AutopilotActionEvent).where(
                    AutopilotActionEvent.carrier_id == carrier_id,
                    col(AutopilotActionEvent.performed_by) == AutopilotActor.molly,
                )
            )
        ).all()
    )


async def _triage_usage_rows(db: AsyncSession, carrier_id: int) -> int:
    result = await db.exec(
        select(func.count())
        .select_from(UsageRecord)
        .where(
            UsageRecord.carrier_id == carrier_id,
            UsageRecord.category == CATEGORY_UC_AUTOPILOT_TRIAGE,
        )
    )
    raw = result.one()
    return int(raw[0] if isinstance(raw, tuple) else raw or 0)


class TestTheReadGate:
    """Three yeses, and each one alone must be able to say no."""

    async def test_a_non_allowlisted_carrier_costs_nothing(self, db: AsyncSession):
        """The acceptance criterion, measured the way it is written.

        The carrier has switched Autopilot on itself; ops has not put it in the
        pilot. That combination is the whole reason the allowlist exists — the
        toggle is on a page the carrier controls, and the bill arrives here.
        """
        carrier, message = await _carrier_with_message(db)

        with _patched(_verdict()) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == pilot.SKIP_NOT_ALLOWLISTED
        classify.assert_not_awaited()
        assert await _triage_usage_rows(db, carrier.id) == 0
        assert result.classification_id is None

    async def test_an_allowlisted_and_enabled_carrier_is_read(self, db: AsyncSession):
        """The other side of the gate: a gate that refuses everyone is not a
        gate, it is an outage."""
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)

        with _patched(_verdict()) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason is None
        classify.assert_awaited_once()
        assert result.classification_id is not None
        assert await _triage_usage_rows(db, carrier.id) == 1

    async def test_allowlisted_but_switched_off_by_the_carrier(self, db: AsyncSession):
        carrier, message = await _carrier_with_message(db, enabled=False)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)

        with _patched(_verdict()) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == pilot.SKIP_NOT_ENABLED_FOR_CARRIER
        classify.assert_not_awaited()
        assert await _triage_usage_rows(db, carrier.id) == 0

    async def test_the_platform_switch_still_outranks_both(
        self, db: AsyncSession, monkeypatch
    ):
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        monkeypatch.setattr(get_settings(), "AUTOPILOT_ENABLED", False)

        with _patched(_verdict()) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == pilot.SKIP_PLATFORM_DISABLED
        classify.assert_not_awaited()

    @pytest.mark.parametrize(
        ("platform_on", "allowlisted", "config_reads"),
        [(False, True, 0), (True, False, 0), (True, True, 1)],
    )
    async def test_the_config_row_is_read_only_past_the_free_gates(
        self, db: AsyncSession, monkeypatch, platform_on, allowlisted, config_reads
    ):
        """The platform switch and the allowlist cost nothing to ask; the
        carrier's own switch costs a query. Asked in that order, a read either
        free gate refuses pays for nothing. The last case is the other side: a
        gate that never resolved would never read the carrier's switch either.
        """
        carrier, message = await _carrier_with_message(db)
        monkeypatch.setattr(get_settings(), "AUTOPILOT_ENABLED", platform_on)
        if allowlisted:
            get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        resolve = AsyncMock(wraps=config_service.resolve)

        with _patched(_verdict()), patch.object(config_service, "resolve", resolve):
            await triage_service.triage_message(db, message_id=message.id)

        assert resolve.await_count == config_reads

    def test_the_three_refusals_are_told_apart(self):
        """Distinct strings because they are acted on by different people —
        collapsed into one reason, "we are not paying to read this carrier" and
        "this carrier has not asked for the feature" look identical in a log.

        It is also what makes the three tests above mean anything: each asserts
        against its own constant, so two constants sharing a value would let a
        gate fire the wrong branch and still pass.
        """
        assert (
            len(
                {
                    pilot.SKIP_PLATFORM_DISABLED,
                    pilot.SKIP_NOT_ALLOWLISTED,
                    pilot.SKIP_NOT_ENABLED_FOR_CARRIER,
                }
            )
            == 3
        )

    async def test_the_live_list_alone_never_authorises_a_read(self, db: AsyncSession):
        """The live list widens what happens *after* a read. Naming a carrier
        there and nowhere else must not be a way in — otherwise the list that
        grants the most also grants entry."""
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_LIVE_CARRIERS.add(carrier.id)

        with _patched(_verdict()) as classify:
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.skipped_reason == pilot.SKIP_NOT_ALLOWLISTED
        classify.assert_not_awaited()


class TestShadowIsTheDefault:
    """Being named once buys a read; acting has to be asked for separately.

    This is the property the two lists exist to give: a carrier added to the
    pilot and forgotten in the live list stays in shadow, so the cost of an
    edit made at speed is a lost measurement rather than an action on somebody
    else's account.
    """

    async def test_an_allowlisted_carrier_is_shadow_until_named_live(
        self, db: AsyncSession
    ):
        carrier, _message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)

        assert pilot.is_shadow(carrier.id) is True

        get_settings().AUTOPILOT_LIVE_CARRIERS.add(carrier.id)
        assert pilot.is_shadow(carrier.id) is False

    def test_an_empty_live_list_shadows_everyone(self):
        """The default an environment that never sets the variable runs."""
        assert get_settings().AUTOPILOT_LIVE_CARRIERS == set()
        assert pilot.is_shadow(1) is True
        assert pilot.is_shadow(999) is True

    def test_the_set_handed_to_sql_cannot_be_appended_to(self):
        """It is a field on a cached settings singleton.

        A caller that added to what this returns would widen the pilot for the
        whole process — every carrier read, every sweep escalated — silently,
        and until the next deploy.
        """
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(1)
        ids = pilot.pilot_carrier_ids()

        assert ids == {1}
        assert not hasattr(ids, "add")
        assert pilot.in_pilot(1) is True

    def test_in_pilot_is_the_one_definition_of_membership(self):
        """Public because a second path asks it — ``claim_sla`` checks it
        before escalating a claim deadline, and two spellings of "in the pilot"
        would be two answers."""
        assert pilot.in_pilot(1) is False

        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(1)
        assert pilot.in_pilot(1) is True
        # Membership is the read gate's first question too, so the two cannot
        # disagree about a carrier.
        assert (
            pilot.why_not_read(1, AutopilotPolicy(carrier_id=1, enabled=True)) is None
        )
        assert (
            pilot.why_not_read(2, AutopilotPolicy(carrier_id=2, enabled=True))
            == pilot.SKIP_NOT_ALLOWLISTED
        )


class TestShadowMode:
    async def _rule_at_occurrences(
        self, db: AsyncSession, carrier: Client, *, times: int
    ):
        """Teach the ladder *times* human routings of one subtype.

        With the default thresholds (5 and 10) that puts the rule at
        ``suggested`` for 5–9 and ``active`` at 10.
        """
        ops = User(
            email=f"ops{carrier.id}@example.com",
            first_name="Ops",
            last_name="Person",
            hashed_password="x",
            is_active=True,
            role=SystemRoleEnum.user,
        )
        await ops.save(db)
        await give_carrier_access(db, ops, carrier)
        policy = AutopilotPolicy(
            carrier_id=carrier.id, enabled=True, claim_autopilot_enabled=True
        )
        for _ in range(times):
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
        return await pattern_service.get_rule(
            db, carrier.id, f"dispatch:rate-confirmation:route:user:{ops.id}"
        )

    async def _active_rule(self, db: AsyncSession, carrier: Client):
        """A rule that has climbed all the way to ``active``.

        Shadow has to hold against the ladder's own answer, not merely against
        the absence of one: a carrier with no promoted rules would look exactly
        like shadow mode working while proving nothing. The assertion is what
        makes that true — reach the threshold by a different route and this
        stops rather than testing a ``learning`` rule quietly.
        """
        rule = await self._rule_at_occurrences(db, carrier, times=10)
        assert rule.status is AutopilotRuleStatus.active
        return rule

    async def test_an_active_rule_is_not_executed(self, db: AsyncSession):
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        await self._active_rule(db, carrier)

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.actions_taken == []
        # ``suggest``, not ``manual``: manual would claim Molly had nothing to
        # offer, and during shadow she usually does. That difference is the
        # measurement.
        assert result.disposition == "suggest"

    async def test_it_records_what_she_would_have_done(self, db: AsyncSession):
        """This row is the pilot's measurement — the classification says what
        she read, and this says what she would have done about it."""
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        await self._active_rule(db, carrier)

        with _patched(_verdict()):
            await triage_service.triage_message(db, message_id=message.id)

        events = (
            await db.exec(
                select(AutopilotActionEvent).where(
                    AutopilotActionEvent.carrier_id == carrier.id,
                    col(AutopilotActionEvent.performed_by) == AutopilotActor.molly,
                )
            )
        ).all()
        assert len(events) == 1, "the ten teaching actions are human, not Molly's"
        event = events[0]
        assert event.status is AutopilotActionStatus.suggested
        assert event.performed_by is AutopilotActor.molly
        assert event.action_type is AutopilotActionType.route
        assert event.ran_from_rule is False
        # The summary names what she would have done and *why the ladder let
        # her* — read off the disposition before the collapse. After it the
        # reason is just "shadow_mode:...", which the sentence already says,
        # and this string is projected to the model as well as shown to a
        # person.
        assert event.summary == "Shadow mode: would have run route (rule_active)."
        # The same two facts structurally, which is what the precision report
        # selects on — a report that grepped the sentence would break the first
        # time somebody reworded it.
        assert event.result == {"shadow": True, "intended_reason": "rule_active"}

    async def test_the_shadow_event_cannot_move_the_ladder(self, db: AsyncSession):
        """A shadow run must not promote the very rule it was stopped from
        running. Only ``executed`` and ``prepared`` count, and ``ran_from_rule``
        is False as well, so both guards would have to fail."""
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        rule = await self._active_rule(db, carrier)
        before = rule.occurrence_count

        with _patched(_verdict()):
            await triage_service.triage_message(db, message_id=message.id)

        await db.refresh(rule)
        assert rule.occurrence_count == before

    async def test_the_classification_is_still_written(self, db: AsyncSession):
        """Shadow reads; it just does not act. Without the classification there
        is nothing to measure precision against."""
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        rows = (
            await db.exec(
                select(MessageClassification).where(
                    MessageClassification.carrier_id == carrier.id
                )
            )
        ).all()
        assert len(rows) == 1
        assert result.classification_id == rows[0].id

    async def test_a_message_with_no_rule_reaches_no_shadow_branch(
        self, db: AsyncSession
    ):
        """The plain case: no ladder history, so ``_handle_generic`` returns
        before shadow is consulted at all."""
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "manual"
        assert await _molly_events(db, carrier.id) == []
        # The classification is still written — that is the half shadow keeps.
        assert result.classification_id is not None

    async def test_a_rule_that_only_suggests_records_nothing(self, db: AsyncSession):
        """The case the guard is actually for.

        A rule between the two thresholds is ``suggested``: the disposition is
        already non-acting, so shadow stopped nothing. Recording an event here
        would claim an offer that was never on the table — and a precision
        report built on these rows would count Molly as having proposed
        something the ladder had not yet let her propose.

        This is the one that reaches the branch. A message with *no* rule
        returns earlier, so it cannot tell the guard from its absence.
        """
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        rule = await self._rule_at_occurrences(db, carrier, times=6)
        assert rule.status is AutopilotRuleStatus.suggested

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "suggest"
        assert await _molly_events(db, carrier.id) == []

    async def test_a_claim_is_not_opened(self, db: AsyncSession):
        """The path that matters most, and the one the ladder cannot stop.

        ``create_claim`` is a bootstrap pattern: it acts on the *first*
        occurrence, with no ladder history, because a claim deadline will not
        wait for the tenth. So for a carrier that has switched claim autopilot
        on — which a pilot carrier has, or there is nothing to measure — shadow
        is what stands between them and a real claim record on their account.
        Every other path has to wait for a promoted rule first.
        """
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        verdict = _verdict(
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            claim=ClaimFields(claim_number="CLM-901"),
        )

        with _patched(verdict):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.claim_id is None
        assert result.actions_taken == []
        assert result.disposition == "suggest"

        events = await _molly_events(db, carrier.id)
        assert len(events) == 1
        assert events[0].action_type is AutopilotActionType.create_claim
        assert events[0].status is AutopilotActionStatus.suggested

    async def test_the_same_message_does_open_one_on_a_live_carrier(
        self, db: AsyncSession
    ):
        """The exemption's other side, and it is load-bearing here: if
        bootstrap did not act on this message anyway, the test above would pass
        with shadow mode doing nothing at all."""
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        get_settings().AUTOPILOT_LIVE_CARRIERS.add(carrier.id)
        verdict = _verdict(
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            claim=ClaimFields(claim_number="CLM-902"),
        )

        with _patched(verdict):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.claim_id is not None
        assert "create_claim" in result.actions_taken

    async def test_the_ladder_still_learns_from_the_humans(self, db: AsyncSession):
        """Shadow stops *Molly* acting. It must not stop the operators.

        This is the half the pilot is actually measuring: a shadow carrier's
        team keeps triaging by hand, every one of those calls feeds the ladder,
        and after two weeks the rules that would have fired are visible next to
        Molly's suggestions. A shadow mode that also froze the ladder would
        produce two weeks of nothing to compare.
        """
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        classification = await db.get(MessageClassification, result.classification_id)
        _event, rule, _transition = await triage_service.record_manual_action(
            db,
            carrier_id=carrier.id,
            classification=classification,
            action_type=AutopilotActionType.route,
            destination="user:1",
            user_id=1,
        )

        # The human's action counts, on a carrier Molly may not act on.
        assert rule.occurrence_count == 1

    async def test_a_live_carrier_still_acts(self, db: AsyncSession):
        """The exemption's other side. Shadow applying to everyone regardless
        of the live list would look exactly like shadow mode working."""
        carrier, message = await _carrier_with_message(db)
        get_settings().AUTOPILOT_CARRIER_ALLOWLIST.add(carrier.id)
        get_settings().AUTOPILOT_LIVE_CARRIERS.add(carrier.id)
        await self._active_rule(db, carrier)

        with _patched(_verdict()):
            result = await triage_service.triage_message(db, message_id=message.id)

        assert result.disposition == "autopilot"
        assert result.actions_taken != []


class TestTheSuggestionPromptIsKeyed:
    """``autopilot_rule_suggested`` carries a dedup key, and it names the
    transition rather than the rule."""

    def _transition(
        self, *, to_status, occurrence_count: int, reason: str = "threshold_reached"
    ):
        from fleetmule_core.services.autopilot.pattern_service import LadderTransition

        return LadderTransition(
            pattern_rule_id=7,
            pattern_key="dispatch:rate-confirmation:route:user:3",
            from_status=AutopilotRuleStatus.learning,
            to_status=to_status,
            reason=reason,
            occurrence_count=occurrence_count,
        )

    async def _key_for(self, db, monkeypatch, transition) -> str:
        from src.services.autopilot import escalation

        seen: dict = {}

        async def _capture(**kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(
            escalation.notification_service,
            "notify_client_users_rbac",
            _capture,
        )
        await escalation.notify_rule_transition(
            db, carrier_id=42, transition=transition
        )
        return seen["dedup_key"]

    def test_the_send_really_takes_a_dedup_key(self):
        """The stub below accepts ``**kwargs``, so it would absorb a rename.

        This is the half that cannot: the keyword is fleetmule-core's, and a
        test built entirely on a permissive double would keep passing after the
        real parameter moved or went away.
        """
        import inspect

        from fleetmule_core.services import notification_service

        params = inspect.signature(
            notification_service.notify_client_users_rbac
        ).parameters
        assert "dedup_key" in params

    async def test_the_key_is_carrier_scoped(self, db: AsyncSession, monkeypatch):
        """``uq_user_notifications_dedup`` is unique per recipient, and one user
        can hold a role at several carriers — an unscoped key would deliver one
        carrier's prompt and silently swallow the other's."""
        key = await self._key_for(
            db,
            monkeypatch,
            self._transition(
                to_status=AutopilotRuleStatus.suggested, occurrence_count=5
            ),
        )
        # Spelled out rather than matched on a substring: ``":42:"`` would also
        # be satisfied by a rule id or an occurrence count that happened to be
        # 42, which is the reading that lets an unscoped key pass.
        assert key == "autopilot_rule:42:7:autopilot_rule_suggested:5"

    async def test_the_next_rung_is_a_different_key(
        self, db: AsyncSession, monkeypatch
    ):
        """The ladder re-prompts as the count climbs (5, 7, 9). A key naming
        only the rule would announce a pattern once in its life."""
        at_five = await self._key_for(
            db,
            monkeypatch,
            self._transition(
                to_status=AutopilotRuleStatus.suggested, occurrence_count=5
            ),
        )
        at_seven = await self._key_for(
            db,
            monkeypatch,
            self._transition(
                to_status=AutopilotRuleStatus.suggested, occurrence_count=7
            ),
        )
        assert at_five != at_seven

    async def test_a_redelivery_of_the_same_transition_collapses(
        self, db: AsyncSession, monkeypatch
    ):
        """A retried Celery task, or a second triage of the same message."""
        first = await self._key_for(
            db,
            monkeypatch,
            self._transition(
                to_status=AutopilotRuleStatus.suggested, occurrence_count=5
            ),
        )
        again = await self._key_for(
            db,
            monkeypatch,
            self._transition(
                to_status=AutopilotRuleStatus.suggested, occurrence_count=5
            ),
        )
        assert first == again

    async def test_a_demotion_is_keyed_on_what_it_says(
        self, db: AsyncSession, monkeypatch
    ):
        """A demotion is selected by ``reason``, not by the status it lands on,
        so the key reads the event type rather than ``to_status`` — otherwise
        two different things said about one rule could share a key."""
        key = await self._key_for(
            db,
            monkeypatch,
            self._transition(
                to_status=AutopilotRuleStatus.paused,
                occurrence_count=12,
                reason="demoted_after_repeated_overrides",
            ),
        )

        assert key == "autopilot_rule:42:7:autopilot_rule_demoted:12"

    async def test_activation_is_not_the_same_key_as_suggestion(
        self, db: AsyncSession, monkeypatch
    ):
        """Two different things to say about one rule at one count."""
        suggested = await self._key_for(
            db,
            monkeypatch,
            self._transition(
                to_status=AutopilotRuleStatus.suggested, occurrence_count=10
            ),
        )
        activated = await self._key_for(
            db,
            monkeypatch,
            self._transition(to_status=AutopilotRuleStatus.active, occurrence_count=10),
        )
        assert suggested != activated


class TestNothingUndoesWhatWasNotDone:
    """The undo path refuses a shadow event, and the two lists say so together.

    ``undo._ACTED_STATUSES`` and ``pattern_service._COUNTABLE_STATUSES`` are
    the same distinction a layer apart — "something happened" and "it counts
    toward the ladder" — kept in two repos with nothing linking them. If this
    fails, the two have drifted and the question to ask is which one moved: a
    status that counts but did not act would let an undo demote a rule over
    nothing, and one that acted but does not count would refuse an undo the
    operator needs.
    """

    def test_the_two_lists_agree(self):
        from fleetmule_core.services.autopilot import pattern_service

        from src.services.autopilot import undo

        assert set(undo._ACTED_STATUSES) == set(  # noqa: SLF001
            pattern_service._COUNTABLE_STATUSES  # noqa: SLF001
        )


class TestShadowedDisposition:
    """``pilot.shadowed`` on its own — the collapse every executor relies on."""

    def _disposition(self, mode):
        from fleetmule_core.models.autopilot import AutopilotRiskTier
        from fleetmule_core.services.autopilot.pattern_service import Disposition

        return Disposition(
            mode=mode,
            tier=AutopilotRiskTier.a,
            pattern_key="dispatch:rate-confirmation:route:user:1",
            rule=None,
            reason="rule_active",
        )

    @pytest.mark.parametrize("mode", ["autopilot", "prepare"])
    def test_an_acting_mode_collapses_to_suggest(self, mode):
        out = pilot.shadowed(self._disposition(mode))
        assert out.mode == "suggest"
        assert out.acts is False

    @pytest.mark.parametrize("mode", ["manual", "suggest"])
    def test_a_non_acting_mode_is_left_alone(self, mode):
        original = self._disposition(mode)
        assert pilot.shadowed(original) is original

    def test_the_reason_says_what_stopped_it(self):
        """Leaving the original would put "rule_active" on a run that did
        nothing — the log saying something that did not happen."""
        out = pilot.shadowed(self._disposition("autopilot"))
        assert out.reason == "shadow_mode:rule_active"


class TestSettingsParsing:
    """An operator writes ``62,17`` in an ECS task definition, not JSON."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("62,17", {62, 17}),
            ("62, 17", {62, 17}),
            ("[62, 17]", {62, 17}),
            ("62", {62}),
            ("", set()),
            ("   ", set()),
        ],
    )
    def test_both_forms_parse(self, raw, expected, monkeypatch):
        from src.settings.settings import Settings

        monkeypatch.setenv("APP_AUTOPILOT_CARRIER_ALLOWLIST", raw)
        assert Settings().AUTOPILOT_CARRIER_ALLOWLIST == expected

    @pytest.mark.parametrize(
        "field", ["AUTOPILOT_CARRIER_ALLOWLIST", "AUTOPILOT_LIVE_CARRIERS"]
    )
    def test_unset_is_empty_which_means_no_carrier(self, field, monkeypatch):
        """Both fail closed, and in the same direction.

        The opposite reading — empty means unrestricted — would turn the
        rollout precondition into a no-op on the allowlist, and put every
        allowlisted carrier straight into production on the live list, the
        first time somebody forgot a variable.
        """
        from src.settings.settings import Settings

        monkeypatch.delenv(f"APP_{field}", raising=False)
        assert getattr(Settings(), field) == set()

    def test_the_live_list_takes_the_comma_form_too(self, monkeypatch):
        from src.settings.settings import Settings

        monkeypatch.setenv("APP_AUTOPILOT_LIVE_CARRIERS", "62, 17")
        assert Settings().AUTOPILOT_LIVE_CARRIERS == {62, 17}

    def test_a_dotenv_file_takes_both_forms_too(self, tmp_path, monkeypatch):
        """``.env.example`` documents the comma form, and a ``.env`` is read by
        a different settings source from ``os.environ``.

        ``NoDecode`` has to reach that one as well, and whether it does is a
        fact about pydantic-settings rather than about this validator — which
        is exactly the kind of thing an upgrade changes quietly.
        """
        from src.settings.settings import Settings

        monkeypatch.delenv("APP_AUTOPILOT_CARRIER_ALLOWLIST", raising=False)
        monkeypatch.delenv("APP_AUTOPILOT_LIVE_CARRIERS", raising=False)
        env = tmp_path / ".env"
        env.write_text(
            "APP_AUTOPILOT_CARRIER_ALLOWLIST=62,17\nAPP_AUTOPILOT_LIVE_CARRIERS=[17]\n"
        )

        loaded = Settings(_env_file=str(env))

        assert loaded.AUTOPILOT_CARRIER_ALLOWLIST == {62, 17}
        assert loaded.AUTOPILOT_LIVE_CARRIERS == {17}

    @pytest.mark.parametrize("raw", ["62,sixty-two", "[62,", "62;17"])
    def test_an_unparseable_entry_refuses_to_boot(self, raw, monkeypatch):
        """Loudly, rather than by quietly dropping the entry.

        A parser that skipped what it could not read would take a carrier out
        of the pilot with a log line as the only evidence, on the deploy where
        somebody was trying to put them in it.
        """
        from src.settings.settings import Settings

        monkeypatch.setenv("APP_AUTOPILOT_CARRIER_ALLOWLIST", raw)
        with pytest.raises(ValidationError):
            Settings()
