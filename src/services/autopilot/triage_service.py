"""Triage orchestrator — the front door every inbound message passes through.

This is the layer that turns "a message arrived" into "the right thing
happened", and it is deliberately thin: each step it coordinates lives
somewhere it can be tested on its own.

    ingest → classify → persist verdict → ask the decision engine → act → log

What it owns is the *order* and the *guards*:

* Nothing is read until three switches agree — the platform's, the pilot
  allowlist's and the carrier's own. See ``autopilot.pilot``, which owns that
  question and the reason each one exists. Reading costs a model call and a
  metered usage row per message, so the check sits *above* ``classify_message``
  rather than anywhere downstream of it: a gate below that call stops the
  action and still pays for the read.
* An allowlisted carrier is read and **not** acted on unless it is also named
  in ``APP_AUTOPILOT_LIVE_CARRIERS``. Shadow is the default: every disposition
  that would act collapses to ``suggest``, and what she would have done is
  recorded as a ``suggested`` action event — the row a precision report
  compares against what the human actually did.
* Only inbound, content-bearing messages are triaged. An operator's own reply is
  already covered by the conversation-analysis pass, and re-triaging it would
  double-count every pattern.
* Classification is persisted before any action is taken, so a message that
  fails downstream still shows up in the queue with Molly's reading of it.
* The decision engine — not this module — decides whether to act. Every action
  is preceded by ``resolve_disposition`` and followed by an action event, which
  is what makes the ladder learn and the activity log complete.
* Claims hand off wholesale to ``claim_autopilot``, which runs the multi-step
  workflow (§9). Everything else takes the generic single-action path.

The commit boundary belongs to the Celery task that calls ``triage_message``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import structlog
from fleetmule_core.models.autopilot import (
    AutopilotActionEvent,
    AutopilotActionStatus,
    AutopilotActionType,
    AutopilotActor,
    AutopilotPatternRule,
    MessageCategory,
    MessageClassification,
)
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services.autopilot import config_service, pattern_service, taxonomy
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from sqlalchemy import case
from sqlmodel import col, desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.autopilot import claim_autopilot, document_filing, pilot
from src.services.autopilot.attachments import message_attachment_names
from src.services.autopilot.classifier import (
    ClassificationError,
    MessageTriageOutput,
    classify_message,
)
from src.services.autopilot.escalation import notify_rule_transition
from src.services.autopilot.membership import is_carrier_member
from src.services.autopilot.message_body import render_message_body
from src.services.unifiedchat_service.usage_tracking import (
    track_autopilot_triage_tokens,
)

logger = structlog.get_logger(__name__)

__all__ = ["TriageResult", "record_manual_action", "triage_message"]

#: How many earlier messages of the thread are shown to the classifier. Enough
#: to tell "new claim" from "reply about a claim", not enough to re-read the
#: whole history on every message.
_THREAD_CONTEXT_MESSAGES = 4
_THREAD_CONTEXT_CHARS = 400

#: How many of the carrier's previously-used subtypes are offered back to the
#: classifier as preferred slugs. This is what keeps subtypes stable, which is
#: what makes the ladder able to count anything at all.
_KNOWN_SUBTYPE_LIMIT = 40

#: Non-claims subtypes that still open a claim matter. An accident report is the
#: first notice of loss whichever category the classifier files it under, and
#: the same crash routinely arrives twice — once as the driver's report tagged
#: ``safety``, once as the insurer's acknowledgement tagged ``claims``. Sending
#: both down the claim path is what lets the second one match the first instead
#: of opening a duplicate matter.
_MATTER_OPENING_SUBTYPES = frozenset({"accident-report"})


@dataclass
class TriageResult:
    """Outcome of triaging one message, for the log and the caller's event."""

    classification_id: int | None = None
    category: str = MessageCategory.unclassified.value
    subtype: str = "unknown"
    confidence: float = 0.0
    disposition: str = "manual"
    actions_taken: list[str] = field(default_factory=list)
    claim_id: int | None = None
    task_id: int | None = None
    document_id: int | None = None
    escalated: bool = False
    skipped_reason: str | None = None


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────


async def triage_message(
    db: AsyncSession,
    *,
    message_id: int,
    dispatcher: UcEventDispatcher | None = None,
) -> TriageResult:
    """Classify one message and act on it as far as policy allows."""
    result = TriageResult()

    message = await UcMessage.find(db, message_id)
    if message is None:
        result.skipped_reason = "message_not_found"
        return result

    if message.message_type != "incoming":
        # Outgoing operator replies and system activity markers are not triage
        # input: the conversation-analysis pass already reads outgoing content
        # for commitments, and counting them here would inflate every pattern.
        result.skipped_reason = "not_incoming"
        return result

    conversation = await UcConversation.find(db, message.conversation_id)
    if conversation is None:
        result.skipped_reason = "conversation_not_found"
        return result

    carrier_id = message.carrier_id or conversation.carrier_id
    if carrier_id is None:
        # The platform (NULL-carrier) inbox has no carrier to scope rules,
        # tasks, claims or notifications to.
        result.skipped_reason = "no_carrier"
        return result

    # Every gate is checked here, *before* ``classify_message``, because that
    # call is the cost — a Gemini round-trip plus a metered
    # ``uc_autopilot_triage`` row per message. A gate anywhere downstream stops
    # the action and still pays for the read, which is precisely the billing
    # exposure the pilot precondition exists to close.
    #
    # The listener already refuses to enqueue for a carrier outside the pilot,
    # so what still reaches here is a task queued before a switch was flipped,
    # a carrier ops allowlisted that has not turned its own switch on yet, or a
    # future caller reaching the service directly. That is what keeps the log
    # line below from being one INFO per inbound message per unpiloted carrier:
    # those messages are refused before a task is ever queued, and the few that
    # do land here are each a pilot-setup fact somebody wants to see.
    #
    # The carrier's config is resolved inside that call and only past the free
    # gates, so a read refused by the platform switch or the allowlist costs no
    # query either.
    skip, policy = await pilot.resolve_for_read(db, carrier_id)
    if skip is not None:
        logger.info(
            "autopilot_triage_skipped",
            carrier_id=carrier_id,
            message_id=message_id,
            reason=skip,
        )
        result.skipped_reason = skip
        return result

    shadow = pilot.is_shadow(carrier_id)

    try:
        verdict, usage = await classify_message(
            body=render_message_body(message),
            channel=message.channel_type or "unknown",
            sender=_sender_label(message),
            subject=_subject(message),
            attachments=message_attachment_names(message),
            thread_context=await _thread_context(db, conversation.id, message.id),
            known_subtypes=await _known_subtypes(db, carrier_id),
            today=datetime.now(UTC).date(),
        )
    except ClassificationError as exc:
        # A classification failure must never swallow the message. It is already
        # in the inbox; leave it for a human and let Celery retry the reading.
        logger.warning(
            "autopilot_triage_classification_failed",
            carrier_id=carrier_id,
            message_id=message_id,
            error=str(exc),
        )
        raise

    classification = await _persist_classification(
        db,
        carrier_id=carrier_id,
        message=message,
        conversation=conversation,
        verdict=verdict,
        policy=policy,
    )
    result.classification_id = classification.id
    result.category = classification.category.value
    result.subtype = classification.subtype
    result.confidence = classification.confidence

    await _track_usage(
        db,
        carrier_id=carrier_id,
        conversation=conversation,
        message=message,
        usage=usage,
    )

    opens_matter = _opens_a_matter(classification)
    if opens_matter:
        await _handle_claims(
            db,
            carrier_id=carrier_id,
            message=message,
            conversation=conversation,
            classification=classification,
            policy=policy,
            result=result,
            shadow=shadow,
        )

    # A message that opened a matter can still have a learned rule of its own —
    # an accident report opens the claim *and* gets filed wherever this carrier
    # files accident reports. Only the claims category is exempt, because it
    # never had a generic path to begin with. Skipping this would quietly
    # switch off the ladder for every subtype routed onto the claim spine.
    if not opens_matter or classification.category is not MessageCategory.claims:
        await _handle_generic(
            db,
            carrier_id=carrier_id,
            message=message,
            conversation=conversation,
            classification=classification,
            policy=policy,
            result=result,
            set_disposition=not opens_matter,
            shadow=shadow,
        )

    if dispatcher is not None:
        await _dispatch(dispatcher, carrier_id, conversation, result)

    logger.info(
        "autopilot_triage_processed",
        carrier_id=carrier_id,
        message_id=message_id,
        conversation_id=conversation.id,
        category=result.category,
        subtype=result.subtype,
        confidence=result.confidence,
        disposition=result.disposition,
        shadow=shadow,
        actions=result.actions_taken,
        claim_id=result.claim_id,
        escalated=result.escalated,
    )
    return result


# ──────────────────────────────────────────────
# Category handlers
# ──────────────────────────────────────────────


def _opens_a_matter(classification: MessageClassification) -> bool:
    """Does this message belong on the incident/claim spine?

    Every claims-category message does, plus the handful of subtypes elsewhere
    that describe a loss event (see ``_MATTER_OPENING_SUBTYPES``). The claim
    workflow itself decides whether that means opening a matter or continuing
    one — this only decides which spine reads the message.
    """
    if classification.category is MessageCategory.claims:
        return True
    return classification.subtype in _MATTER_OPENING_SUBTYPES


async def _handle_claims(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    conversation: UcConversation,
    classification: MessageClassification,
    policy: AutopilotPolicy,
    result: TriageResult,
    shadow: bool,
) -> None:
    """Route a message about a loss event into the full claim workflow.

    The disposition check still runs, and still governs: a carrier with claim
    autopilot switched off, or a message under the confidence floor, gets a
    queue entry and nothing else. What is different here is only that a
    *passing* message does not have to wait for the ladder — ``create_claim`` is
    a bootstrap pattern (see ``taxonomy.BOOTSTRAP_PATTERNS``).

    The disposition is resolved under the message's *own* category, not a
    hardcoded ``claims``: a safety accident report arriving here still counts
    toward the safety ladder, so an operator reading the rules sees the pattern
    under the category the message was actually classified as.

    *shadow* carries no default, so a caller cannot omit it. A default of False
    would fail open — the one mistake here opens a real claim on a carrier the
    pilot is supposed to be only measuring.
    """
    disposition = await pattern_service.resolve_disposition(
        db,
        carrier_id=carrier_id,
        category=classification.category,
        subtype=classification.subtype,
        action_type=AutopilotActionType.create_claim,
        confidence=classification.confidence,
        policy=policy,
        allow_bootstrap=policy.claim_autopilot_enabled,
    )
    if shadow and disposition.acts:
        # Only when there was something to stop. A message she would have left
        # for a human anyway is already fully described by its classification,
        # and an event for it would claim an offer that was never on the table.
        #
        # The reason is read off the disposition *before* it is collapsed:
        # afterwards it carries the ``shadow_mode:`` prefix, and the summary
        # this writes already says so in words.
        await _record_shadow_intent(
            db,
            carrier_id=carrier_id,
            message=message,
            conversation=conversation,
            classification=classification,
            action_type=AutopilotActionType.create_claim,
            destination="none",
            policy=policy,
            intended_reason=disposition.reason,
        )
        disposition = pilot.shadowed(disposition)
    result.disposition = disposition.mode

    if not disposition.acts:
        logger.info(
            "autopilot_claim_left_for_human",
            carrier_id=carrier_id,
            message_id=message.id,
            reason=disposition.reason,
        )
        return

    claim_result = await claim_autopilot.process_claim_message(
        db,
        carrier_id=carrier_id,
        message=message,
        conversation=conversation,
        classification=classification,
        policy=policy,
    )
    result.claim_id = claim_result.claim_id
    result.task_id = claim_result.task_id
    result.escalated = claim_result.escalated
    if claim_result.created_claim:
        result.actions_taken.append("create_claim")
    if claim_result.event_ids:
        result.actions_taken.append("append_claim_event")
    if claim_result.task_created:
        result.actions_taken.append("create_task")
    if claim_result.escalated:
        result.actions_taken.append("escalate")
    if claim_result.resolution_detected:
        result.actions_taken.append("prepare_resolution")


async def _handle_generic(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    conversation: UcConversation,
    classification: MessageClassification,
    policy: AutopilotPolicy,
    result: TriageResult,
    shadow: bool,
    set_disposition: bool = True,
) -> None:
    """Apply a learned rule for this subtype, if this carrier has earned one.

    Non-claims categories have no bootstrap behaviour by design: where a rate
    confirmation goes is a judgment call that differs per carrier, and guessing
    it before the ladder has watched the team make that call five times is
    exactly the "black box" failure the PRD warns about. So this acts only when
    a promoted rule exists, and otherwise leaves the classified message in the
    queue where a human's action will feed the ladder.

    A pattern that is only *suggested* is still looked up, and the disposition
    reported back is ``suggest`` rather than ``manual`` — the inbox needs to know
    there is a one-click option for this message, which is the whole point of the
    middle rung. Nothing is executed and no action event is written, because an
    offer the operator has not accepted is not a decision.

    That is a choice about what belongs in the activity log, not a guard: a
    ``suggested`` event could not move the ladder anyway, since only
    ``executed`` and ``prepared`` are counted (``_COUNTABLE_STATUSES`` in
    ``pattern_service``). Shadow mode relies on exactly that, and writes one.

    ``set_disposition`` is False when this runs *after* the claim spine already
    handled the message. The rule still executes, but the reported disposition
    stays the one the claim path decided: a message whose matter was opened on
    autopilot has not become "manual" just because no filing rule exists yet.

    *shadow* carries no default, for the reason given in ``_handle_claims``.
    """
    rule = await _candidate_rule(db, carrier_id, classification)
    if rule is None:
        if set_disposition:
            result.disposition = "manual"
        return

    disposition = await pattern_service.resolve_disposition(
        db,
        carrier_id=carrier_id,
        category=classification.category,
        subtype=classification.subtype,
        # The rule's own action — the lookup is restricted to actions this
        # module can actually execute (see ``_EXECUTORS``), so these cannot
        # disagree.
        action_type=rule.action_type,
        destination=rule.destination,
        confidence=classification.confidence,
        policy=policy,
        allow_bootstrap=False,
    )
    if shadow and disposition.acts:
        # See the same guard in ``_handle_claims``, including why the reason is
        # read before the collapse rather than after.
        await _record_shadow_intent(
            db,
            carrier_id=carrier_id,
            message=message,
            conversation=conversation,
            classification=classification,
            action_type=rule.action_type,
            destination=rule.destination,
            policy=policy,
            intended_reason=disposition.reason,
        )
        disposition = pilot.shadowed(disposition)
    if set_disposition:
        result.disposition = disposition.mode
    if not disposition.acts:
        return

    executor = _EXECUTORS[rule.action_type]
    await executor(
        db,
        carrier_id=carrier_id,
        message=message,
        conversation=conversation,
        classification=classification,
        rule=rule,
        disposition=disposition,
        policy=policy,
        result=result,
    )


async def _record_shadow_intent(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    conversation: UcConversation,
    classification: MessageClassification,
    action_type: AutopilotActionType,
    destination: str,
    policy: AutopilotPolicy,
    intended_reason: str,
) -> None:
    """Record what Molly would have done, on a carrier where she may not.

    This row *is* the pilot's measurement. A classification says what she read
    the message as; this says what she would have done about it — and the two
    together are what a precision report compares against the action a human
    actually took.

    Written only when the disposition was about to act: a message she would
    have left for a human anyway is already fully described by its
    classification, and an event for it would claim an offer that was never on
    the table.

    *intended_reason* is the disposition's reason as it stood **before** the
    collapse — ``rule_active``, ``bootstrap_pattern`` — because that is the
    interesting half. The collapsed one just says shadow mode, which the
    summary says in words anyway. It is recorded twice on purpose: in the
    summary for whoever reads the activity log, and in ``result`` so the
    precision report selects on a field rather than on a sentence.

    ``suggested`` is what keeps this out of the ladder, and it does so early:
    ``record_action`` returns as soon as it sees a status outside
    ``_COUNTABLE_STATUSES``, before ``last_seen_at``, ``execution_count``, the
    windowed recount and the ladder itself. So a shadow run cannot promote,
    demote or age the rule it was prevented from running.

    Not ``_record_and_notify`` with a flag: that helper announces the ladder
    transition its ``record_action`` returned, and a ``suggested`` status
    returns none — so the announcing half would be dead code here, and reusing
    it would suggest a shadow run could move a rule.

    ``ran_from_rule`` is False, which is simply what happened: no rule ran, she
    was stopped before it could. It is also the value that keeps the row
    outside ``_countable_evidence``, so the status filter and the evidence
    predicate would both have to fail before a pilot could move a carrier's
    ladder.

    One thing it *does* change: ``record_action`` creates the pattern row if it
    is absent, which on the claims path can mean a rule that did not exist
    before. That is the same thing a real bootstrap run does, and it is wanted
    — the pattern showing up in the Rule Manager is what the pilot is for. The
    row arrives empty and stays that way until somebody acts: a shadow run
    moves no count on it, so while the carrier is in shadow the only thing that
    can is a human's own triage.
    """
    await pattern_service.record_action(
        db,
        carrier_id=carrier_id,
        category=classification.category,
        subtype=classification.subtype,
        action_type=action_type,
        destination=destination,
        performed_by=AutopilotActor.molly,
        policy=policy,
        status=AutopilotActionStatus.suggested,
        message_id=message.id,
        conversation_id=conversation.id,
        classification_id=classification.id,
        ran_from_rule=False,
        # Structured as well as narrated. The precision report selects on
        # ``result["shadow"]``; parsing the summary for a prefix would make the
        # wording of a customer-visible sentence load-bearing.
        result={"shadow": True, "intended_reason": intended_reason},
        summary=(
            f"Shadow mode: would have run {action_type.value} ({intended_reason})."
        ),
    )
    logger.info(
        "autopilot_shadow_intent_recorded",
        carrier_id=carrier_id,
        message_id=message.id,
        action_type=action_type.value,
        reason=intended_reason,
    )


async def _execute_route(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    conversation: UcConversation,
    classification: MessageClassification,
    rule,
    disposition,
    policy: AutopilotPolicy,
    result: TriageResult,
) -> None:
    """Assign the conversation to the person the learned rule names."""
    destination = rule.destination
    assignee_id = _assignee_from(destination, rule.config)
    # Re-checked at execution, not just at promotion: the id on a rule outlives
    # the membership it was approved under, so a colleague who has since left
    # the carrier — or an id that predates the endpoint's own membership check —
    # would otherwise be handed this carrier's conversation.
    if not await is_carrier_member(db, carrier_id=carrier_id, user_id=assignee_id):
        # An active rule whose destination we cannot turn into a member of this
        # carrier (a role with nobody in it, a removed member). Acting would
        # silently drop the message, so fall back to the queue and say why.
        logger.info(
            "autopilot_route_destination_unresolved",
            carrier_id=carrier_id,
            pattern_key=rule.pattern_key,
            destination=destination,
            assignee_id=assignee_id,
        )
        result.disposition = "manual"
        return

    previous_assignee = conversation.assignee_id
    conversation.assignee_id = assignee_id
    db.add(conversation)
    await db.flush()

    await _record_and_notify(
        db,
        carrier_id=carrier_id,
        classification=classification,
        action_type=AutopilotActionType.route,
        destination=destination,
        message=message,
        conversation=conversation,
        disposition=disposition,
        policy=policy,
        payload={
            "conversation_id": conversation.id,
            "assignee_id": assignee_id,
            # Kept so one-click undo can put the conversation back exactly.
            "previous_assignee_id": previous_assignee,
        },
        summary=f"Routed to {destination}",
    )
    result.actions_taken.append("route")


async def _execute_file_document(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    conversation: UcConversation,
    classification: MessageClassification,
    rule,
    disposition,
    policy: AutopilotPolicy,
    result: TriageResult,
) -> None:
    """File the message's attachments onto the driver or vehicle they concern.

    Resolution comes first and fails closed: without an exact, unambiguous
    match there is no record to file against, and filing a drug test result on
    the wrong driver puts a false positive in a DOT-inspectable file. An
    unresolved message goes to the queue, where a human names the driver.
    """
    fields = classification.extracted_fields or {}
    entity = await document_filing.resolve_entity(
        db, carrier_id=carrier_id, fields=fields
    )
    if entity is None:
        logger.info(
            "autopilot_file_document_entity_unresolved",
            carrier_id=carrier_id,
            message_id=message.id,
            subtype=classification.subtype,
        )
        result.disposition = "manual"
        return

    filing = await document_filing.file_message_documents(
        db,
        carrier_id=carrier_id,
        message=message,
        subtype=classification.subtype,
        entity=entity,
        summary=fields.get("summary"),
    )
    if filing.document_id is None:
        logger.info(
            "autopilot_file_document_nothing_filed",
            carrier_id=carrier_id,
            message_id=message.id,
            reason=filing.skipped_reason,
        )
        result.disposition = "manual"
        return

    result.document_id = filing.document_id
    await _record_and_notify(
        db,
        carrier_id=carrier_id,
        classification=classification,
        action_type=AutopilotActionType.file_document,
        destination=rule.destination,
        message=message,
        conversation=conversation,
        disposition=disposition,
        policy=policy,
        payload={
            "document_id": filing.document_id,
            "entity_type": entity.entity_type.value,
            "entity_id": entity.entity_id,
            "files": filing.filenames,
        },
        summary=f"Filed {filing.filed} file(s) to {entity.label}",
    )
    result.actions_taken.append("file_document")


#: Which actions this path can execute, and how. The lookup below is restricted
#: to these keys, so a learned pattern for an action with no executor is counted
#: and shown in the Rule Manager but never fires something else in its place.
_EXECUTORS = {
    AutopilotActionType.route: _execute_route,
    AutopilotActionType.file_document: _execute_file_document,
}


async def _record_and_notify(
    db: AsyncSession,
    *,
    carrier_id: int,
    classification: MessageClassification,
    action_type: AutopilotActionType,
    destination: str,
    message: UcMessage,
    conversation: UcConversation,
    disposition,
    policy: AutopilotPolicy,
    payload: dict,
    summary: str,
) -> None:
    """Log an executed autopilot action and announce any ladder transition."""
    _event, _rule, transition = await pattern_service.record_action(
        db,
        carrier_id=carrier_id,
        category=classification.category,
        subtype=classification.subtype,
        action_type=action_type,
        destination=destination,
        performed_by=AutopilotActor.molly,
        policy=policy,
        message_id=message.id,
        conversation_id=conversation.id,
        classification_id=classification.id,
        ran_from_rule=True,
        in_grace_window=disposition.in_grace,
        result=payload,
        summary=summary,
    )
    if transition is not None:
        await notify_rule_transition(db, carrier_id=carrier_id, transition=transition)


async def _candidate_rule(
    db: AsyncSession, carrier_id: int, classification: MessageClassification
):
    """The carrier's best active-or-suggested executable rule for this subtype.

    Looked up by prefix rather than by full key because the destination is part
    of the key and is precisely what we are trying to find out. Restricted to
    the actions in ``_EXECUTORS``: a learned ``create_task`` pattern is real and
    counted, but matching it here would run a *route* in its place.

    Active rules sort ahead of suggested ones, then the most-repeated first, so a
    pattern the carrier has already approved always wins over one still being
    offered. ``resolve_disposition`` makes the final call about whether the rule
    that comes back may actually run.
    """
    from fleetmule_core.models.autopilot import AutopilotRuleStatus

    prefix = f"{classification.category.value}:{classification.subtype}:"
    result = await db.exec(
        select(AutopilotPatternRule)
        .where(
            AutopilotPatternRule.carrier_id == carrier_id,
            col(AutopilotPatternRule.status).in_(
                (AutopilotRuleStatus.active, AutopilotRuleStatus.suggested)
            ),
            col(AutopilotPatternRule.action_type).in_(tuple(_EXECUTORS)),
            col(AutopilotPatternRule.pattern_key).startswith(prefix),
        )
        .order_by(
            # Postgres and SQLite both order enums as text, and "active" sorts
            # before "suggested" alphabetically — but relying on that would be a
            # trap the day a status is renamed. Order explicitly instead.
            case(
                (AutopilotPatternRule.status == AutopilotRuleStatus.active, 0),
                else_=1,
            ),
            desc(AutopilotPatternRule.occurrence_count),
        )
        .limit(1)
    )
    return result.first()


def _assignee_from(destination: str, config: dict | None) -> int | None:
    """Turn a normalized destination token into a user id, or None.

    ``user:<id>`` is direct. Anything else (a role, a team, a Telegram group)
    needs a resolved user recorded on the rule's config at promotion time —
    resolving a role to a person at execution time would silently pick a
    different colleague as membership changes, which is not what the carrier
    approved.
    """
    if destination.startswith("user:"):
        try:
            return int(destination.split(":", 1)[1])
        except (ValueError, IndexError):
            return None
    resolved = (config or {}).get("assignee_id")
    try:
        return int(resolved) if resolved is not None else None
    except (TypeError, ValueError):
        return None


# ──────────────────────────────────────────────
# Human actions (the other half of the ladder)
# ──────────────────────────────────────────────


async def record_manual_action(
    db: AsyncSession,
    *,
    carrier_id: int,
    classification: MessageClassification,
    action_type: AutopilotActionType,
    destination: str = "none",
    user_id: int | None = None,
    result_payload: dict | None = None,
    summary: str | None = None,
) -> tuple[
    AutopilotActionEvent, AutopilotPatternRule, pattern_service.LadderTransition | None
]:
    """Log what a human did with a triaged message.

    This is the input the whole learning ladder runs on. Molly's own actions are
    the smaller half — most patterns are learned by watching an operator make
    the same call for the fifth time, which is why the Unified Inbox's quick
    actions call this whether or not Molly suggested anything.

    Returns ``(event, rule, transition)`` straight from the ladder so the caller
    can surface a fresh suggestion in the same response.
    """
    policy = await config_service.resolve(db, carrier_id)
    event, rule, transition = await pattern_service.record_action(
        db,
        carrier_id=carrier_id,
        category=classification.category,
        subtype=classification.subtype,
        action_type=action_type,
        destination=destination,
        performed_by=AutopilotActor.human,
        policy=policy,
        actor_user_id=user_id,
        message_id=classification.message_id,
        conversation_id=classification.conversation_id,
        classification_id=classification.id,
        result=result_payload or {},
        summary=summary,
    )
    if transition is not None:
        await notify_rule_transition(db, carrier_id=carrier_id, transition=transition)
    return event, rule, transition


# ──────────────────────────────────────────────
# Persistence & context
# ──────────────────────────────────────────────


async def _persist_classification(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    conversation: UcConversation,
    verdict: MessageTriageOutput,
    policy: AutopilotPolicy,
) -> MessageClassification:
    """Upsert the message's verdict.

    Keyed on ``message_id`` (unique), so a Celery retry or a manual re-run
    replaces the verdict rather than stacking a second one — the classification
    a rule fired on must always be the current one.
    """
    existing_result = await db.exec(
        select(MessageClassification).where(
            MessageClassification.message_id == message.id
        )
    )
    row = existing_result.one_or_none() or MessageClassification(
        carrier_id=carrier_id,
        message_id=message.id,
        conversation_id=conversation.id,
    )

    row.category = verdict.category
    row.subtype = taxonomy.normalize_subtype(verdict.subtype)
    row.confidence = verdict.confidence
    row.extracted_fields = _fields_payload(verdict)
    row.model_version = _model_version(verdict)
    row.reasoning = verdict.reasoning
    row.above_confidence_floor = verdict.confidence >= policy.confidence_floor

    db.add(row)
    await db.flush()
    await db.refresh(row)
    return row


def _fields_payload(verdict: MessageTriageOutput) -> dict:
    """Flatten the verdict's extraction into the stored JSON shape.

    Claims get their typed object spread flat alongside the summary and urgency
    so ``claim_autopilot`` reads one dict; other categories get their name/value
    pairs collapsed into the same shape. One representation downstream, whatever
    the category.
    """
    payload: dict = {
        "summary": verdict.summary,
        "urgency": verdict.urgency,
    }
    if verdict.claim is not None:
        claim = verdict.claim.model_dump(mode="json", exclude_none=True)
        payload.update(claim)
    for item in verdict.fields:
        name = (item.name or "").strip()
        if name and name not in payload:
            payload[name] = item.value
    return payload


def _model_version(verdict: MessageTriageOutput) -> str:
    from src.services.autopilot.classifier import CLASSIFIER_MODEL_SPEC

    return f"google:{CLASSIFIER_MODEL_SPEC}"


def _subject(message: UcMessage) -> str | None:
    attrs = message.content_attributes or {}
    subject = attrs.get("subject") or attrs.get("email_subject")
    return str(subject) if subject else None


def _sender_label(message: UcMessage) -> str:
    parts = [p for p in (message.sender_name, message.sender_email) if p]
    return " ".join(parts) if parts else "unknown sender"


async def _thread_context(
    db: AsyncSession, conversation_id: int, exclude_message_id: int
) -> str | None:
    """A short digest of the thread's earlier messages, oldest first.

    Rendered through the same per-channel reader the classified message uses, so
    an earlier *call* on this thread contributes its transcript rather than the
    "Incoming call from +1555…" placeholder its ``content`` holds — which is the
    difference between "the adjuster already called about this claim" and a line
    of noise. Email bodies are de-quoted for the same reason they are in the
    message itself: without that, the digest's per-message budget is spent
    re-reading the message above it instead of showing what that message said.
    """
    result = await db.exec(
        select(UcMessage)
        .where(
            UcMessage.conversation_id == conversation_id,
            UcMessage.id != exclude_message_id,
            UcMessage.message_type != "activity",
        )
        .order_by(desc(UcMessage.created_at), desc(UcMessage.id))
        .limit(_THREAD_CONTEXT_MESSAGES)
    )
    rows = list(reversed(list(result.all())))
    if not rows:
        return None
    lines = []
    for m in rows:
        body = render_message_body(m).replace("\n", " ")[:_THREAD_CONTEXT_CHARS]
        if not body:
            continue
        direction = "them" if m.message_type == "incoming" else "us"
        stamp = m.created_at.date().isoformat() if m.created_at else "?"
        lines.append(f"[{stamp}] ({direction}) {body}")
    return "\n".join(lines) or None


async def _known_subtypes(db: AsyncSession, carrier_id: int) -> list[str]:
    """Subtypes this carrier has produced before, most-recent first.

    Feeding these back is the cheapest thing that makes the ladder work: a model
    that invents ``claim-notice-new`` today and ``new-claim-notice`` tomorrow
    splits one pattern across two keys, and neither ever reaches five.
    """
    result = await db.exec(
        select(MessageClassification.subtype)
        .where(
            MessageClassification.carrier_id == carrier_id,
            MessageClassification.category != MessageCategory.unclassified,
        )
        .order_by(desc(MessageClassification.created_at))
        .limit(_KNOWN_SUBTYPE_LIMIT * 5)
    )
    seen: list[str] = []
    for subtype in result.all():
        value = str(subtype)
        if value and value != "unknown" and value not in seen:
            seen.append(value)
        if len(seen) >= _KNOWN_SUBTYPE_LIMIT:
            break
    return seen


async def _track_usage(
    db: AsyncSession,
    *,
    carrier_id: int,
    conversation: UcConversation,
    message: UcMessage,
    usage: dict,
) -> None:
    # Read off the instances before anything can roll back: rollback expires
    # every persistent object, so ``conversation.id`` in the handler below would
    # trigger a lazy re-load on a session that has just been unwound — and that
    # raises MissingGreenlet *from inside the except block*, replacing the
    # warning this path exists to write.
    conversation_id = conversation.id
    inbox_id = conversation.inbox_id
    message_id = message.id
    try:
        await track_autopilot_triage_tokens(
            db,
            carrier_id=carrier_id,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            model_spec=usage["model_spec"],
            cost_usd=usage.get("cost_usd"),
            inbox_id=inbox_id,
            conversation_id=conversation_id,
            message_id=message_id,
        )
    except Exception:
        # Rollback, not a SAVEPOINT — and not nothing. ``record_usage`` commits
        # (``UsageRecord.save``), so a savepoint around it raises "can't operate
        # on closed transaction" the moment it succeeds. Swallowing the failure
        # bare is worse: asyncpg leaves the session rejecting every further
        # statement, so the next flush dies with InFailedSqlTransaction pointing
        # at innocent code instead of here.
        #
        # The cost is honest: this discards the classification flushed moments
        # ago, so the run ends here and Celery retries it. That is the right
        # trade — a usage write failing is a real database problem, not a blip,
        # and ``_persist_classification`` upserts on ``message_id``, so the
        # retry re-reads the message rather than stacking a second verdict.
        #
        # The re-raise is the half that makes "the run ends here" true. Without
        # it control returns to ``triage_message``, which reads the rolled-back
        # ``classification`` on the next statement and hands the expired
        # ``message``/``conversation`` to the claim spine. The run does still
        # die — on a MissingGreenlet or ObjectDeletedError from a lazy refresh
        # several frames away — but as a puzzle pointing at innocent code
        # rather than at the write that actually failed.
        await db.rollback()
        logger.warning(
            "autopilot_triage_usage_track_failed",
            conversation_id=conversation_id,
            message_id=message_id,
            exc_info=True,
        )
        raise


async def _dispatch(
    dispatcher: UcEventDispatcher,
    carrier_id: int,
    conversation: UcConversation,
    result: TriageResult,
) -> None:
    """Tell the frontend a conversation changed, so the inbox refreshes."""
    payload: dict = {
        "carrier_id": carrier_id,
        "conversation_id": conversation.id,
        "event": UcEventType.CONVERSATION_UPDATED.value,
        "autopilot": {
            "classification_id": result.classification_id,
            "category": result.category,
            "subtype": result.subtype,
            "confidence": result.confidence,
            "disposition": result.disposition,
            "actions": result.actions_taken,
        },
    }
    if result.claim_id is not None:
        payload["claim_id"] = result.claim_id
    if result.escalated:
        payload["escalated"] = True
    await dispatcher.dispatch(UcEventType.CONVERSATION_UPDATED, payload)
