"""Molly Autopilot REST surface — Rule Manager, activity log, triage queue.

Nested under a carrier and gated by carrier-tier permissions:
``autopilot.view`` to read anything, ``autopilot.triage`` to record a triage
decision, ``autopilot.manage`` for every state change (promoting a rule,
pausing it, reverting an action, editing policy). The split follows PRD §12.3:
an operator can see what Molly is doing and record their own triage decisions,
but deciding that a rule becomes real is an admin's call.

Three groups of routes:

* ``/rules`` — the Rule Manager. List, accept, decline, pause, resume, revert.
* ``/events`` — the activity log, plus the one-click undo that both reverses an
  action and feeds the drift check.
* ``/classifications`` and ``/config`` — the triage queue's data and the
  carrier's policy.

Manual-action recording (``POST /classifications/{id}/actions``) is the input
the whole learning ladder runs on: the Unified Inbox calls it whenever an
operator triages a message, whether or not Molly suggested anything.

**Two routers, and the split is a security boundary.** ``read_router`` holds
the GETs and is the one ``api.py`` tags ``agent:compliance``, so the compliance
sub-agent can read the triage queue and the rule ladder. ``write_router`` holds
everything that changes state and carries no ``agent:*`` tag, which is what
keeps it off the MCP tool surface — Molly must not be able to approve her own
rules, revert her own actions, or loosen her own thresholds. Adding a
state-changing route to ``read_router`` hands her exactly that, so put new
writes on ``write_router``.
"""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.autopilot import (
    AutopilotActionType,
    AutopilotActor,
    AutopilotPatternRule,
    AutopilotRuleStatus,
    MessageCategory,
    MessageClassification,
)
from fleetmule_core.services.autopilot import (
    config_service,
    pattern_service,
    starter_templates,
    taxonomy,
)
from sqlmodel import desc, select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.autopilot import (
    ActionEventPage,
    ActionEventRead,
    AutopilotConfigRead,
    AutopilotConfigUpdate,
    ManualActionCreate,
    MessageClassificationRead,
    PatternRulePage,
    PatternRuleRead,
    PromptedResult,
    RulePauseRequest,
    StarterTemplateApply,
    StarterTemplateRead,
    SuggestionsPrompted,
    UndoResult,
)
from src.services.autopilot.escalation import notify_rule_transition
from src.services.autopilot.membership import is_carrier_member
from src.services.autopilot.triage_service import record_manual_action
from src.services.autopilot.undo import can_undo, undo_action

logger = structlog.get_logger(__name__)

#: Reads. Tagged for the compliance sub-agent in ``api.py`` — everything on
#: this router must be side-effect free.
read_router = APIRouter()

#: Writes. Deliberately untagged so no agent can reach these as tools.
write_router = APIRouter()

_VIEW = Depends(require_carrier_permission("autopilot.view"))
_TRIAGE = Depends(require_carrier_permission("autopilot.triage"))
_MANAGE = Depends(require_carrier_permission("autopilot.manage"))


def _parse_status(value: str) -> AutopilotRuleStatus:
    try:
        return AutopilotRuleStatus(value)
    except ValueError as exc:
        valid = ", ".join(s.value for s in AutopilotRuleStatus)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid status '{value}'. Must be one of: {valid}",
        ) from exc


def _parse_category(value: str) -> MessageCategory:
    try:
        return MessageCategory(value)
    except ValueError as exc:
        valid = ", ".join(c.value for c in MessageCategory)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid category '{value}'. Must be one of: {valid}",
        ) from exc


async def _load_rule(db, carrier_id: int, rule_id: int):
    rule = await pattern_service.get_rule_by_id(db, carrier_id, rule_id)
    if rule is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Autopilot rule not found"
        )
    return rule


async def _require_member(db, carrier_id: int, assignee_id: int | None) -> None:
    """Reject a destination naming somebody who is not on this carrier.

    The carrier in the path is the caller's own, so ``ClientDep`` has already
    passed by the time a foreign ``assignee_id`` arrives in the body. Without
    this, a pattern keyed ``…:route:user:<outsider>`` is learned here and later
    executed, assigning this carrier's conversations to another carrier's user.
    """
    if assignee_id is None:
        return
    if not await is_carrier_member(db, carrier_id=carrier_id, user_id=assignee_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Assignee is not a member of this carrier",
        )


# ──────────────────────────────────────────────────────────────────
# Rule Manager
# ──────────────────────────────────────────────────────────────────


@read_router.get(
    "/rules",
    response_model=PatternRulePage,
    dependencies=[_VIEW],
    operation_id="list_autopilot_rules",
    openapi_extra=agent_brief(
        "Lists the inbox patterns Molly is learning for this carrier (carrier-wide), with ladder stage. Read-only; accepting or pausing a rule is a person's job.",
        params={
            "limit": "Page size, 1-200 (default 50).",
            "offset": "Number of rows to skip, for paging (default 0).",
        },
    ),
)
async def list_autopilot_rules(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    status_filter: str | None = Query(
        None,
        alias="status",
        description=(
            "Filter by ladder stage: learning, suggested, active, paused, "
            "declined. Omit for every stage."
        ),
    ),
    category: str | None = Query(None, description="Filter to one category."),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Any:
    """Every pattern Molly is tracking for this carrier, most recent first.

    Paginated via ``limit``/``offset``. ``has_more`` comes from a ``limit + 1``
    probe, so no separate COUNT query is needed.
    """
    statuses = [_parse_status(status_filter)] if status_filter else None
    cat = _parse_category(category) if category else None
    # Over-fetch one row to detect whether a further page exists.
    rules = await pattern_service.list_rules(
        db,
        client.id,
        statuses=statuses,
        category=cat,
        limit=limit + 1,
        offset=offset,
    )
    return PatternRulePage(
        items=[PatternRuleRead.from_model(r) for r in rules[:limit]],
        limit=limit,
        offset=offset,
        has_more=len(rules) > limit,
    )


@read_router.get(
    "/rules/suggestions",
    response_model=list[PatternRuleRead],
    dependencies=[_VIEW],
    operation_id="list_autopilot_suggestions",
    openapi_extra=agent_brief(
        "Lists patterns now offering a one-click Molly rule, most-repeated first. Read-only and does not count as showing the offer; accepting is done in the web app.",
        params={
            "limit": "Page size, 1-50 (default 20).",
        },
    ),
)
async def list_autopilot_suggestions(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    limit: int = Query(20, ge=1, le=50),
) -> Any:
    """Patterns currently offering a one-click prompt, most-repeated first.

    Pure read. Marking a prompt as surfaced is what paces the re-prompt cadence,
    and it belongs to *showing* the card, not to fetching it — the frontend polls
    this to badge a tab count, and the compliance sub-agent can list it as a
    tool, neither of which is a human seeing the offer. Both would silently burn
    the prompt budget on nobody. Call ``POST /rules/suggestions/prompted`` once
    the cards are actually on screen.
    """
    rules = await pattern_service.list_suggestions(db, client.id, limit=limit)
    return [PatternRuleRead.from_model(r) for r in rules]


@write_router.post(
    "/rules/suggestions/prompted",
    response_model=PromptedResult,
    dependencies=[_TRIAGE],
    operation_id="mark_autopilot_suggestions_prompted",
)
async def mark_suggestions_prompted(
    body: SuggestionsPrompted,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Record that these suggestion cards were actually shown to somebody.

    The other half of ``GET /rules/suggestions``. This is what paces the
    re-prompt cadence: the ladder steps down in friction based on what a human
    saw, so the clock starts when the card renders, not when a poll or an agent
    listing fetched it.

    Gated on ``autopilot.triage``, not ``autopilot.view``. The question it
    answers — "did somebody who can act on this suggestion see it" — reads like
    a view-level one, but the budget it spends is not recoverable: every rule
    gets ``_MAX_PROMPTS`` asks in its life, and once they are gone the pattern
    is never offered again. ``autopilot.view`` ends in ``.view``, so
    ``_READ_ONLY_KEYS`` hands it to every ``viewer`` automatically; on that key
    a read-only account could exhaust the prompts on every suggestion the
    carrier will ever have. ``autopilot.triage`` is the key held by exactly the
    roles whose seeing the card is the thing being recorded.

    Only rules that are still ``suggested`` and belong to this carrier are
    marked — the lookup is carrier-scoped — and ids that no longer qualify are
    skipped rather than erroring, because a card that was on screen when a
    colleague accepted the rule is a race, not a client bug.
    """
    marked = 0
    for rule_id in body.rule_ids:
        rule = await pattern_service.get_rule_by_id(db, client.id, rule_id)
        if rule is None or rule.status is not AutopilotRuleStatus.suggested:
            continue
        if await pattern_service.mark_prompted(db, rule):
            marked += 1
    await db.commit()
    return PromptedResult(marked=marked)


@write_router.post(
    "/rules/{rule_id}/accept",
    response_model=PatternRuleRead,
    dependencies=[_MANAGE],
    operation_id="accept_autopilot_rule",
)
async def accept_autopilot_rule(
    rule_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Promote a suggested pattern to autopilot without waiting for the threshold.

    The grace window still applies — an accepted rule runs, but stays flagged
    and one click from revert for its duration.
    """
    rule = await _load_rule(db, client.id, rule_id)
    if rule.status not in (
        AutopilotRuleStatus.suggested,
        AutopilotRuleStatus.declined,
        AutopilotRuleStatus.learning,
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Rule is already {rule.status.value}.",
        )
    policy = await config_service.resolve(db, client.id)
    transition = await pattern_service.accept_suggestion(
        db, rule, policy=policy, user_id=current_user.id
    )
    await notify_rule_transition(db, carrier_id=client.id, transition=transition)
    await db.commit()
    await db.refresh(rule)
    return PatternRuleRead.from_model(rule)


@write_router.post(
    "/rules/{rule_id}/decline",
    response_model=PatternRuleRead,
    dependencies=[_MANAGE],
    operation_id="decline_autopilot_rule",
)
async def decline_autopilot_rule(
    rule_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Turn down a suggestion. Counting continues; the prompt returns later."""
    rule = await _load_rule(db, client.id, rule_id)
    await pattern_service.decline_suggestion(db, rule)
    await db.commit()
    await db.refresh(rule)
    return PatternRuleRead.from_model(rule)


@write_router.post(
    "/rules/{rule_id}/pause",
    response_model=PatternRuleRead,
    dependencies=[_MANAGE],
    operation_id="pause_autopilot_rule",
)
async def pause_autopilot_rule(
    rule_id: int,
    body: RulePauseRequest,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Stop a rule from executing, keeping its history and count intact."""
    rule = await _load_rule(db, client.id, rule_id)
    if rule.status is not AutopilotRuleStatus.active:
        # Only a rule that is actually executing has anything to stop — and
        # without this, pause is a laundry route into active. pause_rule sets
        # `paused` from any status, so a declined rule could be paused and then
        # resumed, arriving at active in two calls. The ladder refuses that
        # deliberately ("a declined pattern's ceiling is another prompt"), so
        # the API must not offer a way around it.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only an active rule can be paused.",
        )
    await pattern_service.pause_rule(db, rule, reason=body.reason)
    await db.commit()
    await db.refresh(rule)
    return PatternRuleRead.from_model(rule)


@write_router.post(
    "/rules/{rule_id}/resume",
    response_model=PatternRuleRead,
    dependencies=[_MANAGE],
    operation_id="resume_autopilot_rule",
)
async def resume_autopilot_rule(
    rule_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Re-activate a paused rule, with a fresh review window."""
    rule = await _load_rule(db, client.id, rule_id)
    if rule.status is not AutopilotRuleStatus.paused:
        # resume_rule sets active and calls materialize_automation_rule, so
        # without this it puts any rule straight into execution: a declined
        # rule the carrier said no to, or a learning one that never crossed
        # the promotion threshold. Both bypass the ladder entirely. Mirrors
        # the revert guard below.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only a paused rule can be resumed.",
        )
    policy = await config_service.resolve(db, client.id)
    transition = await pattern_service.resume_rule(
        db, rule, policy=policy, user_id=current_user.id
    )
    await notify_rule_transition(db, carrier_id=client.id, transition=transition)
    await db.commit()
    await db.refresh(rule)
    return PatternRuleRead.from_model(rule)


@write_router.post(
    "/rules/{rule_id}/revert",
    response_model=PatternRuleRead,
    dependencies=[_MANAGE],
    operation_id="revert_autopilot_rule",
)
async def revert_autopilot_rule(
    rule_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Undo a promotion — the click the grace window exists for."""
    rule = await _load_rule(db, client.id, rule_id)
    if rule.status is not AutopilotRuleStatus.active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only an active rule can be reverted.",
        )
    await pattern_service.revert_rule(db, rule)
    await db.commit()
    await db.refresh(rule)
    return PatternRuleRead.from_model(rule)


# ──────────────────────────────────────────────────────────────────
# Cold start (PRD §7.7)
# ──────────────────────────────────────────────────────────────────


@read_router.get(
    "/templates",
    response_model=list[StarterTemplateRead],
    dependencies=[_VIEW],
    operation_id="list_autopilot_starter_templates",
    openapi_extra=agent_brief(
        "Lists the day-one starter rules for a carrier with no history, each flagged already_present. Read-only; applying one is a person's job in the web app.",
    ),
)
async def list_starter_templates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """The day-one offer for a carrier with no history yet.

    Each entry is flagged ``already_present`` when the carrier is already
    learning (or has already declined) that pattern, so onboarding can show it
    as handled instead of offering it a second time.
    """
    # Every key the carrier holds, not a window of the Rule Manager listing.
    # That listing is ordered by activity, so a window of it drops whichever
    # rules sort last — and an applied template nothing has counted since is
    # one of those, which onboarding would then offer a second time. One column
    # per rule, with no order to depend on.
    existing = set(
        (
            await db.exec(
                select(AutopilotPatternRule.pattern_key).where(
                    AutopilotPatternRule.carrier_id == client.id
                )
            )
        ).all()
    )
    out: list[StarterTemplateRead] = []
    for template in starter_templates.list_templates():
        # A template with no destination has exactly one possible key; one that
        # needs a destination could have been seeded against any recipient, so
        # match on the key's prefix instead.
        prefix = (
            f"{template.category.value}:{taxonomy.normalize_subtype(template.subtype)}:"
            f"{template.action_type.value}:"
        )
        out.append(
            StarterTemplateRead.from_template(
                template,
                already_present=any(key.startswith(prefix) for key in existing),
            )
        )
    return out


@write_router.post(
    "/templates/{template_key}/apply",
    response_model=PatternRuleRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[_MANAGE],
    operation_id="apply_autopilot_starter_template",
)
async def apply_starter_template(
    template_key: str,
    body: StarterTemplateApply,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Seed one starter template as a *suggested* pattern for this carrier.

    Never activates anything: the pattern lands on the same rung a learned one
    reaches at five repetitions, and a human still clicks accept. Re-applying a
    template the carrier already has is a no-op that returns the existing rule,
    so re-running onboarding cannot reset a pattern somebody already declined.
    """
    template = starter_templates.get_template(template_key)
    if template is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown starter template '{template_key}'",
        )

    await _require_member(db, client.id, body.assignee_id)
    destination = taxonomy.destination_token(
        user_id=body.assignee_id,
        role=body.role,
        team_id=body.team_id,
        telegram_chat_id=body.telegram_chat_id,
        label=body.label,
    )
    if template.requires_destination and destination == "none":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Template '{template_key}' routes messages somewhere — supply "
                "an assignee_id, role, team_id or telegram_chat_id."
            ),
        )

    policy = await config_service.resolve(db, client.id)
    rule, created = await starter_templates.apply_template(
        db,
        carrier_id=client.id,
        template=template,
        policy=policy,
        destination=destination,
        user_id=current_user.id,
    )
    await db.commit()
    await db.refresh(rule)
    logger.info(
        "autopilot_starter_template_endpoint",
        carrier_id=client.id,
        template=template_key,
        created=created,
    )
    return PatternRuleRead.from_model(rule)


# ──────────────────────────────────────────────────────────────────
# Activity log & undo
# ──────────────────────────────────────────────────────────────────


@read_router.get(
    "/events",
    response_model=ActionEventPage,
    dependencies=[_VIEW],
    operation_id="list_autopilot_events",
    openapi_extra=agent_brief(
        "Lists actions Molly or a person took on this carrier's inbox messages, newest first, with whether each is undoable. Undo is done by a person in the web app.",
        params={
            "pattern_key": "Only events of this pattern, as 'category:subtype:action_type:destination' exactly as shown in list_autopilot_rules.",
            "conversation_id": "Only events on this inbox conversation id.",
            "limit": "Page size, 1-200 (default 50).",
            "offset": "Number of rows to skip, for paging (default 0).",
        },
    ),
)
async def list_autopilot_events(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    pattern_key: str | None = Query(None, max_length=300),
    conversation_id: int | None = Query(None),
    performed_by: str | None = Query(None, description="Filter to 'molly' or 'human'."),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Any:
    """Every action taken on this carrier's messages, newest first.

    Paginated via ``limit``/``offset``. ``has_more`` comes from a ``limit + 1``
    probe, so no separate COUNT query is needed.
    """
    actor: AutopilotActor | None = None
    if performed_by:
        try:
            actor = AutopilotActor(performed_by)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="performed_by must be 'molly' or 'human'.",
            ) from exc

    # Over-fetch one row to detect whether a further page exists.
    events = await pattern_service.list_events(
        db,
        client.id,
        pattern_key=pattern_key,
        conversation_id=conversation_id,
        performed_by=actor,
        limit=limit + 1,
        offset=offset,
    )
    return ActionEventPage(
        items=[
            ActionEventRead.from_model(e, undoable=can_undo(e)) for e in events[:limit]
        ],
        limit=limit,
        offset=offset,
        has_more=len(events) > limit,
    )


@write_router.post(
    "/events/{event_id}/undo",
    response_model=UndoResult,
    dependencies=[_MANAGE],
    operation_id="undo_autopilot_event",
)
async def undo_autopilot_event(
    event_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Reverse one autopilot action and record the correction.

    Returns what was reversed and what could not be — an escalation that has
    already reached somebody's phone is reported honestly as unreversible rather
    than being silently reported as undone. The override is recorded either way,
    because a human saying "this was wrong" is signal about the rule regardless.
    """
    event = await pattern_service.get_event(db, client.id, event_id)
    if event is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Action event not found"
        )
    outcome = await undo_action(
        db, carrier_id=client.id, event=event, user_id=current_user.id
    )
    await db.commit()
    return UndoResult(
        reversed=outcome.reversed_,
        reason=outcome.reason,
        details=outcome.details,
        demoted=outcome.demoted,
    )


# ──────────────────────────────────────────────────────────────────
# Triage queue
# ──────────────────────────────────────────────────────────────────


@read_router.get(
    "/classifications",
    response_model=list[MessageClassificationRead],
    dependencies=[_VIEW],
    operation_id="list_message_classifications",
    openapi_extra=agent_brief(
        "Lists how Molly classified inbound messages (category, confidence), newest first. needs_triage=true shows only those she could not act on.",
        params={
            "category": "Only this category: claims, insurance, dispatch, driver_qualification, safety, maintenance, permits or unclassified.",
            "conversation_id": "Only messages in this inbox conversation id.",
            "limit": "Page size, 1-200 (default 50).",
            "offset": "Number of rows to skip, for paging (default 0).",
        },
    ),
)
async def list_classifications(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    category: str | None = Query(None),
    conversation_id: int | None = Query(None),
    needs_triage: bool = Query(
        False,
        description=(
            "Only messages Molly could not act on — below the confidence floor "
            "or unclassified. This is the manual triage queue."
        ),
    ),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Any:
    """Molly's readings of this carrier's inbound messages, newest first."""
    stmt = select(MessageClassification).where(
        MessageClassification.carrier_id == client.id
    )
    if category:
        stmt = stmt.where(MessageClassification.category == _parse_category(category))
    if conversation_id is not None:
        stmt = stmt.where(MessageClassification.conversation_id == conversation_id)
    if needs_triage:
        stmt = stmt.where(MessageClassification.above_confidence_floor.is_(False))
    stmt = (
        stmt.order_by(
            desc(MessageClassification.created_at), desc(MessageClassification.id)
        )
        .limit(limit)
        .offset(offset)
    )
    result = await db.exec(stmt)
    return [MessageClassificationRead.from_model(r) for r in result.all()]


@write_router.post(
    "/classifications/{classification_id}/actions",
    response_model=PatternRuleRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[_TRIAGE],
    operation_id="record_autopilot_triage_action",
)
async def record_triage_action(
    classification_id: int,
    body: ManualActionCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Record what a human did with a triaged message.

    Gated on ``autopilot.triage`` rather than ``autopilot.manage``: this does
    not change any rule's state, it records a decision the operator already made
    in the inbox, and the operator roles that work the inbox are not the ones
    who promote rules. It is a write key rather than ``autopilot.view`` because
    a recorded action pushes the ladder toward promotion and writes a payload
    into the activity log — neither is something a read-only viewer should do.

    Returns the pattern the action counted toward, so the caller can show a
    fresh suggestion the moment the threshold is crossed.
    """
    result = await db.exec(
        select(MessageClassification).where(
            MessageClassification.id == classification_id,
            MessageClassification.carrier_id == client.id,
        )
    )
    classification = result.one_or_none()
    if classification is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Classification not found"
        )

    await _require_member(db, client.id, body.assignee_id)
    destination = taxonomy.destination_token(
        user_id=body.assignee_id,
        role=body.role,
        team_id=body.team_id,
        telegram_chat_id=body.telegram_chat_id,
        label=body.label,
    )
    _event, rule, _transition = await record_manual_action(
        db,
        carrier_id=client.id,
        classification=classification,
        action_type=AutopilotActionType(body.action_type),
        destination=destination,
        user_id=current_user.id,
        result_payload=body.result,
        summary=body.summary,
    )
    await db.commit()
    await db.refresh(rule)
    return PatternRuleRead.from_model(rule)


# ──────────────────────────────────────────────────────────────────
# Policy
# ──────────────────────────────────────────────────────────────────


@read_router.get(
    "/config",
    response_model=AutopilotConfigRead,
    dependencies=[_VIEW],
    operation_id="get_autopilot_config",
    openapi_extra=agent_brief(
        "Carrier-wide Molly autopilot policy: on/off, learning thresholds and windows, confidence floor, escalation timing; platform defaults included. Read-only.",
    ),
)
async def get_autopilot_config(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """The carrier's effective autopilot policy, platform defaults included."""
    policy = await config_service.resolve(db, client.id)
    return AutopilotConfigRead.from_policy(policy)


@write_router.patch(
    "/config",
    response_model=AutopilotConfigRead,
    dependencies=[_MANAGE],
    operation_id="update_autopilot_config",
)
async def update_autopilot_config(
    body: AutopilotConfigUpdate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Change the carrier's ladder thresholds, windows, and claim policy.

    Values are clamped server-side as well as validated on the schema — the
    thresholds govern when Molly acts unattended, so they are not something a
    client is trusted to bound.
    """
    changes = body.model_dump(exclude_unset=True, exclude_none=True)
    await config_service.upsert(db, client.id, changes)
    await db.commit()
    policy = await config_service.resolve(db, client.id)
    logger.info(
        "autopilot_config_updated",
        carrier_id=client.id,
        user_id=current_user.id,
        fields=sorted(changes.keys()),
    )
    return AutopilotConfigRead.from_policy(policy)
