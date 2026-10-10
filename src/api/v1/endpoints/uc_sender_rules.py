"""A carrier's inbox sender rules: which email senders get AI follow-up.

Mounted at ``/carriers/{client_id}/unifiedchat/sender-rules``. Gated on
``inboxes.manage`` (carrier owner/admin), the permission that already guards the
per-conversation ``ai_task_creation_enabled`` switch these rules stand in for.

**This router carries no ``agent:*`` tag.** The agent acts as the signed-in
user, so no permission check could tell it from the person, and a rule decides
which of a carrier's mail the assistant never sees — a human decision, for the
same reason ``ai_task_creation_enabled`` is.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.uc_inbox_sender_rule import UcInboxSenderRule
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.uc_sender_rule import (
    MAX_ENTRIES_PER_REQUEST,
    SenderRuleRead,
    SenderRuleRejected,
    SenderRulesCreate,
    SenderRulesResult,
)
from src.services.unifiedchat_service.sender_rules import (
    InvalidSenderPattern,
    normalize_pattern,
    split_entries,
)

router = APIRouter(
    dependencies=[Depends(require_carrier_permission("inboxes.manage"))],
)

logger = structlog.get_logger(__name__)


async def _rules_for(db, carrier_id: int) -> list[UcInboxSenderRule]:
    result = await db.exec(
        select(UcInboxSenderRule)
        .where(UcInboxSenderRule.carrier_id == carrier_id)
        .order_by(UcInboxSenderRule.pattern)
    )
    return list(result.all())


@router.get(
    "/",
    response_model=list[SenderRuleRead],
    operation_id="list_inbox_sender_rules",
    summary="List this carrier's inbox sender rules",
)
async def list_sender_rules(db: AsyncSessionDep, client: ClientDep) -> Any:
    """Every block / allow rule, ordered by pattern."""
    return await _rules_for(db, client.id)


@router.post(
    "/",
    response_model=SenderRulesResult,
    operation_id="add_inbox_sender_rules",
    summary="Add inbox sender rules in bulk",
)
async def add_sender_rules(
    body: SenderRulesCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Add every address or domain in ``text`` with the given action.

    A pattern the carrier already has takes the new action (one row per
    pattern), so re-pasting a list is harmless and moving a sender from block
    to allow is the same call. Entries that are not an address or domain are
    returned in ``invalid`` and the rest are still saved.
    """
    entries = split_entries(body.text)
    if len(entries) > MAX_ENTRIES_PER_REQUEST:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"At most {MAX_ENTRIES_PER_REQUEST} entries at a time.",
        )

    existing = {rule.pattern: rule for rule in await _rules_for(db, client.id)}
    touched: dict[str, UcInboxSenderRule] = {}
    invalid: list[SenderRuleRejected] = []
    added = changed = unchanged = 0
    for entry in entries:
        try:
            pattern = normalize_pattern(entry)
        except InvalidSenderPattern as exc:
            invalid.append(SenderRuleRejected(value=entry[:256], reason=str(exc)))
            continue
        if pattern in touched:
            # ``a@b.com`` and ``A@B.com`` in one paste: the first one wins.
            continue
        rule = existing.get(pattern)
        if rule is None:
            rule = UcInboxSenderRule(
                carrier_id=client.id,
                pattern=pattern,
                action=body.action,
                created_by_id=current_user.id,
            )
            db.add(rule)
            added += 1
        elif rule.action != body.action:
            rule.action = body.action
            db.add(rule)
            changed += 1
        else:
            unchanged += 1
        touched[pattern] = rule

    await db.commit()
    for rule in touched.values():
        await db.refresh(rule)

    logger.info(
        "inbox_sender_rules_added",
        carrier_id=client.id,
        user_id=current_user.id,
        action=body.action,
        added=added,
        changed=changed,
        unchanged=unchanged,
        invalid=len(invalid),
    )
    return SenderRulesResult(
        rules=[SenderRuleRead.model_validate(r) for r in touched.values()],
        added=added,
        changed=changed,
        unchanged=unchanged,
        invalid=invalid,
    )


@router.delete(
    "/{rule_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="delete_inbox_sender_rule",
    summary="Delete an inbox sender rule",
)
async def delete_sender_rule(
    rule_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> None:
    """Remove a rule. Mail already filed away stays where it is."""
    rule = await UcInboxSenderRule.find(db, rule_id)
    # A rule of another carrier is "not found", not "forbidden": its id says
    # nothing this caller may know.
    if rule is None or rule.carrier_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Rule not found"
        )
    await rule.delete(db)
    logger.info(
        "inbox_sender_rule_deleted",
        carrier_id=client.id,
        user_id=current_user.id,
        rule_id=rule_id,
    )
