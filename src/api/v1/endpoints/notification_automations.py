from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.uc_automation_rule import UcAutomationRule
from fleetmule_core.services.notification_preferences_service import (
    get_event_catalog,
)
from sqlmodel import select

from src.api.agent_action import agent_action
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
)
from src.deps.rbac import require_carrier_permission
from src.schemas.notification import NotificationEventCatalogItem
from src.schemas.notification_automation import (
    NotificationAutomationCreate,
    NotificationAutomationRead,
    NotificationAutomationUpdate,
)
from src.services.telegram_destination_service import (
    normalize_chat_ids,
    partition_chat_ids,
    split_connected,
)

router = APIRouter()

logger = structlog.get_logger(__name__)


def _build_actions(emails: list[str], telegram_chat_ids: list[str]) -> dict:
    return {
        "type": "notify_channels",
        "emails": emails,
        "telegram_chat_ids": telegram_chat_ids,
    }


async def _refuse_unconnected_chat_ids(
    db, carrier_id: int, chat_ids: list[str]
) -> None:
    """422 on any chat id this carrier has not connected.

    Without this a rule can name any chat the bot can reach — another
    carrier's group, or a stranger's DM — and the ``safety_event_created``
    path would ship the event text and its dashcam footage there. Delivery
    drops such an id too (see ``services/telegram_destination_service``);
    this is the half that gives the caller something to act on, which matters
    most on the agent surface, where the destination is chosen by a model
    from conversational input.
    """
    if not chat_ids:
        return

    _connected, unconnected = await partition_chat_ids(db, carrier_id, chat_ids)
    if not unconnected:
        return

    logger.warning(
        "notification_automation_telegram_destination_refused",
        carrier_id=carrier_id,
        unconnected_chat_ids=unconnected,
    )
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=(
            "Telegram chat IDs not connected to this carrier: "
            f"{', '.join(unconnected)}. Connect the chat to this carrier "
            "before using it in an automation."
        ),
    )


@router.get(
    "/events",
    response_model=list[NotificationEventCatalogItem],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_notification_automation_events",
)
async def list_notification_automation_events(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List selectable notification events for the automations UI.

    Carrier-scoped proxy over the global (static) event catalog — kept
    under this resource so the automations settings UI can source its
    event dropdown from the same base path as the rest of the CRUD.
    """
    return get_event_catalog()


@router.get(
    "/",
    response_model=list[NotificationAutomationRead],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_notification_automations",
)
async def list_notification_automations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List notification automation rules for this carrier."""
    stmt = (
        select(UcAutomationRule)
        .where(UcAutomationRule.carrier_id == client.id)
        .order_by(UcAutomationRule.created_at.desc())
    )
    result = await db.exec(stmt)
    rules = result.all()
    return [NotificationAutomationRead.from_model(rule) for rule in rules]


@router.post(
    "/",
    response_model=NotificationAutomationRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="create_notification_automation",
    openapi_extra=agent_action("create_automation"),
)
async def create_notification_automation(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    automation_in: NotificationAutomationCreate,
) -> Any:
    """Create a new notification automation rule for this carrier."""
    if not automation_in.emails and not automation_in.telegram_chat_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one of emails or telegram_chat_ids is required",
        )

    await _refuse_unconnected_chat_ids(db, client.id, automation_in.telegram_chat_ids)

    rule = UcAutomationRule(
        carrier_id=client.id,
        name=automation_in.name,
        description=automation_in.description,
        event_name=automation_in.event_names[0],
        event_names=automation_in.event_names,
        conditions={},
        actions=_build_actions(automation_in.emails, automation_in.telegram_chat_ids),
        active=automation_in.active,
    )
    await rule.save(db)
    logger.info(
        "notification_automation_created",
        rule_id=rule.id,
        carrier_id=client.id,
        event_names=rule.event_names,
    )
    return NotificationAutomationRead.from_model(rule)


@router.patch(
    "/{automation_id}",
    response_model=NotificationAutomationRead,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="update_notification_automation",
    openapi_extra=agent_action("create_automation"),
)
async def update_notification_automation(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    automation_id: int,
    automation_in: NotificationAutomationUpdate,
) -> Any:
    """Update a notification automation rule."""
    rule = await UcAutomationRule.find(db, automation_id)
    if rule is None or rule.carrier_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification automation not found",
        )

    update_data = automation_in.model_dump(exclude_unset=True)

    # PATCH semantics: an explicit ``null`` is meaningless for these fields
    # (they are NOT NULL / list-typed) — drop it rather than 500 on the
    # NOT-NULL constraint or poison the derived actions dict. ``description``
    # is nullable, so an explicit null there is a legitimate "clear".
    for key in ("name", "active", "event_names", "emails", "telegram_chat_ids"):
        if key in update_data and update_data[key] is None:
            del update_data[key]

    event_names = update_data.pop("event_names", None)
    if event_names is not None:
        update_data["event_names"] = event_names
        update_data["event_name"] = event_names[0]

    telegram_supplied = "telegram_chat_ids" in update_data
    channels_changed = "emails" in update_data or telegram_supplied
    emails = update_data.pop(
        "emails", rule.actions.get("emails", []) if rule.actions else []
    )
    telegram_chat_ids = update_data.pop(
        "telegram_chat_ids",
        rule.actions.get("telegram_chat_ids", []) if rule.actions else [],
    )

    if channels_changed and not emails and not telegram_chat_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one of emails or telegram_chat_ids is required",
        )

    # Only ids this update would *add* are checked, not every id it sends.
    # Gating on whether the field was supplied does not survive either real
    # caller: the settings form seeds the list from the stored rule and
    # resends it on every save (fleetmule-platform-web,
    # ``AutomationsPage.tsx`` → ``NotificationAutomationFormDialog``), so a
    # rename arrives carrying the stored ids, and that page's list-view
    # active toggle PATCHes ``{"active": ...}`` alone, so
    # checking the merged list instead would 422 the one edit that turns a
    # bad rule off. Both would fail on a destination that predates this
    # check, which is the case create-time validation cannot have seen.
    #
    # Introducing an unconnected id is still refused, which is the property
    # that matters: a rule cannot gain a destination outside the carrier.
    # Ones already stored stay until the caller removes them and are dropped
    # at delivery, where they are logged against a real event.
    stored_chat_ids = normalize_chat_ids(
        rule.actions.get("telegram_chat_ids", []) if rule.actions else []
    )
    _already_stored, newly_added = split_connected(telegram_chat_ids, stored_chat_ids)
    await _refuse_unconnected_chat_ids(db, client.id, newly_added)

    for field, value in update_data.items():
        setattr(rule, field, value)

    if channels_changed:
        rule.actions = _build_actions(emails, telegram_chat_ids)

    await rule.save(db)
    return NotificationAutomationRead.from_model(rule)


@router.delete(
    "/{automation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="delete_notification_automation",
    openapi_extra=agent_action("create_automation"),
)
async def delete_notification_automation(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    automation_id: int,
) -> None:
    """Delete a notification automation rule."""
    rule = await UcAutomationRule.find(db, automation_id)
    if rule is None or rule.carrier_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification automation not found",
        )
    await rule.delete(db)
