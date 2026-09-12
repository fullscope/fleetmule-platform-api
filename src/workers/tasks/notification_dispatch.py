"""Celery tasks: notification delivery for email, Telegram, and automation rules.

Three tasks are registered here:

- ``notifications.send_email``       — deliver an email notification to a user.
- ``notifications.send_telegram``    — deliver a Telegram message notification.
- ``notifications.dispatch_notification_automations``  — trigger matching UcAutomationRule rows.

All tasks use the async bridge pattern (``run_async``) and re-check user
preferences at delivery time so that a preference change after enqueue is
respected.

# TODO(task-34-followup): Alembic — add user_notification_preferences table
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_automation_rule import UcAutomationRule
from fleetmule_core.services.notification_automation_service import (
    deliver_to_custom_channels,
)
from fleetmule_core.services.telegram_share_service import (
    TelegramRateLimitError,
    TelegramShareService,
)

from src.api.agent_action import APPROVAL_SURFACES_IN_CORE
from src.services.telegram_destination_service import (
    drop_unconnected_chat_ids,
    get_connected_chat_ids,
)
from src.settings import settings
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Email dispatch
# ---------------------------------------------------------------------------


@app.task(
    name="notifications.send_email",
    autoretry_for=(Exception,),
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    time_limit=60,
    soft_time_limit=45,
)
def send_notification_email(user_id: int, payload: dict) -> None:
    """Deliver a notification email to *user_id*.

    Re-checks the user's email preference at delivery time so that a
    preference change after the task was enqueued is honoured.
    """
    run_async(_send_notification_email_async(user_id, payload))


async def _send_notification_email_async(user_id: int, payload: dict) -> None:
    from fleetmule_core.integrations.email import get_default_email_service
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.notification_preferences import (
        NotificationChannel,
        NotificationEventType,
    )
    from fleetmule_core.models.user import User
    from fleetmule_core.services.notification_email_builder import (
        build_notification_email_html,
    )
    from fleetmule_core.services.notification_preferences_service import (
        should_notify_user,
        user_has_role_for_event,
    )

    async with get_async_db() as db:
        user = await db.get(User, user_id)
        if not user or not user.email:
            logger.debug(
                "notification_email_skip_no_email",
                user_id=user_id,
            )
            return

        # Re-check preference at delivery time (may have changed since enqueue).
        try:
            event_type = NotificationEventType(payload["event_type"])
        except (KeyError, ValueError):
            logger.warning(
                "notification_email_skip_invalid_event_type",
                user_id=user_id,
                event_type=payload.get("event_type"),
            )
            return

        # Re-check RBAC role at delivery time (role may have been revoked
        # between enqueue and delivery).
        if not await user_has_role_for_event(
            db, user_id, payload["client_id"], event_type
        ):
            logger.debug(
                "notification_skip_role_revoked",
                user_id=user_id,
                event_type=event_type.value,
                client_id=payload["client_id"],
            )
            return

        if not await should_notify_user(
            db, user_id, event_type, NotificationChannel.email
        ):
            logger.debug(
                "notification_email_skip_preference",
                user_id=user_id,
                event_type=event_type.value,
            )
            return

        client_id = payload.get("client_id")
        carrier = await db.get(Client, client_id) if client_id else None
        carrier_name = carrier.name if carrier else "Fleetmule"

        subject, html = build_notification_email_html(
            title=payload.get("title", ""),
            message=payload.get("message", ""),
            action_url=payload.get("action_url"),
            carrier_name=carrier_name,
            frontend_base_url=settings.FRONTEND_BASE_URL,
            ai_summary=payload.get("ai_summary"),
            entity_name=payload.get("entity_name"),
        )

        entity_id = payload.get("entity_id", "na")
        idempotency_key = f"notif:{event_type.value}:{user_id}:{entity_id}"

        email_service = get_default_email_service()
        try:
            email_service.send_notification_email(
                to=user.email,
                subject=subject,
                html=html,
                idempotency_key=idempotency_key,
            )
        except Exception as exc:
            # Import ApiError lazily to avoid a hard dependency on agentmail at
            # module-level (provider may be resend or mock in some environments).
            try:
                from agentmail.core.api_error import ApiError as AgentMailApiError

                if isinstance(exc, AgentMailApiError):
                    logger.error(
                        "notification_email_send_failed",
                        user_id=user_id,
                        event_type=event_type.value,
                        api_error_status=exc.status_code,
                        api_error_body=str(exc.body),
                        error=str(exc),
                    )
                    raise
            except ImportError:
                pass
            logger.error(
                "notification_email_send_failed",
                user_id=user_id,
                event_type=event_type.value,
                error=str(exc),
            )
            raise
        logger.debug(
            "notification_email_sent",
            user_id=user_id,
            event_type=event_type.value,
            client_id=payload["client_id"],
            outcome="sent",
        )


# ---------------------------------------------------------------------------
# Telegram dispatch
# ---------------------------------------------------------------------------


def _inline_keyboard(buttons: object, base_url: str) -> dict | None:
    """Build a Telegram ``inline_keyboard`` from a payload's button rows.

    Two button kinds, and a button must carry exactly one of them:

    * ``url`` — a site-relative value is resolved against the frontend base URL
      here, because ``fleetmule-core`` builds the payload and has no frontend
      base URL of its own, exactly as with ``action_url``.
    * ``callback_data`` — posted back to ``fleetmule-agent-tgbot``, which routes
      it by prefix. Telegram rejects a value over 64 bytes, so an oversized one
      is dropped here rather than costing the whole message.

    Returns ``None`` for anything unusable rather than raising: a malformed
    button must cost the message its keyboard, never its delivery. Telegram
    rejects the whole ``sendMessage`` call on a bad ``reply_markup``, so a
    button we cannot build is the difference between a plain alert and no alert.
    """
    if not isinstance(buttons, list) or not buttons:
        return None
    rows: list[list[dict[str, str]]] = []
    for row in buttons:
        if not isinstance(row, list):
            continue
        built: list[dict[str, str]] = []
        for button in row:
            if not isinstance(button, dict):
                continue
            text = button.get("text")
            if not text:
                continue
            url = button.get("url")
            callback_data = button.get("callback_data")
            # Exactly one action. Telegram picks a winner when both are set,
            # and which one is not worth relying on.
            if bool(url) == bool(callback_data):
                continue
            if callback_data:
                if len(str(callback_data).encode("utf-8")) > 64:
                    logger.warning(
                        "telegram_callback_data_too_long",
                        prefix=str(callback_data)[:24],
                    )
                    continue
                built.append({"text": str(text), "callback_data": str(callback_data)})
                continue
            if not isinstance(url, str):
                # The payload is JSON off a queue, so the type is a claim, not
                # a guarantee. ``startswith`` on a non-string raises, and this
                # function's whole contract is that a malformed button costs
                # the keyboard and never the message.
                logger.warning(
                    "telegram_button_url_not_a_string", url_type=type(url).__name__
                )
                continue
            if url.startswith("/"):
                url = f"{base_url}{url}"
            elif not url.startswith(("http://", "https://")):
                # Neither site-relative nor absolute — not something Telegram
                # will accept, and not something to guess at.
                continue
            built.append({"text": str(text), "url": url})
        if built:
            rows.append(built)
    return {"inline_keyboard": rows} if rows else None


def _agent_action_keyboard(payload: dict) -> dict | None:
    """Approve and Reject buttons for a proposal notification, or ``None``.

    Pressed into the Telegram bot, whose callback handler decides the action as
    the person who pressed (``fleetmule_core.services.agent_actions.telegram``
    is the encoding both sides share). Always ``None`` at a core without that
    module, which is imported only past the check.
    """
    if (
        not APPROVAL_SURFACES_IN_CORE
        or payload.get("event_type") != "agent_action_proposed"
        or payload.get("entity_type") != "agent_action"
    ):
        return None
    carrier_id = payload.get("client_id")
    action_id = payload.get("entity_id")
    if not isinstance(carrier_id, int) or not isinstance(action_id, int):
        return None
    from fleetmule_core.services.agent_actions.telegram import (  # noqa: PLC0415
        decision_callback_data,
    )

    return {
        "inline_keyboard": [
            [
                {
                    "text": "Approve",
                    "callback_data": decision_callback_data(
                        carrier_id, action_id, approve=True
                    ),
                },
                {
                    "text": "Reject",
                    "callback_data": decision_callback_data(
                        carrier_id, action_id, approve=False
                    ),
                },
            ]
        ]
    }


@app.task(
    bind=True,
    name="notifications.send_telegram",
    autoretry_for=(Exception,),
    dont_autoretry_for=(SystemExit, KeyboardInterrupt, TelegramRateLimitError),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    time_limit=60,
    soft_time_limit=45,
)
def send_notification_telegram(self, user_id: int, payload: dict) -> None:
    """Deliver a Telegram notification message to *user_id*.

    Skips silently when the user has no ``telegram_chat_id`` configured.
    Re-checks the user's telegram preference at delivery time.
    """
    try:
        run_async(_send_notification_telegram_async(user_id, payload))
    except TelegramRateLimitError as exc:
        raise self.retry(countdown=exc.retry_after, exc=exc) from exc


async def _send_notification_telegram_async(user_id: int, payload: dict) -> None:
    from fleetmule_core.models.notification_preferences import (
        NotificationChannel,
        NotificationEventType,
    )
    from fleetmule_core.models.user import User
    from fleetmule_core.services.notification_preferences_service import (
        should_notify_user,
        user_has_role_for_event,
    )

    async with get_async_db() as db:
        user = await db.get(User, user_id)
        if not user:
            logger.debug("notification_telegram_skip_no_user", user_id=user_id)
            return

        if not user.telegram_chat_id:
            logger.debug(
                "notification_telegram_skip_no_chat_id",
                user_id=user_id,
            )
            return

        # Re-check preference at delivery time.
        try:
            event_type = NotificationEventType(payload["event_type"])
        except (KeyError, ValueError):
            logger.warning(
                "notification_telegram_skip_invalid_event_type",
                user_id=user_id,
                event_type=payload.get("event_type"),
            )
            return

        # Re-check RBAC role at delivery time (role may have been revoked
        # between enqueue and delivery).
        if not await user_has_role_for_event(
            db, user_id, payload["client_id"], event_type
        ):
            logger.debug(
                "notification_skip_role_revoked",
                user_id=user_id,
                event_type=event_type.value,
                client_id=payload["client_id"],
            )
            return

        if not await should_notify_user(
            db, user_id, event_type, NotificationChannel.telegram
        ):
            logger.debug(
                "notification_telegram_skip_preference",
                user_id=user_id,
                event_type=event_type.value,
            )
            return

        # Guard: skip delivery entirely when no bot token is configured.
        # This prevents 3 retries with exponential backoff when Telegram is
        # simply not set up in the current environment.
        bot_token = settings.TELEGRAM_BOT_TOKEN.get_secret_value()
        if not bot_token:
            logger.warning(
                "telegram_delivery_skipped",
                reason="TELEGRAM_BOT_TOKEN not configured",
                user_id=user_id,
                event_type=event_type.value,
            )
            return

        title = payload.get("title", "")
        message = payload.get("message", "")
        action_url = payload.get("action_url")
        ai_summary = payload.get("ai_summary")
        base_url = settings.FRONTEND_BASE_URL.rstrip("/")

        # Build Telegram Markdown message
        text = f"*{title}*\n\n{message}"
        if ai_summary:
            text += f"\n\n🤖 *Molly Summary:*\n{ai_summary}"

        reply_markup = _inline_keyboard(payload.get("telegram_buttons"), base_url)
        # The bare link is the fallback for a notification with no buttons. When
        # there are buttons they carry the same destination, so repeating it in
        # the body is noise.
        if action_url and reply_markup is None:
            text += f"\n\n{base_url}{action_url}"
        # Approve and Reject decide the action rather than open it, so a proposal
        # keeps its link above and gains these buttons below.
        if reply_markup is None:
            reply_markup = _agent_action_keyboard(payload)

        service = TelegramShareService(bot_token=bot_token)
        delivered = await service.send_message(
            chat_id=user.telegram_chat_id,
            text=text,
            reply_markup=reply_markup,
        )
        if not delivered:
            raise RuntimeError(
                f"Telegram delivery failed for chat_id={user.telegram_chat_id!r}"
            )
        logger.debug(
            "notification_telegram_sent",
            user_id=user_id,
            event_type=event_type.value,
            client_id=payload["client_id"],
            outcome="sent",
        )


# ---------------------------------------------------------------------------
# Automation dispatch
# ---------------------------------------------------------------------------


@app.task(
    name="notifications.dispatch_notification_automations",
    autoretry_for=(Exception,),
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    time_limit=120,
    soft_time_limit=90,
)
def dispatch_notification_automations(payload: dict) -> None:
    """Trigger ``UcAutomationRule`` rows that match the notification event.

    Queries active rules for ``carrier_id == payload["client_id"]``, then
    filters in Python for rules whose ``event_names`` (or, for legacy single-
    event rules, ``event_name``) includes the event. Per-carrier active rule
    counts are small, so the Python-side filtering step is cheap.
    For each matching rule the ``actions`` dict is evaluated against the
    payload.
    """
    run_async(_dispatch_notification_automations_async(payload))


async def _find_matching_automation_rules(
    db, carrier_id: int, event_type_value: str
) -> tuple[list[UcAutomationRule], int]:
    """Query active ``UcAutomationRule`` rows for *carrier_id* whose event
    matches *event_type_value*.

    Matching semantics: rule must be ``active`` and scoped to *carrier_id*;
    the event matches if it is present in ``event_names`` (or, for legacy
    single-event rules, falls back to ``[event_name]``).

    Returns ``(matching_rules, candidate_count)`` where *candidate_count* is
    the number of active rules for the carrier before event filtering (used
    for observability in the no-match debug log).

    Shared by the text-notification automation dispatcher
    (``_dispatch_notification_automations_async`` below) and the safety-event
    video dispatcher (``src/workers/tasks/safety_event_video_dispatch.py``)
    so both delivery paths apply identical rule-matching semantics.
    """
    from sqlmodel import select

    stmt = select(UcAutomationRule).where(
        UcAutomationRule.active.is_(True),
        UcAutomationRule.carrier_id == carrier_id,
    )
    result = await db.exec(stmt)
    candidate_rules = list(result.all())

    matching = [
        rule
        for rule in candidate_rules
        if event_type_value in (rule.event_names or [rule.event_name])
    ]
    return matching, len(candidate_rules)


async def _dispatch_notification_automations_async(payload: dict) -> None:
    event_type_value: str = payload.get("event_type", "")
    client_id: int | None = payload.get("client_id")

    if not event_type_value or client_id is None:
        logger.warning(
            "notification_automations_skip_missing_fields",
            event_type=event_type_value,
            client_id=client_id,
        )
        return

    async with get_async_db() as db:
        rules, candidate_count = await _find_matching_automation_rules(
            db, client_id, event_type_value
        )

        if not rules:
            logger.debug(
                "notification_automations_no_matching_rules",
                event_type=event_type_value,
                client_id=client_id,
                candidate_count=candidate_count,
            )
            return

        # Resolved once and shared across the rules, keyed by carrier so a
        # rule whose carrier differs from the dispatched one cannot be
        # filtered against the wrong carrier's chats. Every rule here belongs
        # to ``client_id`` today, so this holds one entry — but the key is
        # what keeps that an observation rather than something to remember.
        connected_by_carrier: dict[int, set[str]] = {}

        for rule in rules:
            try:
                await _execute_automation_rule(
                    rule, payload, db=db, connected_by_carrier=connected_by_carrier
                )
            except Exception as exc:
                logger.exception(
                    "notification_automations_rule_error",
                    rule_id=rule.id,
                    rule_name=rule.name,
                    event_type=event_type_value,
                    exc_info=exc,
                )

        logger.info(
            "notification_automations_dispatched",
            event_type=event_type_value,
            client_id=client_id,
            rule_count=len(rules),
        )


async def _execute_automation_rule(
    rule: UcAutomationRule,
    payload: dict,
    *,
    db=None,
    connected_by_carrier: dict[int, set[str]] | None = None,
) -> None:
    """Evaluate rule conditions and execute rule actions against the event payload.

    Conditions dict — simple key/value match against payload fields.
    If ``conditions`` is empty or all key/value pairs match, the rule fires.

    Actions dict — supports the following action types from the existing
    automation vocabulary:
    - ``{"type": "log", "message": "..."}`` — log an info message.
    - ``{"type": "notify_channels", "emails": [...], "telegram_chat_ids": [...]}``
      — deliver the notification payload to arbitrary email addresses and/or
      Telegram chat ids via ``deliver_to_custom_channels`` (Phase 1,
      fleetmule-core#150). Chat ids are first checked against the chats the
      rule's carrier has connected (``services/telegram_destination_service``);
      an unconnected one is dropped and logged.

    ``db`` is an optional open ``AsyncSession`` (supplied by the dispatcher).
    The ``notify_channels`` action uses it for two things: resolving the
    carrier's display name, which is best-effort and never blocks delivery;
    and reading the carrier's connected Telegram chats, which is not — with
    no session a destination cannot be verified, so every chat id is dropped
    rather than sent unverified. Emails are unaffected either way.

    ``connected_by_carrier`` is the dispatcher's per-event scratch cache for
    that second read, keyed by carrier id and filled here on first use. It is
    an optimisation only: omitted, this reads the set itself, which is what a
    caller invoking one rule should do. It must never be shared across events
    — a disconnect between them has to be seen.

    # TODO(task-34-followup): Extend _execute_automation_rule to support the
    # full automation action vocabulary from automation_runner.py (e.g.
    # send_email, send_sms, create_task actions).
    """
    # -- Condition evaluation: simple match-all --
    conditions = rule.conditions or {}
    for key, expected in conditions.items():
        actual = payload.get(key)
        if actual != expected:
            logger.debug(
                "notification_automations_condition_not_met",
                rule_id=rule.id,
                key=key,
                expected=expected,
                actual=actual,
            )
            return

    # -- Action execution --
    actions = rule.actions or {}
    action_type = actions.get("type")

    if action_type == "log":
        logger.info(
            "notification_automations_rule_log_action",
            rule_id=rule.id,
            rule_name=rule.name,
            message=actions.get("message", ""),
            payload_event_type=payload.get("event_type"),
        )
    elif action_type == "notify_channels":
        emails = actions.get("emails", [])

        # Read off the rule, not the payload: the rule's carrier is what
        # authorises its destinations and names it in an email. The
        # dispatcher only pairs a rule with its own carrier's payload, so the
        # two agree today — taking it from the rule keeps that so.
        carrier_id = rule.carrier_id

        connected_ids = None
        if db is not None and connected_by_carrier is not None:
            if carrier_id not in connected_by_carrier:
                connected_by_carrier[carrier_id] = await get_connected_chat_ids(
                    db, carrier_id
                )
            connected_ids = connected_by_carrier[carrier_id]

        telegram_chat_ids = await drop_unconnected_chat_ids(
            db,
            carrier_id,
            actions.get("telegram_chat_ids", []),
            connected_ids=connected_ids,
            rule_id=rule.id,
            event_type=payload.get("event_type"),
        )

        carrier_name = None
        if db is not None:
            from fleetmule_core.models.carrier import Carrier as Client

            carrier = await db.get(Client, carrier_id)
            carrier_name = carrier.name if carrier else None

        result = await deliver_to_custom_channels(
            payload,
            emails,
            telegram_chat_ids,
            carrier_name=carrier_name,
        )
        logger.info(
            "notification_automations_rule_notify_channels_action",
            rule_id=rule.id,
            rule_name=rule.name,
            payload_event_type=payload.get("event_type"),
            emails_sent=result.get("emails_sent", 0),
            telegram_sent=result.get("telegram_sent", 0),
            failure_count=len(result.get("failures", [])),
        )
    elif action_type is not None:
        # TODO(task-34-followup): Wire remaining action types from
        # automation_runner.AUTOMATION_HANDLERS vocabulary.
        logger.info(
            "notification_automations_rule_action_stub",
            rule_id=rule.id,
            rule_name=rule.name,
            action_type=action_type,
        )
    else:
        logger.debug(
            "notification_automations_rule_no_action_type",
            rule_id=rule.id,
        )
