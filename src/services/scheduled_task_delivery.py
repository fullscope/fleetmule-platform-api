"""Output delivery for scheduled task results — routes to Telegram, email, and in-app."""

from __future__ import annotations

import structlog
from fleetmule_core.models.notification import NotificationType
from fleetmule_core.models.scheduled_task import ScheduledTask, ScheduledTaskRun
from sqlalchemy.ext.asyncio import AsyncSession

from src.settings import get_settings

logger = structlog.get_logger()


async def deliver_output(
    db: AsyncSession,
    task: ScheduledTask,
    run: ScheduledTaskRun,
    skip_channels: set[str] | None = None,
) -> None:
    """Deliver task run output to all configured channels."""
    channels = (
        task.delivery_channels if task.delivery_channels is not None else ["in_app"]
    )
    delivered: list[str] = []
    skip = skip_channels or set()

    output_text = run.output_text or "(no output)"

    for channel in channels:
        if channel in skip:
            logger.info(
                "delivery_channel_skipped_agent_handled",
                channel=channel,
                task_id=task.id,
                run_id=run.id,
            )
            delivered.append(channel)
            continue
        try:
            if channel == "in_app":
                await _deliver_in_app(db, task, output_text)
                delivered.append("in_app")

            elif channel == "telegram":
                success = await _deliver_telegram(task, output_text)
                if success:
                    delivered.append("telegram")

            elif channel == "email":
                success = await _deliver_email(task, output_text)
                if success:
                    delivered.append("email")

        except Exception:
            logger.error(
                "delivery_channel_error",
                channel=channel,
                task_id=task.id,
                run_id=run.id,
                exc_info=True,
            )

    run.delivered_channels = delivered
    db.add(run)
    await db.commit()

    logger.info(
        "delivery_complete",
        task_id=task.id,
        run_id=run.id,
        delivered=delivered,
    )


async def _deliver_in_app(
    db: AsyncSession,
    task: ScheduledTask,
    output_text: str,
) -> None:
    """Create in-app notifications for all client users."""
    from src.services.notification_service import notify_client_users

    await notify_client_users(
        client_id=task.client_id,
        type=NotificationType.system,
        title=f"Scheduled Report: {task.name}",
        message=output_text[:500],
        db=db,
    )


async def _deliver_telegram(
    task: ScheduledTask,
    output_text: str,
) -> bool:
    """Send output as a Telegram text message to all configured chat IDs."""
    settings = get_settings()
    bot_token = getattr(settings, "TELEGRAM_BOT_TOKEN", None)
    chat_ids = task.telegram_chat_ids or []

    if not bot_token or not chat_ids:
        logger.warning(
            "telegram_delivery_skipped",
            task_id=task.id,
            reason="missing bot_token or chat_ids",
        )
        return False

    from src.services.telegram_share_service import TelegramShareService

    tg = TelegramShareService(bot_token)
    # Truncate to Telegram's 4096 char limit
    message = f"*{task.name}*\n\n{output_text[:4000]}"

    success = False
    for chat_id in chat_ids:
        result = await tg.send_message(chat_id=chat_id, text=message)
        if result:
            success = True
    return success


async def _deliver_email(
    task: ScheduledTask,
    output_text: str,
) -> bool:
    """Send output as an email report."""
    recipients = task.email_recipients
    if not recipients:
        logger.warning(
            "email_delivery_skipped", task_id=task.id, reason="no recipients"
        )
        return False

    try:
        from fleetmule_core.integrations.email import get_email_service

        email_service = get_email_service()
        for recipient in recipients:
            email_service._send_email_raw(
                to=recipient,
                subject=f"Fleetmule Report: {task.name}",
                html=f"<h2>{task.name}</h2><pre>{output_text}</pre>",
                from_email=email_service.get_inbox("default"),
            )
        return True
    except Exception:
        logger.error("email_delivery_error", task_id=task.id, exc_info=True)
        return False
