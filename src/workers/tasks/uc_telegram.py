"""Celery task: process Telegram webhook events."""

import structlog

from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.uc_telegram.process_telegram_event",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_telegram_event(payload: dict):
    """Celery task: process a Telegram webhook event."""
    run_async(_process_telegram_event_async(payload))


async def _process_telegram_event_async(payload: dict):
    # Extract chat info from message or edited_message
    message_data = payload.get("message") or payload.get("edited_message") or {}
    chat = message_data.get("chat", {})
    chat_id = str(chat.get("id", ""))
    chat_type = chat.get("type", "private")
    chat_title = chat.get("title")

    logger.info(
        "telegram_task_started",
        chat_id=chat_id,
        chat_type=chat_type,
    )

    if not chat_id:
        logger.error("telegram_task_no_chat_id")
        return

    from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
    from redis.asyncio import Redis
    from sqlmodel import select

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.telegram.incoming import (
        TelegramIncomingMessageService,
    )
    from src.services.unifiedchat_service.telegram.update import (
        TelegramUpdateMessageService,
    )
    from src.settings import settings

    # Handle group → supergroup migration
    migrate_to_chat_id = message_data.get("migrate_to_chat_id")
    if migrate_to_chat_id:
        new_chat_id = str(migrate_to_chat_id)
        logger.info(
            "telegram_group_migration",
            old_chat_id=chat_id,
            new_chat_id=new_chat_id,
        )
        async with get_async_db_with_factory() as (db, _session_factory):
            await _migrate_group_chat(db, chat_id, new_chat_id, chat_title)
        return

    async with get_async_db_with_factory() as (db, session_factory):
        # Route the incoming Telegram message to the carrier-owned custom inbox
        # whose ``telegram_id`` matches the chat_id from the webhook payload.
        # If no custom inbox matches, fall back to the platform-level primary
        # inbox so messages from unconfigured chats still land somewhere.
        inbox = (
            await db.exec(
                select(UcInbox).where(
                    UcInbox.telegram_id == chat_id,
                    UcInbox.type == UcInboxType.custom,
                )
            )
        ).first()

        if not inbox and chat_type == "private":
            # Only direct messages fall back to the platform primary inbox.
            # Group/supergroup messages without a matching custom inbox are
            # ignored rather than dumped into the shared primary inbox.
            inbox = (
                await db.exec(
                    select(UcInbox).where(UcInbox.type == UcInboxType.primary)
                )
            ).first()

        if not inbox:
            logger.info(
                "telegram_ignored_no_inbox",
                chat_id=chat_id,
            )
            return

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            if "edited_message" in payload and payload["edited_message"]:
                service = TelegramUpdateMessageService(db=db)
                await service.process(payload["edited_message"])
            elif "message" in payload and payload["message"]:
                service = TelegramIncomingMessageService(
                    db=db,
                    chat_id=chat_id,
                    chat_type=chat_type,
                    chat_title=chat_title,
                    inbox=inbox,
                    dispatcher=dispatcher,
                )
                await service.process(payload["message"])

            logger.info("telegram_task_completed", chat_id=chat_id)
        finally:
            await redis.aclose()


async def _migrate_group_chat(
    db, old_chat_id: str, new_chat_id: str, chat_title: str | None
):
    """Update ChannelTelegram and UcConversation records when a Telegram
    group is upgraded to a supergroup."""
    from fleetmule_core.models.uc_channel_telegram import ChannelTelegram
    from fleetmule_core.models.uc_conversation import UcConversation
    from sqlmodel import select

    # Update ChannelTelegram
    result = await db.exec(
        select(ChannelTelegram).where(ChannelTelegram.chat_id == old_chat_id)
    )
    old_channel = result.first()

    result = await db.exec(
        select(ChannelTelegram).where(ChannelTelegram.chat_id == new_chat_id)
    )
    existing_channel = result.first()

    if old_channel and existing_channel:
        # A channel for the new chat_id already exists (e.g. from a message
        # that arrived via the supergroup before the migration event).
        # Delete the stale old-chat-id record to avoid a unique violation.
        await old_channel.delete(db)
        logger.info(
            "telegram_channel_old_deleted",
            old_chat_id=old_chat_id,
            new_chat_id=new_chat_id,
        )
    elif old_channel:
        old_channel.chat_id = new_chat_id
        old_channel.chat_type = "supergroup"
        if chat_title:
            old_channel.chat_title = chat_title
        await old_channel.save(db)
        logger.info(
            "telegram_channel_migrated",
            old_chat_id=old_chat_id,
            new_chat_id=new_chat_id,
        )

    # Update conversations that reference the old chat_id
    result = await db.exec(
        select(UcConversation).where(UcConversation.identifier == old_chat_id)
    )
    old_conversations = result.all()

    # Check if conversations already exist for the new chat_id
    result = await db.exec(
        select(UcConversation).where(UcConversation.identifier == new_chat_id)
    )
    existing_new = result.all()

    if existing_new:
        # Conversations for the new chat_id already exist; remove the stale
        # old-chat-id conversations to avoid duplicate threads.
        for conv in old_conversations:
            await conv.delete(db)
        if old_conversations:
            logger.info(
                "telegram_conversations_old_deleted",
                old_chat_id=old_chat_id,
                new_chat_id=new_chat_id,
                count=len(old_conversations),
            )
    else:
        for conv in old_conversations:
            conv.identifier = new_chat_id
            conv.telegram_chat_type = "supergroup"
            if chat_title:
                conv.telegram_chat_title = chat_title
            conv.additional_attributes = {
                **conv.additional_attributes,
                "telegram_chat_id": new_chat_id,
            }
            await conv.save(db)
        if old_conversations:
            logger.info(
                "telegram_conversations_migrated",
                old_chat_id=old_chat_id,
                new_chat_id=new_chat_id,
                count=len(old_conversations),
            )
