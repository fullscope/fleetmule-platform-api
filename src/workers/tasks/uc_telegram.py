"""Celery task: process Telegram webhook events."""

import copy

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


@app.task(
    name="src.workers.tasks.uc_telegram.finalize_telegram_media_group",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def finalize_telegram_media_group(chat_id: str, media_group_id: str):
    """Celery task: collapse a buffered Telegram album into one message.

    Scheduled (debounced) by each album image; only the firing that runs after
    the buffer has been quiet for ``DEBOUNCE_SECONDS`` wins the atomic claim and
    actually creates the grouped message.
    """
    run_async(_finalize_telegram_media_group_async(chat_id, media_group_id))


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

    from redis.asyncio import Redis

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
        inbox = await _resolve_inbox(db, chat_id, chat_type)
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
                message = payload["message"]
                if message.get("media_group_id"):
                    # Album: buffer each image and debounce a finalize task that
                    # collapses the whole group into one grouped message.
                    await _buffer_media_group_image(redis, chat_id, message)
                else:
                    service = TelegramIncomingMessageService(
                        db=db,
                        chat_id=chat_id,
                        chat_type=chat_type,
                        chat_title=chat_title,
                        inbox=inbox,
                        dispatcher=dispatcher,
                    )
                    await service.process(message)

            logger.info("telegram_task_completed", chat_id=chat_id)
        finally:
            await redis.aclose()


async def _resolve_inbox(db, chat_id: str, chat_type: str):
    """Resolve the inbox an inbound Telegram chat routes to.

    Prefers the carrier-owned custom inbox whose ``telegram_id`` matches the
    chat_id.  Direct messages fall back to the platform primary inbox; group/
    supergroup messages without a matching custom inbox return ``None`` (ignored
    rather than dumped into the shared primary inbox).
    """
    from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
    from sqlmodel import select

    from src.services.unifiedchat_service.inbox_identifiers import first_inbox_where

    inbox = await first_inbox_where(
        db, UcInbox.telegram_id == chat_id, UcInbox.type == UcInboxType.custom
    )

    if not inbox and chat_type == "private":
        inbox = (
            await db.exec(select(UcInbox).where(UcInbox.type == UcInboxType.primary))
        ).first()

    return inbox


async def _buffer_media_group_image(redis, chat_id: str, message_data: dict) -> None:
    """Buffer one album image in Redis and (re)schedule the debounced finalize."""
    from src.services.unifiedchat_service.telegram.incoming import (
        TelegramIncomingMessageService,
    )
    from src.services.unifiedchat_service.telegram.media_group import (
        DEBOUNCE_SECONDS,
        buffer_image,
        extract_album_item,
    )

    media_group_id = str(message_data["media_group_id"])
    item = extract_album_item(message_data)
    if item is None:
        logger.info("telegram_media_group_no_media", chat_id=chat_id)
        return

    file_id = item.get("telegram_file_id")
    if file_id:
        file_path = await TelegramIncomingMessageService._resolve_telegram_file_path(
            file_id
        )
        if file_path:
            item["telegram_file_path"] = file_path
    item["telegram_message_id"] = message_data.get("message_id")
    item["_caption"] = message_data.get("caption")

    await buffer_image(redis, chat_id, media_group_id, item, message_data)

    finalize_telegram_media_group.apply_async(
        args=[chat_id, media_group_id],
        countdown=DEBOUNCE_SECONDS,
    )


async def _finalize_telegram_media_group_async(chat_id: str, media_group_id: str):
    from redis.asyncio import Redis

    from src.services.unifiedchat_service.telegram.media_group import (
        claim_group,
        restore_group,
    )
    from src.settings import settings

    redis = Redis.from_url(settings.REDIS_URL)
    try:
        claim = await claim_group(redis, chat_id, media_group_id)
        if claim is None:
            # Still debounced (more images expected) or already drained.
            return
        envelope, claimed = claim
        if not claimed:
            return
        try:
            await _finalize_claimed_media_group(
                redis, chat_id, media_group_id, envelope, copy.deepcopy(claimed)
            )
        except Exception:
            # The claim emptied the buffer; without this the retry finds
            # nothing and the album is gone. A retry after the message was
            # stored finds it stored and only finishes what was left.
            try:
                await restore_group(redis, chat_id, media_group_id, envelope, claimed)
            except Exception:
                logger.exception(
                    "telegram_media_group_restore_failed",
                    chat_id=chat_id,
                    media_group_id=media_group_id,
                )
            raise
    finally:
        await redis.aclose()


async def _finalize_claimed_media_group(
    redis, chat_id: str, media_group_id: str, envelope: dict, attachments: list
) -> None:
    from fleetmule_core.models.uc_message import ContentType

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.telegram.incoming import (
        PreparedMessage,
        TelegramIncomingMessageService,
    )

    chat = envelope.get("chat", {})
    chat_type = chat.get("type", "private")
    chat_title = chat.get("title")

    # First non-empty caption wins; drop the transient key from every item.
    caption: str | None = None
    for att in attachments:
        cap = att.pop("_caption", None)
        if cap and caption is None:
            caption = cap

    first = attachments[0]
    mime = str(first.get("mime_type", ""))
    if mime.startswith("image/"):
        content_type = ContentType.image
    elif mime.startswith("video/"):
        content_type = ContentType.video
    else:
        content_type = ContentType.file

    content_attributes = {
        "file_name": first.get("file_name"),
        "mime_type": first.get("mime_type"),
        "file_size": first.get("file_size"),
        "attachments": attachments,
        "media_group_id": media_group_id,
    }

    async with get_async_db_with_factory() as (db, session_factory):
        inbox = await _resolve_inbox(db, chat_id, chat_type)
        if not inbox:
            logger.info("telegram_media_group_no_inbox", chat_id=chat_id)
            return

        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)
        service = TelegramIncomingMessageService(
            db=db,
            chat_id=chat_id,
            chat_type=chat_type,
            chat_title=chat_title,
            inbox=inbox,
            dispatcher=dispatcher,
        )
        await service.process(
            envelope,
            prepared=PreparedMessage(
                content=caption,
                content_type=content_type,
                content_attributes=content_attributes,
            ),
        )
        logger.info(
            "telegram_media_group_finalized",
            chat_id=chat_id,
            media_group_id=media_group_id,
            count=len(attachments),
        )


async def _migrate_group_chat(
    db, old_chat_id: str, new_chat_id: str, chat_title: str | None
):
    """Carry a Telegram group's records over to its supergroup's chat id.

    An upgraded group gets a new chat id, and every later message arrives
    under it. Everything keyed on the old id moves with it: the inbox bound to
    the group (or later messages find no inbox and are dropped), the group's
    contact and its inbox link (or the next message makes a second contact),
    and its conversations (or a new thread starts beside the old one).

    Nothing is deleted. A conversation already started under the new id — a
    message that beat the migration event here — has its messages moved into
    the group's existing thread and is archived empty.
    """
    from fleetmule_core.models.uc_channel_telegram import ChannelTelegram
    from fleetmule_core.models.uc_contact import UcContact
    from fleetmule_core.models.uc_contact_inbox import UcContactInbox
    from fleetmule_core.models.uc_conversation import (
        ConversationStatus,
        UcConversation,
    )
    from fleetmule_core.models.uc_inbox import UcInbox
    from fleetmule_core.models.uc_message import UcMessage
    from sqlalchemy import update
    from sqlmodel import select

    from src.services.unifiedchat_service.inbox_identifiers import (
        identifier_held_elsewhere,
    )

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

    inboxes = (
        await db.exec(
            select(UcInbox)
            .where(UcInbox.telegram_id == old_chat_id)
            .order_by(UcInbox.id.asc())
        )
    ).all()
    for inbox in inboxes:
        # One inbox per chat id (``inbox_identifiers``): when another inbox —
        # or a legacy duplicate moved just before this one — already holds
        # the new id, this one keeps the old id rather than become a second
        # receiver of the supergroup's messages.
        if await identifier_held_elsewhere(
            db, "telegram_id", new_chat_id, inbox_id=inbox.id
        ):
            await db.commit()
            logger.warning(
                "telegram_inbox_migration_conflict",
                inbox_id=inbox.id,
                new_chat_id=new_chat_id,
            )
            continue
        inbox.telegram_id = new_chat_id
        await inbox.save(db)
        logger.info("telegram_inbox_migrated", inbox_id=inbox.id)

    links = (
        await db.exec(
            select(UcContactInbox).where(UcContactInbox.source_id == old_chat_id)
        )
    ).all()
    for link in links:
        taken = (
            await db.exec(
                select(UcContactInbox.id).where(
                    UcContactInbox.inbox_id == link.inbox_id,
                    UcContactInbox.source_id == new_chat_id,
                )
            )
        ).first()
        if taken is None:
            link.source_id = new_chat_id
            await link.save(db)

    contacts = (
        await db.exec(select(UcContact).where(UcContact.telegram_id == old_chat_id))
    ).all()
    for contact in contacts:
        contact.telegram_id = new_chat_id
        await contact.save(db)

    # Update conversations that reference the old chat_id
    old_conversations = (
        await db.exec(
            select(UcConversation)
            .where(UcConversation.identifier == old_chat_id)
            .order_by(UcConversation.id)
        )
    ).all()
    started_under_new = (
        await db.exec(
            select(UcConversation)
            .where(UcConversation.identifier == new_chat_id)
            .order_by(UcConversation.id)
        )
    ).all()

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

    by_inbox = {conv.inbox_id: conv for conv in reversed(old_conversations)}
    for conv in started_under_new:
        thread = by_inbox.get(conv.inbox_id)
        if thread is None:
            continue
        await db.exec(
            update(UcMessage)
            .where(UcMessage.conversation_id == conv.id)
            .values(conversation_id=thread.id)
        )
        conv.identifier = None
        conv.status = ConversationStatus.archived
        await conv.save(db)
        logger.info(
            "telegram_conversation_folded_into_thread",
            conversation_id=conv.id,
            thread_id=thread.id,
        )
