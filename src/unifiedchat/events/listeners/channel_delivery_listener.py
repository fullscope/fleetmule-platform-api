import structlog

from src.unifiedchat.events.dispatcher import EventContext
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.contact import UcContact
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import (
    ChannelType,
    MessageStatus,
    MessageType,
    UcMessage,
)

logger = structlog.get_logger(__name__)


async def on_channel_delivery_event(payload: dict, ctx: EventContext):
    """Deliver outgoing messages to the external channel (e.g. Telegram).

    Listens to MESSAGE_CREATED events. If the message is outgoing and the
    inbox channel is Telegram, sends the message via the Telegram Bot API.
    """
    logger.info(
        "on_channel_delivery_event",
        message_id=payload.get("message_id"),
    )

    message_id = payload.get("message_id")
    if not message_id:
        return

    async with ctx.db_session_factory() as db:
        message = await UcMessage.find(db, message_id)
        if not message:
            return

        logger.info(
            "on_channel_delivery_event" + message.channel_type,
            channel_type=message.channel_type,
            message_inbox_id=message.inbox_id,
        )

        # Only deliver outgoing messages that haven't been sourced yet
        if message.message_type != MessageType.outgoing:
            return
        if message.status == MessageStatus.sent:
            return
        # if message.private:
        #     return

        conversation = await UcConversation.find(db, message.conversation_id)
        if not conversation:
            return
        contact = await UcContact.find(db, conversation.contact_id)
        if not contact:
            return

        logger.info(
            "on_channel_delivery_event" + message.channel_type,
            channel_type=message.channel_type,
            message_inbox_id=message.inbox_id,
        )

        if message.channel_type == ChannelType.email:
            inbox = await UcInbox.find(db, message.inbox_id)
            if not inbox:
                return
            inbox_id = inbox.agentmail_mailbox_id

            await _deliver_email(db, message, contact.email, inbox_id, ctx)

        if message.channel_type == ChannelType.telegram:
            # For group/supergroup conversations the target is the group
            # chat_id stored in additional_attributes, not the individual
            # contact's telegram_id.
            attrs = conversation.additional_attributes or {}
            telegram_target = attrs.get("telegram_chat_id") or contact.telegram_id
            await _deliver_telegram(db, message, telegram_target, ctx)


async def _deliver_email(
    db, message: UcMessage, target_email: str, mailbox_id: str, ctx: EventContext
):
    """Send the message to the contact's email via AgentMail."""
    from src.unifiedchat.services.email.agentmail_client import send_email

    attrs = message.content_attributes or {}
    subject = attrs.get("subject", "")
    body_html = attrs.get("body_html", message.content or "")
    attachments = attrs.get("attachments")
    in_reply_to = attrs.get("in_reply_to")

    try:
        result = await send_email(
            mailbox_id=mailbox_id,
            to=target_email,
            subject=subject,
            body_html=body_html,
            attachments=attachments,
            in_reply_to=in_reply_to,
        )
        source_id = getattr(result, "message_id", None) or getattr(result, "id", None)
        message.source_id = str(source_id) if source_id else None
        message.status = MessageStatus.sent
        await message.save(db)
    except Exception:
        logger.exception(
            "email_delivery_failed",
            message_id=message.id,
            to=target_email,
            mailbox_id=mailbox_id,
        )
        message.status = MessageStatus.failed
        await message.save(db)

    await _publish_message_status(message, ctx)


async def _publish_message_status(message: UcMessage, ctx: EventContext):
    """Publish MESSAGE_UPDATED so the frontend reflects the new status."""
    import json

    payload = {
        "message_id": message.id,
        "conversation_id": message.conversation_id,
        "inbox_id": message.inbox_id,
        "account_id": message.conversation.account_id,
        "status": message.status,
    }
    await ctx.redis.publish(EventType.MESSAGE_UPDATED.value, json.dumps(payload))


async def _deliver_telegram(
    db, message: UcMessage, telegram_id: str | None, ctx: EventContext
):
    """Send the message to Telegram via the Bot API."""
    if not telegram_id:
        logger.warning(
            "telegram_delivery_skipped_no_telegram_id",
            message_id=message.id,
        )
        return

    from src.unifiedchat.config import settings

    bot_token = settings.telegram_bot_token
    if not bot_token:
        logger.error("telegram_bot_token_missing")
        return

    import httpx

    send_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    text = message.content or ""

    # Extract reply_to_message_id from content_attributes for threaded replies
    attrs = message.content_attributes or {}
    reply_to = attrs.get("reply_to_message")
    reply_to_message_id = (
        reply_to.get("message_id") if isinstance(reply_to, dict) else None
    )

    try:
        async with httpx.AsyncClient(timeout=30.0) as http:
            payload: dict = {
                "chat_id": telegram_id,
                "text": text,
                "parse_mode": "Markdown",
            }
            if reply_to_message_id:
                payload["reply_to_message_id"] = reply_to_message_id
            response = await http.post(send_url, json=payload)

            if response.status_code == 200 and response.json().get("ok"):
                source_id = response.json()["result"]["message_id"]
                message.source_id = str(source_id)
                message.status = MessageStatus.sent
                await message.save(db)
                logger.info(
                    "telegram_message_delivered",
                    chat_id=telegram_id,
                    message_id=message.id,
                    source_id=source_id,
                )
                await _publish_message_status(message, ctx)
                return

            # Retry without parse_mode if Telegram can't parse entities
            if (
                response.status_code == 400
                and "can't parse entities" in response.text.lower()
            ):
                logger.warning("telegram_parse_mode_fallback", chat_id=telegram_id)
                fallback_payload: dict = {"chat_id": telegram_id, "text": text}
                if reply_to_message_id:
                    fallback_payload["reply_to_message_id"] = reply_to_message_id
                response = await http.post(send_url, json=fallback_payload)
                if response.status_code == 200 and response.json().get("ok"):
                    source_id = response.json()["result"]["message_id"]
                    message.source_id = str(source_id)
                    message.status = MessageStatus.sent
                    await message.save(db)
                    await _publish_message_status(message, ctx)
                    return

            logger.warning(
                "telegram_send_failed",
                chat_id=telegram_id,
                status_code=response.status_code,
                response_body=response.text[:200],
            )
    except Exception:
        logger.exception(
            "telegram_delivery_failed",
            message_id=message.id,
            chat_id=telegram_id,
        )

    message.status = MessageStatus.failed
    await message.save(db)
    await _publish_message_status(message, ctx)
