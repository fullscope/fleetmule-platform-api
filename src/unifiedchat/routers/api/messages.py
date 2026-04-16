from datetime import UTC, datetime
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.dependencies import (
    AccountScope,
    UcCurrentUser,
    get_uc_db,
    get_uc_dispatcher,
)
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.contact import UcContact
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.conversation_participant import UcConversationParticipant
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from src.unifiedchat.schemas.message import MessageCreate, MessageRead


def _resolve_channel_type(inbox: UcInbox, explicit: str | None = None) -> str | None:
    """Derive channel_type from the inbox when not explicitly provided."""
    if explicit:
        return explicit
    if inbox.email or inbox.agentmail_mailbox_id:
        return ChannelType.email
    if inbox.telegram_id:
        return ChannelType.telegram
    if inbox.phone_number:
        return ChannelType.sms
    return None


logger = structlog.get_logger(__name__)
router = APIRouter()


def _resolve_sender_info(user: Any) -> tuple[str | None, str | None]:
    """Return (sender_name, sender_email) from the authenticated user."""
    parts = [getattr(user, "first_name", None), getattr(user, "last_name", None)]
    name = " ".join(p for p in parts if p) or None
    email = getattr(user, "email", None)
    return name, email


@router.get("/", response_model=list[MessageRead])
async def list_messages(
    conversation_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List messages for a conversation."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    if account_scope is not None and conversation.account_id not in account_scope:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    result = await db.exec(
        select(UcMessage)
        .where(UcMessage.conversation_id == conversation_id)
        .order_by(UcMessage.created_at.asc())
    )
    all_msgs = result.all()

    messages = [MessageRead.model_validate(msg) for msg in all_msgs]
    logger.info(
        "messages_listed",
        conversation_id=conversation_id,
        count=len(messages),
    )
    return messages


@router.post("/", response_model=MessageRead, status_code=status.HTTP_201_CREATED)
async def create_message(
    conversation_id: int,
    body: MessageCreate,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Create a new outgoing message in a conversation."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    if account_scope is not None and conversation.account_id not in account_scope:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    inbox_id = conversation.inbox_id
    inbox = await UcInbox.find(db, inbox_id)

    channel_type = body.channel_type
    if not channel_type and inbox:
        channel_type = _resolve_channel_type(inbox, body.channel_type)

    builder = MessageBuilder(
        db=db,
        account_id=conversation.account_id,
        conversation_id=conversation.id,
        inbox_id=inbox_id,
    )
    # Resolve sender name/email: prefer values from request body, fall back to current user
    fallback_name, fallback_email = _resolve_sender_info(current_user)
    sender_name = body.sender_name or fallback_name
    sender_email = body.sender_email or fallback_email

    message = await builder.create(
        content=body.content,
        content_type=body.content_type,
        message_type=body.message_type,
        private=body.private,
        content_attributes=body.content_attributes or {},
        sender_id=current_user.id,
        channel_type=channel_type,
        status=MessageStatus.pending,
        sender_name=sender_name,
        sender_email=sender_email,
    )

    # Update sender's last_seen_at so their own message doesn't count as unread
    stmt = select(UcConversationParticipant).where(
        UcConversationParticipant.user_id == current_user.id,
        UcConversationParticipant.conversation_id == conversation_id,
    )
    result = await db.exec(stmt)
    participant = result.first()

    now = datetime.now(UTC)
    if participant:
        participant.last_seen_at = now
        await participant.save(db)
    else:
        participant = UcConversationParticipant(
            user_id=current_user.id,
            conversation_id=conversation_id,
            last_seen_at=now,
        )
        await participant.save(db)

    await dispatcher.dispatch(
        EventType.MESSAGE_CREATED,
        {
            "account_id": conversation.account_id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "event": EventType.MESSAGE_CREATED.value,
        },
    )

    await dispatcher.dispatch(
        EventType.INBOX_UPDATED,
        {
            "account_id": conversation.account_id,
            "inbox_id": inbox_id,
            "event": EventType.INBOX_UPDATED.value,
        },
    )

    logger.info(
        "message_created",
        message_id=message.id,
        conversation_id=conversation.id,
        user_id=current_user.id,
        message_type=body.message_type,
    )

    return MessageRead.model_validate(message)


_TELEGRAM_API_BASE = "https://api.telegram.org"

# Map MIME type prefix to (content_type, telegram_method, telegram_field)
_MIME_TO_TELEGRAM: list[tuple[str, str, str, str]] = [
    ("image/", ContentType.image, "sendPhoto", "photo"),
    ("audio/", ContentType.audio, "sendAudio", "audio"),
    ("video/", ContentType.video, "sendVideo", "video"),
]


def _resolve_telegram_method(
    mime_type: str,
) -> tuple[str, str, str]:
    """Return (content_type, tg_method, tg_field) based on MIME type."""
    for prefix, ct, method, field in _MIME_TO_TELEGRAM:
        if mime_type.startswith(prefix):
            return ct, method, field
    return ContentType.file, "sendDocument", "document"


# sendMediaGroup supports these InputMedia types
_MIME_TO_MEDIA_GROUP_TYPE: list[tuple[str, str]] = [
    ("image/", "photo"),
    ("audio/", "audio"),
    ("video/", "video"),
]


def _resolve_media_group_type(mime_type: str) -> str:
    """Return the InputMedia type string for sendMediaGroup."""
    for prefix, media_type in _MIME_TO_MEDIA_GROUP_TYPE:
        if mime_type.startswith(prefix):
            return media_type
    return "document"


@router.post("/file", response_model=MessageRead, status_code=status.HTTP_201_CREATED)
async def create_file_message(
    conversation_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    file: list[UploadFile] = File(...),
    caption: str = Form(""),
    channel_type: str | None = Form(None),
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Send file(s) to a conversation.

    For email: all files are bundled as attachments in a single email message.
    For Telegram: multiple files are sent as a single grouped message via sendMediaGroup.
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    if account_scope is not None and conversation.account_id not in account_scope:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Access denied")

    inbox = await UcInbox.find(db, conversation.inbox_id)
    if not inbox:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Inbox not found")

    channel_type = _resolve_channel_type(inbox, channel_type)
    if channel_type == ChannelType.email:
        return await _create_email_file_message(
            conversation, inbox, current_user, file, caption, db, dispatcher
        )
    if channel_type == ChannelType.telegram:
        if len(file) == 1:
            return await _create_telegram_file_message(
                conversation, inbox, current_user, file[0], caption, db, dispatcher
            )
        return await _create_telegram_media_group_message(
            conversation, inbox, current_user, file, caption, db, dispatcher
        )

    raise HTTPException(
        status.HTTP_400_BAD_REQUEST,
        "File upload is not supported for this channel type",
    )


async def _update_sender_last_seen(
    db: AsyncSession, user_id: int, conversation_id: int
):
    """Update or create the sender's last_seen_at timestamp."""
    stmt = select(UcConversationParticipant).where(
        UcConversationParticipant.user_id == user_id,
        UcConversationParticipant.conversation_id == conversation_id,
    )
    result = await db.exec(stmt)
    participant = result.first()
    now = datetime.now(UTC)
    if participant:
        participant.last_seen_at = now
        await participant.save(db)
    else:
        participant = UcConversationParticipant(
            user_id=user_id,
            conversation_id=conversation_id,
            last_seen_at=now,
        )
        await participant.save(db)


async def _dispatch_file_message_events(dispatcher, conversation, message):
    """Dispatch MESSAGE_CREATED and INBOX_UPDATED events."""
    await dispatcher.dispatch(
        EventType.MESSAGE_CREATED,
        {
            "account_id": conversation.account_id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "event": EventType.MESSAGE_CREATED.value,
        },
    )
    await dispatcher.dispatch(
        EventType.INBOX_UPDATED,
        {
            "account_id": conversation.account_id,
            "inbox_id": conversation.inbox_id,
            "event": EventType.INBOX_UPDATED.value,
        },
    )


async def _create_email_file_message(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    files: list[UploadFile],
    caption: str,
    db: AsyncSession,
    dispatcher,
) -> MessageRead:
    """Send one or more files as email attachments in a single email."""
    import base64

    from src.unifiedchat.services.email.agentmail_client import send_email

    contact = await UcContact.find(db, conversation.contact_id)
    if not contact or not contact.email:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Cannot resolve email address for this conversation",
        )

    mailbox_id = inbox.agentmail_mailbox_id
    if not mailbox_id:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Email inbox is not configured",
        )

    # Read all files and build attachment payloads
    file_infos = []
    attachment_payload = []
    for f in files:
        file_bytes = await f.read()
        mime_type = f.content_type or "application/octet-stream"
        file_name = f.filename or "attachment"
        file_infos.append(
            {"file_name": file_name, "mime_type": mime_type, "size": len(file_bytes)}
        )
        attachment_payload.append(
            {
                "content": base64.b64encode(file_bytes).decode(),
                "filename": file_name,
                "content_type": mime_type,
            }
        )

    # Determine content_type for the message record from the first file
    first_mime = file_infos[0]["mime_type"]
    if first_mime.startswith("image/"):
        content_type = ContentType.image
    elif first_mime.startswith("audio/"):
        content_type = ContentType.audio
    elif first_mime.startswith("video/"):
        content_type = ContentType.video
    else:
        content_type = ContentType.file
    # Mixed file types → generic file
    if len(files) > 1:
        content_type = ContentType.file

    # Build the email — use caption as subject if provided, otherwise
    # fall back to the last conversation subject or the first filename.
    conv_attrs = conversation.additional_attributes or {}
    subject = caption or conv_attrs.get("last_subject") or file_infos[0]["file_name"]

    # Preserve reply threading
    last_msg_attrs = conv_attrs.get("last_message_attributes") or {}
    in_reply_to = last_msg_attrs.get("message_id_header") or last_msg_attrs.get(
        "in_reply_to"
    )

    try:
        result, sent_attachments = await send_email(
            mailbox_id=mailbox_id,
            to=contact.email,
            subject=subject,
            body_html=caption or "",
            attachments=attachment_payload,
            in_reply_to=in_reply_to,
        )
        source_id = getattr(result, "message_id", None) or getattr(result, "id", None)
        msg_status = MessageStatus.sent
    except Exception:
        logger.exception(
            "email_file_send_failed",
            conversation_id=conversation.id,
            to=contact.email,
        )
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "Failed to send email with attachment",
        ) from None

    # Use AgentMail-assigned attachment metadata (includes attachment_id)
    # so the proxy download endpoint can resolve them. Fall back to local
    # metadata if the fetch didn't return attachments.
    if sent_attachments:
        attachments_meta = sent_attachments
    else:
        attachments_meta = [
            {
                "filename": info["file_name"],
                "content_type": info["mime_type"],
                "size": info["size"],
            }
            for info in file_infos
        ]

    first_file = file_infos[0]
    content_attributes: dict = {
        "file_name": first_file["file_name"],
        "mime_type": first_file["mime_type"],
        "file_size": first_file["size"],
        "subject": subject,
        "body_html": caption or "",
        "attachments": attachments_meta,
        "agentmail_inbox_id": mailbox_id,
        "agentmail_message_id": str(source_id) if source_id else "",
    }

    builder = MessageBuilder(
        db=db,
        account_id=conversation.account_id,
        conversation_id=conversation.id,
        inbox_id=conversation.inbox_id,
    )
    file_sender_name, file_sender_email = _resolve_sender_info(current_user)
    file_names = ", ".join(info["file_name"] for info in file_infos)
    message = await builder.create(
        content=caption or file_names,
        content_type=content_type,
        message_type=MessageType.outgoing,
        sender_id=current_user.id,
        source_id=str(source_id) if source_id else None,
        channel_type=ChannelType.email,
        content_attributes=content_attributes,
        status=msg_status,
        sender_name=file_sender_name,
        sender_email=file_sender_email,
    )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_file_message_events(dispatcher, conversation, message)

    logger.info(
        "email_file_message_created",
        message_id=message.id,
        conversation_id=conversation.id,
        file_count=len(files),
    )

    return MessageRead.model_validate(message)


async def _create_telegram_file_message(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    file: UploadFile,
    caption: str,
    db: AsyncSession,
    dispatcher,
) -> MessageRead:
    """Send a file to Telegram via the Bot API."""
    from src.unifiedchat.config import settings

    if not inbox.telegram_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Conversation inbox is not a Telegram inbox",
        )

    bot_token = settings.telegram_bot_token
    if not bot_token:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Telegram bot not configured"
        )

    # Resolve the target chat_id
    contact = await UcContact.find(db, conversation.contact_id)
    attrs = conversation.additional_attributes or {}
    telegram_chat_id = attrs.get("telegram_chat_id") or (
        contact.telegram_id if contact else None
    )
    if not telegram_chat_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Cannot resolve Telegram chat ID for this conversation",
        )

    # Read file contents and determine Telegram method
    file_bytes = await file.read()
    mime_type = file.content_type or "application/octet-stream"
    file_name = file.filename or "file"
    content_type, tg_method, tg_field = _resolve_telegram_method(mime_type)

    # Send directly to Telegram Bot API
    send_url = f"{_TELEGRAM_API_BASE}/bot{bot_token}/{tg_method}"
    form_data = {"chat_id": telegram_chat_id}
    if caption:
        form_data["caption"] = caption

    files_payload = {tg_field: (file_name, file_bytes, mime_type)}

    async with httpx.AsyncClient(timeout=60.0) as http:
        response = await http.post(send_url, data=form_data, files=files_payload)

    if response.status_code != 200 or not response.json().get("ok"):
        logger.warning(
            "telegram_file_send_failed",
            chat_id=telegram_chat_id,
            method=tg_method,
            status_code=response.status_code,
            response_body=response.text[:300],
        )
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            f"Telegram API error: {response.text[:200]}",
        )

    tg_result = response.json()["result"]
    source_id = str(tg_result["message_id"])

    # Extract Telegram file metadata from the response
    content_attributes: dict = {
        "file_name": file_name,
        "mime_type": mime_type,
        "file_size": len(file_bytes),
    }
    # Telegram returns file info under the media-type key
    tg_file_info = (
        tg_result.get("photo", [{}])[-1]
        if content_type == ContentType.image
        else tg_result.get("document")
        or tg_result.get("audio")
        or tg_result.get("video")
    )
    if tg_file_info:
        content_attributes["telegram_file_id"] = tg_file_info.get("file_id")
        content_attributes["telegram_file_unique_id"] = tg_file_info.get(
            "file_unique_id"
        )
        if content_type == ContentType.image:
            content_attributes["image_width"] = tg_file_info.get("width")
            content_attributes["image_height"] = tg_file_info.get("height")

    # Create the message record
    builder = MessageBuilder(
        db=db,
        account_id=conversation.account_id,
        conversation_id=conversation.id,
        inbox_id=conversation.inbox_id,
    )
    tg_sender_name, tg_sender_email = _resolve_sender_info(current_user)
    message = await builder.create(
        content=caption or file_name,
        content_type=content_type,
        message_type=MessageType.outgoing,
        sender_id=current_user.id,
        source_id=source_id,
        channel_type=ChannelType.telegram,
        content_attributes=content_attributes,
        status=MessageStatus.sent,
        sender_name=tg_sender_name,
        sender_email=tg_sender_email,
    )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_file_message_events(dispatcher, conversation, message)

    logger.info(
        "telegram_file_message_created",
        message_id=message.id,
        conversation_id=conversation.id,
        tg_method=tg_method,
        source_id=source_id,
    )

    return MessageRead.model_validate(message)


async def _create_telegram_media_group_message(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    files: list[UploadFile],
    caption: str,
    db: AsyncSession,
    dispatcher,
) -> MessageRead:
    """Send multiple files to Telegram as a single grouped message via sendMediaGroup."""
    import json

    from src.unifiedchat.config import settings

    if not inbox.telegram_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Conversation inbox is not a Telegram inbox",
        )

    bot_token = settings.telegram_bot_token
    if not bot_token:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Telegram bot not configured"
        )

    contact = await UcContact.find(db, conversation.contact_id)
    attrs = conversation.additional_attributes or {}
    telegram_chat_id = attrs.get("telegram_chat_id") or (
        contact.telegram_id if contact else None
    )
    if not telegram_chat_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Cannot resolve Telegram chat ID for this conversation",
        )

    # Read all files and collect their metadata first
    raw_files: list[tuple[str, bytes, str]] = []  # (file_name, file_bytes, mime_type)
    for idx, f in enumerate(files):
        file_bytes = await f.read()
        mime_type = f.content_type or "application/octet-stream"
        file_name = f.filename or f"file_{idx}"
        raw_files.append((file_name, file_bytes, mime_type))

    # Determine per-file media types and check compatibility.
    # Telegram sendMediaGroup rules:
    #   - photo + video can be mixed
    #   - document only with document
    #   - audio only with audio
    # If the types aren't compatible, fall back to all "document".
    per_file_types = [_resolve_media_group_type(mime) for _, _, mime in raw_files]
    type_set = set(per_file_types)
    compatible = (
        type_set <= {"photo", "video"}
        or type_set == {"document"}
        or type_set == {"audio"}
    )
    if not compatible:
        per_file_types = ["document"] * len(raw_files)

    # Build the media group payload
    media_items = []
    multipart_files = {}
    file_infos = []

    for idx, (file_name, file_bytes, mime_type) in enumerate(raw_files):
        attach_key = f"file_{idx}"
        media_item: dict[str, str] = {
            "type": per_file_types[idx],
            "media": f"attach://{attach_key}",
        }
        # Only the first item carries the caption
        if idx == 0 and caption:
            media_item["caption"] = caption

        media_items.append(media_item)
        multipart_files[attach_key] = (file_name, file_bytes, mime_type)
        file_infos.append(
            {"file_name": file_name, "mime_type": mime_type, "size": len(file_bytes)}
        )

    send_url = f"{_TELEGRAM_API_BASE}/bot{bot_token}/sendMediaGroup"
    form_data = {
        "chat_id": telegram_chat_id,
        "media": json.dumps(media_items),
    }

    async with httpx.AsyncClient(timeout=60.0) as http:
        response = await http.post(send_url, data=form_data, files=multipart_files)

    if response.status_code != 200 or not response.json().get("ok"):
        logger.warning(
            "telegram_media_group_send_failed",
            chat_id=telegram_chat_id,
            status_code=response.status_code,
            response_body=response.text[:300],
        )
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            f"Telegram API error: {response.text[:200]}",
        )

    tg_results = response.json()["result"]
    # Use the first message's ID as the source_id for the stored record
    source_id = str(tg_results[0]["message_id"])

    # Collect Telegram file metadata from each result message
    attachments_meta = []
    for idx, tg_msg in enumerate(tg_results):
        info = file_infos[idx] if idx < len(file_infos) else {}
        meta: dict[str, Any] = {
            "file_name": info.get("file_name", f"file_{idx}"),
            "mime_type": info.get("mime_type", "application/octet-stream"),
            "file_size": info.get("size", 0),
            "telegram_message_id": tg_msg.get("message_id"),
        }
        # Extract telegram file_id from the response
        tg_file_info = (
            tg_msg.get("photo", [{}])[-1]
            if tg_msg.get("photo")
            else tg_msg.get("document")
            or tg_msg.get("audio")
            or tg_msg.get("video")
        )
        if tg_file_info:
            meta["telegram_file_id"] = tg_file_info.get("file_id")
            meta["telegram_file_unique_id"] = tg_file_info.get("file_unique_id")
        attachments_meta.append(meta)

    file_names = ", ".join(info["file_name"] for info in file_infos)
    content_attributes: dict = {
        "file_name": file_infos[0]["file_name"],
        "mime_type": file_infos[0]["mime_type"],
        "file_size": file_infos[0]["size"],
        "attachments": attachments_meta,
    }

    # Derive content_type from the resolved media group type
    _media_type_to_content_type = {
        "photo": ContentType.image,
        "video": ContentType.video,
        "audio": ContentType.audio,
        "document": ContentType.file,
    }
    resolved_content_type = _media_type_to_content_type.get(
        per_file_types[0], ContentType.file
    )

    builder = MessageBuilder(
        db=db,
        account_id=conversation.account_id,
        conversation_id=conversation.id,
        inbox_id=conversation.inbox_id,
    )
    tg_sender_name, tg_sender_email = _resolve_sender_info(current_user)
    message = await builder.create(
        content=caption or file_names,
        content_type=resolved_content_type,
        message_type=MessageType.outgoing,
        sender_id=current_user.id,
        source_id=source_id,
        channel_type=ChannelType.telegram,
        content_attributes=content_attributes,
        status=MessageStatus.sent,
        sender_name=tg_sender_name,
        sender_email=tg_sender_email,
    )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_file_message_events(dispatcher, conversation, message)

    logger.info(
        "telegram_media_group_message_created",
        message_id=message.id,
        conversation_id=conversation.id,
        file_count=len(files),
        source_id=source_id,
    )

    return MessageRead.model_validate(message)
