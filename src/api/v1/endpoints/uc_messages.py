from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
import structlog
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_conversation_participant import UcConversationParticipant
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import (
    ChannelType,
    MessageType,
    UcMessage,
)
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import (
    CurrentUser,
    UcCarrierScope,
    assert_in_uc_scope,
    get_uc_db,
    get_uc_dispatcher,
)
from src.events.types import UcEventType
from src.schemas.uc_message import (
    _SIGNATURE_FIELD_MAX_LEN,
    MessageCreate,
    MessageRead,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.channel_permissions import (
    allowed_channel_types,
    assert_can_send_on_conversation,
    conversation_channels,
    conversation_visible_to,
    is_unrestricted,
)
from src.services.unifiedchat_service.email.send import SendEmailService
from src.services.unifiedchat_service.inbox_channels import (
    PHONE_PROVIDER_RINGCENTRAL,
    get_phone_provider,
)
from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox
from src.services.unifiedchat_service.plain_text import (
    PLAIN_TEXT_CHANNELS,
    to_plain_text,
)
from src.services.unifiedchat_service.ringcentral_sms.send import (
    RingCentralSendSmsService,
)
from src.services.unifiedchat_service.sender_signature import (
    build_email_signature_html,
    build_signed_content,
)
from src.services.unifiedchat_service.sms.send import SendSmsService
from src.services.unifiedchat_service.telegram.send import SendTelegramService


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

MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB
MAX_FILES = 10

#: The status of a private note. It went to no provider, so none of the
#: delivery statuses describe it, and no delivery report will ever change it.
PRIVATE_NOTE_STATUS = "note"


def _resolve_sender_info(user: Any) -> tuple[str | None, str | None]:
    """Return (sender_name, sender_email) from the authenticated user."""
    parts = [getattr(user, "first_name", None), getattr(user, "last_name", None)]
    name = " ".join(p for p in parts if p) or None
    email = getattr(user, "email", None)
    return name, email


def _refuse_another_sender(body: MessageCreate, user: Any) -> None:
    """400 when the body names a sender other than the signed-in user.

    The message is filed as the caller's whatever the body says, so a
    different name or address would make the record — and the signature the
    recipient reads — claim someone else sent it. Refused rather than
    ignored: the agent can call this route, and a value quietly replaced
    reads to it as one that was used.
    """
    name, email = _resolve_sender_info(user)
    if (
        body.sender_name is not None
        and body.sender_name != ((name or "").strip()[:_SIGNATURE_FIELD_MAX_LEN])
    ):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "sender_name must be your own name; omit it to use it",
        )
    if body.sender_email is not None and (
        body.sender_email.strip().lower() != (email or "").strip().lower()
    ):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "sender_email must be your own email; omit it to use it",
        )


@router.get(
    "/",
    response_model=list[MessageRead],
    operation_id="get_messages",
    openapi_extra=agent_brief(
        "Returns one conversation's messages (text, channel, direction, sender), newest first, paged. Find the conversation with list_chats. Read-only.",
        params={
            "conversation_id": "Id of the conversation; find it with list_chats.",
            "limit": "Page size, 1-200 (default 50).",
            "offset": "Number of messages to skip, for paging (default 0).",
        },
    ),
    tags=["agent:inbox"],
)
async def list_messages(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List messages for a conversation, newest first (paginated)."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)

    # Per-role channel access: a restricted role only sees messages on the
    # channels it may view (activity / NULL-channel entries always show).
    # Owner/admin and platform-conversation callers are unrestricted.
    stmt = select(UcMessage).where(UcMessage.conversation_id == conversation_id)
    # A conversation the list hides from the caller reads as missing here too.
    if not await conversation_visible_to(db, current_user, conversation):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    allowed = await conversation_channels(db, current_user, conversation)
    if not is_unrestricted(allowed):
        types = allowed_channel_types(allowed)
        stmt = stmt.where(
            sa.or_(
                UcMessage.channel_type.is_(None),
                UcMessage.channel_type.in_(types),
            )
        )

    result = await db.exec(
        stmt.order_by(UcMessage.created_at.desc(), UcMessage.id.desc())
        .limit(limit)
        .offset(offset)
    )
    page_msgs = result.all()

    messages = [MessageRead.model_validate(msg) for msg in page_msgs]
    logger.info(
        "messages_listed",
        conversation_id=conversation_id,
        count=len(messages),
        limit=limit,
        offset=offset,
    )
    return messages


@router.post(
    "/",
    response_model=MessageRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="send_message",
    openapi_extra=agent_action(
        "send_external_message",
        brief="SENDS a message to the contact on the thread's channel (SMS costs money, email, Telegram). Cannot be unsent; confirm the text. private=true: team note only.",
        params={
            "conversation_id": "Id of the conversation; find it with list_chats.",
            "content": "The message text sent to the contact. For email this is the plain-text body.",
            "channel_type": "Channel to send on: sms, email or telegram. Omit to use the inbox's own channel.",
            "subject": "Email subject line; ignored for SMS and Telegram.",
            "content_attributes": "Optional extras: reply_to_message (object, Telegram reply), in_reply_to (string, email threading), subject (string) or body_html (string, rich email body). No other keys.",
            "content_type": "Must be 'text' (the default); files are not sent here.",
            "message_type": "Must be 'outgoing' (the default).",
            "private": "true stores the text as a note for the team on this conversation and sends nothing to the contact. Leave false to send.",
            "include_sender_name": "true appends your name (and sender_role) as a signature to what the contact receives; the stored text stays unsigned.",
            "sender_name": "Leave it out: the signature and the record use the signed-in user's name, and any other name is refused.",
            "sender_email": "Leave it out: the message records the signed-in user's email, and any other address is refused.",
            "sender_role": "Role or title printed under the name when include_sender_name is true, e.g. 'Safety Manager'.",
        },
    ),
    tags=["agent:inbox"],
)
async def create_message(
    conversation_id: int,
    body: MessageCreate,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Create a new outgoing message in a conversation.

    The message is sent synchronously through the channel-specific service.
    A ``private`` message is a note for the team instead: it is stored in the
    conversation and sent to no one.
    """
    _refuse_another_sender(body, current_user)
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)

    inbox = await UcInbox.find(db, conversation.inbox_id)
    if not inbox:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Inbox not found")

    channel_type = _resolve_channel_type(inbox, body.channel_type)
    await assert_can_send_on_conversation(db, current_user, conversation, channel_type)

    # The composer posts its editor markup on every channel. Email carries it
    # as the message body; SMS and Telegram are plain text, so the markup is
    # flattened here, ahead of the signature, the send and the stored message.
    if channel_type in PLAIN_TEXT_CHANNELS:
        body = body.model_copy(update={"content": to_plain_text(body.content)})

    if body.private:
        return await _create_private_note(
            conversation, inbox, current_user, body, channel_type, db, dispatcher
        )

    # When "include me" is on, build the name signature that goes out to the
    # external channel. The plain ``body.content`` is still what gets persisted,
    # so the platform only shows the message body.
    #
    # telegram/sms transmit plain text, so we sign the whole body here. Email's
    # outbound body is rich HTML resolved inside the send service (the endpoint
    # only sees ``body.content``), so we hand the service an HTML signature it
    # appends to the real body — otherwise rich HTML would be clobbered by the
    # plain-text content. See ``_create_email_message``.
    transport_content: str | None = None
    email_signature_html: str | None = None
    if body.include_sender_name:
        fallback_name, _ = _resolve_sender_info(current_user)
        sender_name = body.sender_name or fallback_name
        if channel_type == ChannelType.email:
            email_signature_html = build_email_signature_html(
                sender_name, body.sender_role
            )
        else:
            transport_content = build_signed_content(
                body.content or "",
                channel_type,
                sender_name,
                body.sender_role,
            )

    if channel_type == ChannelType.telegram:
        return await _create_telegram_message(
            conversation, inbox, current_user, body, db, dispatcher, transport_content
        )
    if channel_type == ChannelType.email:
        return await _create_email_message(
            conversation,
            inbox,
            current_user,
            body,
            db,
            dispatcher,
            email_signature_html,
        )
    if channel_type == ChannelType.sms:
        return await _create_sms_message(
            conversation, inbox, current_user, body, db, dispatcher, transport_content
        )

    raise HTTPException(
        status.HTTP_400_BAD_REQUEST,
        "Message sending is not supported for this channel type",
    )


async def _create_private_note(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    body: MessageCreate,
    channel_type: str | None,
    db: AsyncSession,
    dispatcher,
) -> MessageRead:
    """Store ``body`` as a note for the team; nothing is sent to the contact.

    Recorded under the thread's channel so it is visible to whoever may read
    that channel's messages, and named for the user who wrote it. It does not
    move the conversation's status: the contact is still waiting for a reply.
    """
    sender_name, sender_email = _resolve_sender_info(current_user)
    message = await MessageBuilder(
        db=db,
        carrier_id=conversation.carrier_id,
        conversation_id=conversation.id,
        inbox_id=inbox.id,
    ).create(
        content=body.content or "",
        message_type=MessageType.outgoing,
        sender_id=current_user.id,
        content_attributes=body.content_attributes or {},
        status=PRIVATE_NOTE_STATUS,
        private=True,
        channel_type=channel_type,
        sender_name=sender_name,
        sender_email=sender_email,
        update_conversation_status=False,
    )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_message_events(dispatcher, conversation, message)

    return MessageRead.model_validate(message)


async def _create_telegram_message(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    body: MessageCreate,
    db: AsyncSession,
    dispatcher,
    transport_content: str | None = None,
) -> MessageRead:
    """Send a text message to a Telegram conversation via SendTelegramService."""
    service = SendTelegramService(db=db, inbox=inbox, conversation=conversation)
    fallback_name, fallback_email = _resolve_sender_info(current_user)

    message = await service.send_text(
        content=body.content or "",
        sender_id=current_user.id,
        content_attributes=body.content_attributes or {},
        private=body.private,
        sender_name=body.sender_name or fallback_name,
        sender_email=body.sender_email or fallback_email,
        transport_content=transport_content,
    )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_message_events(dispatcher, conversation, message)

    return MessageRead.model_validate(message)


async def _create_sms_message(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    body: MessageCreate,
    db: AsyncSession,
    dispatcher,
    transport_content: str | None = None,
) -> MessageRead:
    """Send an SMS via the inbox's configured provider (Twilio or RingCentral)."""
    transport_inbox = await resolve_transport_inbox(db, inbox, "phone")
    fallback_name, fallback_email = _resolve_sender_info(current_user)

    if get_phone_provider(transport_inbox) == PHONE_PROVIDER_RINGCENTRAL:
        rc_service = RingCentralSendSmsService(
            db=db,
            inbox=inbox,
            conversation=conversation,
            transport_inbox=transport_inbox,
        )
        message = await rc_service.send_text(
            content=body.content or "",
            sender_id=current_user.id,
            content_attributes=body.content_attributes or {},
            private=body.private,
            sender_name=body.sender_name or fallback_name,
            sender_email=body.sender_email or fallback_email,
            transport_content=transport_content,
        )
    else:
        service = SendSmsService(
            db=db,
            inbox=inbox,
            conversation=conversation,
            transport_inbox=transport_inbox,
        )
        message = await service.send_text(
            content=body.content or "",
            sender_id=current_user.id,
            content_attributes=body.content_attributes or {},
            private=body.private,
            sender_name=body.sender_name or fallback_name,
            sender_email=body.sender_email or fallback_email,
            transport_content=transport_content,
        )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_message_events(dispatcher, conversation, message)

    return MessageRead.model_validate(message)


async def _create_email_message(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    body: MessageCreate,
    db: AsyncSession,
    dispatcher,
    signature_html: str | None = None,
) -> MessageRead:
    """Send a text message via AgentMail and persist the outgoing message."""
    transport_inbox = await resolve_transport_inbox(db, inbox, "email")
    service = SendEmailService(
        db=db,
        inbox=inbox,
        conversation=conversation,
        transport_inbox=transport_inbox,
    )
    fallback_name, fallback_email = _resolve_sender_info(current_user)

    # Top-level ``subject`` from the request takes precedence over
    # ``content_attributes.subject`` so the composer's subject input wins
    # over any stale value carried in the attributes blob.
    content_attrs = dict(body.content_attributes or {})
    if body.subject and body.subject.strip():
        content_attrs["subject"] = body.subject.strip()

    message = await service.send_text(
        content=body.content or "",
        sender_id=current_user.id,
        content_type=body.content_type,
        message_type=body.message_type,
        content_attributes=content_attrs,
        private=body.private,
        sender_name=body.sender_name or fallback_name,
        sender_email=body.sender_email or fallback_email,
        signature_html=signature_html,
    )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_message_events(dispatcher, conversation, message)

    return MessageRead.model_validate(message)


@router.post("/file", response_model=MessageRead, status_code=status.HTTP_201_CREATED)
async def create_file_message(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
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
    if len(file) > MAX_FILES:
        raise HTTPException(status_code=413, detail=f"Too many files (max {MAX_FILES})")
    for f in file:
        size = f.size or 0
        if size > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File '{f.filename}' too large (max 25 MB)",
            )

    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)

    inbox = await UcInbox.find(db, conversation.inbox_id)
    if not inbox:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Inbox not found")

    channel_type = _resolve_channel_type(inbox, channel_type)
    await assert_can_send_on_conversation(db, current_user, conversation, channel_type)
    # The caption is composer markup too; see ``create_message``.
    if channel_type in PLAIN_TEXT_CHANNELS:
        caption = to_plain_text(caption)
    if channel_type == ChannelType.email:
        return await _create_email_file_message(
            conversation, inbox, current_user, file, caption, db, dispatcher
        )
    if channel_type == ChannelType.telegram:
        return await _create_telegram_file_message(
            conversation, inbox, current_user, file, caption, db, dispatcher
        )
    if channel_type == ChannelType.sms:
        return await _create_sms_file_message(
            conversation, inbox, current_user, file, caption, db, dispatcher
        )

    raise HTTPException(
        status.HTTP_400_BAD_REQUEST,
        "File upload is not supported for this channel type",
    )


async def _create_telegram_file_message(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    files: list[UploadFile],
    caption: str,
    db: AsyncSession,
    dispatcher,
) -> MessageRead:
    """Send one or more files to a Telegram conversation via SendTelegramService."""
    service = SendTelegramService(db=db, inbox=inbox, conversation=conversation)
    sender_name, sender_email = _resolve_sender_info(current_user)

    if len(files) == 1:
        message = await service.send_file(
            file=files[0],
            caption=caption,
            sender_id=current_user.id,
            sender_name=sender_name,
            sender_email=sender_email,
        )
    else:
        message = await service.send_media_group(
            files=files,
            caption=caption,
            sender_id=current_user.id,
            sender_name=sender_name,
            sender_email=sender_email,
        )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_message_events(dispatcher, conversation, message)

    return MessageRead.model_validate(message)


async def _create_sms_file_message(
    conversation: UcConversation,
    inbox: UcInbox,
    current_user,
    files: list[UploadFile],
    caption: str,
    db: AsyncSession,
    dispatcher,
) -> MessageRead:
    """Send one or more files as an MMS via the inbox's phone provider."""
    transport_inbox = await resolve_transport_inbox(db, inbox, "phone")
    sender_name, sender_email = _resolve_sender_info(current_user)

    if get_phone_provider(transport_inbox) == PHONE_PROVIDER_RINGCENTRAL:
        rc_service = RingCentralSendSmsService(
            db=db,
            inbox=inbox,
            conversation=conversation,
            transport_inbox=transport_inbox,
        )
        message = await rc_service.send_media(
            files=files,
            caption=caption,
            sender_id=current_user.id,
            sender_name=sender_name,
            sender_email=sender_email,
        )
    else:
        service = SendSmsService(
            db=db,
            inbox=inbox,
            conversation=conversation,
            transport_inbox=transport_inbox,
        )
        message = await service.send_media(
            files=files,
            caption=caption,
            sender_id=current_user.id,
            sender_name=sender_name,
            sender_email=sender_email,
        )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_message_events(dispatcher, conversation, message)

    return MessageRead.model_validate(message)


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


async def _dispatch_message_events(dispatcher, conversation, message):
    """Dispatch MESSAGE_CREATED and INBOX_UPDATED events."""
    await dispatcher.dispatch(
        UcEventType.MESSAGE_CREATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": conversation.inbox_id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "channel_type": message.channel_type,
            "event": UcEventType.MESSAGE_CREATED.value,
        },
    )
    await dispatcher.dispatch(
        UcEventType.INBOX_UPDATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": conversation.inbox_id,
            "event": UcEventType.INBOX_UPDATED.value,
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
    transport_inbox = await resolve_transport_inbox(db, inbox, "email")
    service = SendEmailService(
        db=db,
        inbox=inbox,
        conversation=conversation,
        transport_inbox=transport_inbox,
    )
    sender_name, sender_email = _resolve_sender_info(current_user)

    message = await service.send_files(
        files=files,
        caption=caption,
        sender_id=current_user.id,
        sender_name=sender_name,
        sender_email=sender_email,
    )

    await _update_sender_last_seen(db, current_user.id, conversation.id)
    await _dispatch_message_events(dispatcher, conversation, message)

    return MessageRead.model_validate(message)
