"""Process inbound SMS/MMS pushed by a RingCentral webhook subscription.

The RC ``message-store/instant`` event payload looks like::

    {
      "uuid": "...",
      "event": "/restapi/v1.0/account/~/extension/~/message-store/instant?type=SMS",
      "body": {
        "id": 12345,
        "type": "SMS",
        "direction": "Inbound",
        "from": {"phoneNumber": "+1..."},
        "to": [{"phoneNumber": "+1..."}],
        "subject": "Hello",
        "attachments": [{"id": ..., "type": "Text", "contentType": "text/plain"}]
      }
    }

For MMS the attachments include ``Image`` / ``AudioRecording`` types with
``contentType`` and a ``uri`` we can fetch via the RC API.
"""

from __future__ import annotations

from typing import Any

import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_channel_phone import ChannelPhone
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import ChannelType, ContentType, UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
    mark_contact_inbox_used,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.inbox_resolver import resolve_record_inbox
from src.services.unifiedchat_service.ingest_completion import (
    IngestFacts,
    dispatch_inbound_events,
    find_ingested_message,
    finish_ingest,
    owes_steps,
    pending_attributes,
)
from src.services.unifiedchat_service.ingest_locks import (
    channel_lock_key,
    message_lock_key,
    uc_advisory_xact_lock,
)
from src.services.unifiedchat_service.usage_tracking import track_sms_incoming

logger = structlog.get_logger(__name__)


def _format_e164(phone: str | None) -> str | None:
    if not phone:
        return None
    return BaseSmsService.format_phone_number(phone)


class RingCentralSmsIncomingService:
    """Process an inbound SMS/MMS from a RingCentral webhook."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        dispatcher: UcEventDispatcher,
    ):
        self.db = db
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(self, payload: dict[str, Any]) -> None:
        body = payload.get("body") or payload
        if not isinstance(body, dict):
            logger.warning("rc_sms_incoming_invalid_payload")
            return

        direction = (body.get("direction") or "").lower()
        if direction and direction != "inbound":
            # Outbound echo of our own send — already persisted at send time.
            return

        from_field = body.get("from") or {}
        from_phone = _format_e164(from_field.get("phoneNumber"))
        if not from_phone:
            logger.warning("rc_sms_incoming_missing_from", body_keys=list(body))
            return

        message_id = str(body.get("id") or "")

        content, content_type, content_attributes = self._extract_content(body)
        # Nothing to show: stored, it would be an empty bubble in the thread.
        if not content and not content_attributes.get("attachments"):
            logger.debug("rc_sms_incoming_ignored_empty", message_id=message_id)
            return

        contact, contact_inbox = await self._set_contact(from_phone, None)
        contact_inbox_id = contact_inbox.id

        record_inbox = await resolve_record_inbox(self.db, self.inbox, contact, "phone")

        if message_id:
            existing = await find_ingested_message(
                self.db, inbox_id=record_inbox.id, source_id=message_id
            )
            if existing is not None:
                await self._redelivered(existing, contact, record_inbox, from_phone)
                return

        builder = ConversationBuilder(
            db=self.db,
            inbox_id=record_inbox.id,
            contact_id=contact.id,
            carrier_id=record_inbox.carrier_id,
            lock_to_single=record_inbox.lock_to_single_conversation,
        )
        conversation, created = await builder.find_or_create()

        # A lock-to-single inbox finds its one conversation whatever its
        # status. One the operator archived is reopened by the reply rather
        # than the reply being dropped.
        facts = IngestFacts(
            conversation_created=created,
            reopened_from=(
                ConversationStatus.archived
                if not created and conversation.status == ConversationStatus.archived
                else None
            ),
        )

        # Copy RingCentral-hosted MMS media to S3 so it renders in the inbox
        # (RC attachment URIs need a bearer token). ``self.inbox`` owns the
        # carrier's RC credentials.
        raw_media = content_attributes.get("attachments")
        if raw_media:
            from src.services.unifiedchat_service.providers import (
                get_ringcentral_service_for_inbox,
            )
            from src.services.unifiedchat_service.ringcentral_sms.media import (
                persist_inbound_rc_mms_media,
            )

            stored = await persist_inbound_rc_mms_media(
                service=get_ringcentral_service_for_inbox(self.inbox),
                carrier_id=record_inbox.carrier_id,
                inbox_id=record_inbox.id,
                media=raw_media,
            )
            if stored:
                content_attributes["attachments"] = stored
            else:
                # Nothing persisted — drop unusable raw RC URIs so the UI shows
                # the text (if any) instead of a broken media card.
                content_attributes.pop("attachments", None)

        # After the media upload: its lock lasts until the next commit.
        await self._ensure_channel_phone(from_phone)

        if message_id:
            await uc_advisory_xact_lock(
                self.db, message_lock_key(record_inbox.id, message_id)
            )
            existing = await find_ingested_message(
                self.db, inbox_id=record_inbox.id, source_id=message_id
            )
            if existing is not None:
                await self._redelivered(existing, contact, record_inbox, from_phone)
                return

        msg_builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=record_inbox.id,
            carrier_id=record_inbox.carrier_id,
        )
        message = await msg_builder.create(
            content=content,
            content_type=content_type,
            source_id=message_id or None,
            contact_id=contact.id,
            channel_type=ChannelType.sms,
            content_attributes={
                **content_attributes,
                **pending_attributes(
                    facts,
                    resume={
                        "kind": "rc_sms",
                        "transport_inbox_id": self.inbox.id,
                        "from_phone": from_phone,
                    },
                ),
            },
            sender_name=contact.name,
        )
        stored_id = message.id
        try:
            await mark_contact_inbox_used(self.db, contact_inbox_id)
            await self._finish(message, conversation, contact, record_inbox, from_phone)
        except Exception:
            # This runs inside RingCentral's webhook, and RingCentral does not
            # deliver the message again: what is still owed is queued now
            # rather than waiting for the sweep to find it.
            await self.db.rollback()
            logger.exception("rc_sms_incoming_finish_queued", message_id=stored_id)
            _queue_resume(stored_id)

    async def _redelivered(
        self, message: UcMessage, contact, record_inbox: UcInbox, from_phone: str
    ) -> None:
        """Handle a message this inbox already stored: finish it, or skip it."""
        if not owes_steps(message):
            logger.info(
                "rc_sms_incoming_duplicate_skipped",
                inbox_id=record_inbox.id,
                message_id=message.id,
            )
            return
        conversation = await UcConversation.find(self.db, message.conversation_id)
        if conversation is None:
            return
        logger.info(
            "rc_sms_incoming_resumed", inbox_id=record_inbox.id, message_id=message.id
        )
        await self._finish(message, conversation, contact, record_inbox, from_phone)

    async def _finish(
        self,
        message: UcMessage,
        conversation: UcConversation,
        contact,
        record_inbox: UcInbox,
        from_phone: str,
    ) -> None:
        message_id = message.id

        async def record_usage() -> None:
            await track_sms_incoming(
                self.db,
                carrier_id=record_inbox.carrier_id,
                transport_inbox=self.inbox,
                inbox_id=record_inbox.id,
                message_id=message_id,
            )

        async def dispatch_events(facts: IngestFacts) -> None:
            await self._dispatch_events(
                conversation=conversation,
                record_inbox=record_inbox,
                message=message,
                contact=contact,
                from_phone=from_phone,
                facts=facts,
            )

        await finish_ingest(
            self.db,
            message_id,
            record_usage=record_usage,
            dispatch_events=dispatch_events,
        )

    async def _set_contact(self, phone_number: str, name: str | None):
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=phone_number,
            carrier_id=self.inbox.carrier_id,
        )
        return await builder.find_or_create(
            name=name,
            phone_number=phone_number,
        )

    async def _ensure_channel_phone(self, phone_number: str) -> None:
        # First messages from one sender arrive together; one record each.
        await uc_advisory_xact_lock(
            self.db, channel_lock_key("phone", self.inbox.id, phone_number)
        )
        result = await self.db.exec(
            select(ChannelPhone).where(
                ChannelPhone.inbox_id == self.inbox.id,
                ChannelPhone.phone_number == phone_number,
            )
        )
        if result.first():
            return
        channel = ChannelPhone(phone_number=phone_number, inbox_id=self.inbox.id)
        await channel.save(self.db)

    def _extract_content(
        self, body: dict[str, Any]
    ) -> tuple[str | None, str, dict[str, Any]]:
        text = body.get("subject") or body.get("text") or body.get("body") or None
        attachments_raw = body.get("attachments") or []

        media: list[dict[str, Any]] = []
        for att in attachments_raw:
            if not isinstance(att, dict):
                continue
            att_type = (att.get("type") or "").lower()
            if att_type == "text":
                # Text attachments duplicate the body; keep the body field instead.
                continue
            url = att.get("uri") or att.get("contentUri")
            mime = att.get("contentType") or ""
            if not url:
                continue
            media.append({"url": url, "mime_type": mime})

        if not media:
            return text, ContentType.text, {}

        first_mime = media[0]["mime_type"]
        if first_mime.startswith("image/"):
            content_type = ContentType.image
        elif first_mime.startswith("audio/"):
            content_type = ContentType.audio
        elif first_mime.startswith("video/"):
            content_type = ContentType.video
        else:
            content_type = ContentType.file

        return (
            text,
            content_type,
            {"attachments": media, "num_media": len(media)},
        )

    async def _dispatch_events(
        self,
        *,
        conversation,
        record_inbox: UcInbox,
        message,
        contact,
        from_phone: str,
        facts: IngestFacts,
    ) -> None:
        attrs = message.content_attributes or {}
        preview_source = message.content or (
            "[Media]" if attrs.get("attachments") else ""
        )
        content_preview = (
            preview_source[:140] + "…" if len(preview_source) > 140 else preview_source
        ) or None
        carrier_name: str | None = None
        if conversation.carrier_id is not None:
            carrier_obj = await Carrier.find(self.db, conversation.carrier_id)
            carrier_name = carrier_obj.name if carrier_obj else None

        event_payload = {
            "carrier_id": conversation.carrier_id,
            "carrier_name": carrier_name,
            "inbox_id": record_inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "message_type": "incoming",
            "channel_type": ChannelType.sms,
            "contact_id": contact.id,
            "contact_name": contact.name,
            "contact_identifier": from_phone,
            "content_preview": content_preview,
        }
        await dispatch_inbound_events(
            self.dispatcher,
            event_payload,
            facts,
            conversation_status=conversation.status,
        )


def _queue_resume(message_id: int) -> None:
    from src.workers.celery_app import app as celery_app

    try:
        celery_app.send_task(
            "src.workers.tasks.uc_ingest_recovery.resume_ingest", args=[message_id]
        )
    except Exception:
        # The broker is down too; the sweep still finds the message.
        logger.exception("rc_sms_incoming_resume_not_queued", message_id=message_id)
