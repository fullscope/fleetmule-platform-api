import structlog
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_inbox_sender_rule import SenderRuleAction
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    UcMessage,
)
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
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
    message_lock_key,
    uc_advisory_xact_lock,
)
from src.services.unifiedchat_service.sender_rules import resolve_sender_action
from src.services.unifiedchat_service.usage_tracking import track_email_incoming

logger = structlog.get_logger(__name__)

# Transports that read a carrier's own mailbox and upload each attachment to S3
# at fetch time, because none of them offers a durable remote store the
# attachment proxy could re-fetch from later (unlike AgentMail and Resend).
# Their attachments carry an ``s3_key`` and need no provider reference — and
# must not be given a fabricated AgentMail one, which the fallback below would
# otherwise stamp on.
_S3_BACKED_PROVIDERS = frozenset({"imap", "gmail", "graph"})


class IncomingEmailService:
    """Process an inbound email from an AgentMail or Resend webhook."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        dispatcher: UcEventDispatcher,
    ):
        self.db = db
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(self, payload: dict):
        from_address = payload.get("from_address", "")
        if not from_address:
            logger.warning("email_no_sender")
            return

        message_id = payload.get("message_id", "")
        subject = payload.get("subject", "")
        body_text = payload.get("body_text", "")
        body_html = payload.get("body_html", "")
        in_reply_to = payload.get("in_reply_to")

        # Step 1: identify contact by from_address
        contact, contact_inbox = await self._set_contact(from_address)

        record_inbox = await resolve_record_inbox(self.db, self.inbox, contact)

        if message_id:
            existing = await find_ingested_message(
                self.db, inbox_id=record_inbox.id, source_id=message_id
            )
            if existing is not None:
                await self._redelivered(existing, contact, record_inbox, payload)
                return

        # Step 2: find or create conversation. A sender the carrier has blocked
        # still gets one — nothing vanishes and the record stays auditable —
        # but it is filed in the archive with AI task creation off.
        ignored = await self._is_ignored_sender(
            record_inbox.carrier_id, contact, from_address
        )
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=record_inbox.id,
            contact_id=contact.id,
            carrier_id=record_inbox.carrier_id,
        )
        if ignored:
            conversation, created = await builder.find_or_create(
                status=ConversationStatus.archived, reuse_archived=True
            )
            if conversation.ai_task_creation_enabled:
                conversation.ai_task_creation_enabled = False
                await conversation.save(self.db)
        else:
            conversation, created = await builder.find_or_create()

        # A blocked sender who already has a live thread is not archived under
        # whoever may be working it: the reply lands there like any other, and
        # only the AI stays off.
        filed_away = ignored and conversation.status == ConversationStatus.archived
        facts = IngestFacts(conversation_created=created)

        # Step 3: create message
        content = body_text or body_html or ""
        msg_builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=record_inbox.id,
            carrier_id=record_inbox.carrier_id,
        )
        content_attributes = {}
        if body_html:
            content_attributes["body_html"] = body_html
        if subject:
            content_attributes["subject"] = subject
        if payload.get("cc_addresses"):
            content_attributes["cc"] = payload["cc_addresses"]
        if in_reply_to:
            content_attributes["in_reply_to"] = in_reply_to
        if payload.get("attachments"):
            content_attributes["attachments"] = payload["attachments"]
            # Store provider identifiers so the attachment proxy can fetch the
            # binary from the right provider later.
            provider = payload.get("provider")
            if provider == "resend":
                content_attributes["resend_email_id"] = (
                    payload.get("resend_email_id") or ""
                )
                content_attributes["resend_message_id"] = message_id
            elif provider in _S3_BACKED_PROVIDERS:
                pass
            else:
                content_attributes["agentmail_inbox_id"] = payload.get("inbox_id") or ""
                content_attributes["agentmail_message_id"] = message_id

        if message_id:
            await uc_advisory_xact_lock(
                self.db, message_lock_key(record_inbox.id, message_id)
            )
            existing = await find_ingested_message(
                self.db, inbox_id=record_inbox.id, source_id=message_id
            )
            if existing is not None:
                await self._redelivered(existing, contact, record_inbox, payload)
                return

        message = await msg_builder.create(
            content=content,
            content_type=ContentType.text,
            source_id=message_id,
            contact_id=contact.id,
            content_attributes={**content_attributes, **pending_attributes(facts)},
            channel_type=ChannelType.email,
            update_conversation_status=not filed_away,
        )

        await self._finish(
            message, conversation, contact, record_inbox, payload, ignored=ignored
        )

    async def _redelivered(
        self, message: UcMessage, contact, record_inbox: UcInbox, payload: dict
    ) -> None:
        """Handle a message this inbox already stored: finish it, or skip it.

        Every inbound transport can hand the same message over twice — a
        webhook redelivery, a poll resuming after a mid-batch failure, a sync
        watermark that cannot express a position finer than the message it
        names — and a retry after a failure part-way through lands here too.
        """
        if not owes_steps(message):
            logger.info(
                "email_duplicate_skipped",
                inbox_id=record_inbox.id,
                contact_id=contact.id,
            )
            return
        conversation = await UcConversation.find(self.db, message.conversation_id)
        if conversation is None:
            return
        ignored = await self._is_ignored_sender(
            record_inbox.carrier_id, contact, payload.get("from_address", "")
        )
        logger.info(
            "email_ingest_resumed", inbox_id=record_inbox.id, message_id=message.id
        )
        await self._finish(
            message, conversation, contact, record_inbox, payload, ignored=ignored
        )

    async def _finish(
        self,
        message: UcMessage,
        conversation: UcConversation,
        contact,
        record_inbox: UcInbox,
        payload: dict,
        *,
        ignored: bool,
    ) -> None:
        message_id = message.id
        from_address = payload.get("from_address", "")
        subject = payload.get("subject", "")

        async def record_usage() -> None:
            await track_email_incoming(
                self.db,
                carrier_id=record_inbox.carrier_id,
                inbox_id=record_inbox.id,
                message_id=message_id,
            )

        async def dispatch_events(facts: IngestFacts) -> None:
            filed_away = ignored and conversation.status == ConversationStatus.archived
            body_text = payload.get("body_text", "")
            body_html = payload.get("body_html", "")
            preview_source = subject or body_text or body_html or ""
            content_preview = (
                preview_source[:140] + "…"
                if len(preview_source) > 140
                else preview_source
            ) or None
            carrier_name: str | None = None
            if conversation.carrier_id is not None and not filed_away:
                carrier_obj = await Carrier.find(self.db, conversation.carrier_id)
                carrier_name = carrier_obj.name if carrier_obj else None
            event_payload = {
                "carrier_id": conversation.carrier_id,
                "carrier_name": carrier_name,
                "inbox_id": record_inbox.id,
                "conversation_id": conversation.id,
                "message_id": message_id,
                "message_type": "incoming",
                "channel_type": ChannelType.email,
                "contact_id": contact.id,
                "contact_name": contact.name,
                "contact_identifier": from_address or None,
                "content_preview": content_preview,
            }
            if ignored:
                # A blocked sender's reply on a live thread: published, so
                # whoever has the thread open sees it arrive, but flagged so
                # triage leaves it alone. Analysis needs no flag — it already
                # skips a thread with AI task creation off, as this one now is.
                event_payload["sender_filtered"] = True
            # Mail filed in the archive must not notify, be triaged or be
            # summarised — only the inbox list needs to learn the archive grew.
            await dispatch_inbound_events(
                self.dispatcher,
                event_payload,
                facts,
                conversation_status=conversation.status,
                publish_message=not filed_away,
            )
            if filed_away:
                logger.info(
                    "email_sender_ignored",
                    inbox_id=record_inbox.id,
                    conversation_id=conversation.id,
                    contact_id=contact.id,
                )

        await finish_ingest(
            self.db,
            message_id,
            record_usage=record_usage,
            dispatch_events=dispatch_events,
        )

    async def _is_ignored_sender(
        self, carrier_id: int | None, contact, from_address: str
    ) -> bool:
        """True when the carrier's sender rules say to file this mail away.

        A contact already linked to a driver is never filtered: a driver writing
        in is fleet operations by definition, whatever address they use.
        """
        if contact.driver_id is not None:
            return False
        action = await resolve_sender_action(self.db, carrier_id, from_address)
        return action == SenderRuleAction.block

    async def _set_contact(self, email: str):
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=email,
            carrier_id=self.inbox.carrier_id,
        )
        return await builder.find_or_create(email=email)
