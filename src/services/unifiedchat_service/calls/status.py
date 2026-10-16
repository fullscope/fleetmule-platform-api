import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import MessageStatus, UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.message_attributes import reread_for_update
from src.services.unifiedchat_service.usage_tracking import track_call_completed

logger = structlog.get_logger(__name__)

# Twilio CallStatus → internal MessageStatus mapping
_TERMINAL_STATUSES = {"completed", "failed", "busy", "no-answer", "canceled"}


def _message_status_for(call_status: str) -> str:
    if call_status in ("completed",):
        return MessageStatus.delivered
    if call_status in ("failed", "busy", "no-answer", "canceled"):
        return MessageStatus.failed
    # initiated, ringing, in-progress, answered → pending
    return MessageStatus.pending


class CallStatusService:
    """Update an existing voice_call message based on a Twilio status callback."""

    def __init__(
        self,
        db: AsyncSession,
        dispatcher: UcEventDispatcher,
    ):
        self.db = db
        self.dispatcher = dispatcher

    async def process(self, payload: dict) -> None:
        call_sid = payload.get("CallSid")
        call_status = (payload.get("CallStatus") or "").lower()
        call_duration = payload.get("CallDuration")
        direction = payload.get("Direction") or ""

        if not call_sid:
            logger.warning("call_status_missing_sid", payload_keys=list(payload))
            return

        message = await self._find_message(call_sid)
        if not message:
            logger.info("call_status_no_message", call_sid=call_sid, status=call_status)
            return

        try:
            duration_int = int(call_duration) if call_duration else None
        except (TypeError, ValueError):
            duration_int = None

        await reread_for_update(self.db, message)
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        previous_status = data.get("status")
        # An ended call stays ended. Twilio does not deliver callbacks in
        # order, so a late "ringing" would otherwise put a finished call back
        # to pending — and a replayed "completed" bill it again.
        if previous_status in _TERMINAL_STATUSES:
            await self.db.commit()
            logger.info(
                "call_status_after_end_ignored",
                call_sid=call_sid,
                status=previous_status,
                late_status=call_status,
            )
            return
        data["status"] = call_status
        if duration_int is not None:
            data["call_duration"] = duration_int
        # Don't overwrite call_direction once set — InitiateCallService /
        # IncomingCallService stamp it authoritatively at message creation.
        # Twilio's ``Direction`` on the status callback reflects the leg's
        # perspective, not the user-facing direction: a browser-SDK
        # outbound call has Direction="inbound" on its parent leg (the
        # SDK is "calling into" Twilio), which would mis-flip the bubble
        # to "Incoming call".
        if direction and not data.get("call_direction"):
            data["call_direction"] = (
                "outbound" if direction.startswith("outbound") else "inbound"
            )
        attrs["data"] = data
        message.content_attributes = attrs
        message.status = _message_status_for(call_status)
        self.db.add(message)
        # Billed in the commit that ends the call: billed in a later one, a
        # crash in between left the call ended — so every retry stops above —
        # and never billed. The usage row's save commits both; when nothing
        # is billed, the commit below does.
        if call_status == "completed" and duration_int:
            await self._bill(message, data, call_sid, duration_int)
        await self.db.commit()
        await self.db.refresh(message)

        conversation = await UcConversation.find(self.db, message.conversation_id)
        contact = (
            await UcContact.find(self.db, message.contact_id)
            if message.contact_id
            else None
        )

        # Inbound calls landing on the platform primary inbox stamp the
        # audience on the conversation at incoming time. Re-emit it on every
        # status callback so the WS filter routes mid-call updates to the
        # same set of users that saw the initial ring.
        audience_carrier_ids: list[int] | None = None
        if conversation is not None:
            stored = (conversation.additional_attributes or {}).get(
                "voice_audience_carrier_ids"
            )
            if isinstance(stored, list):
                audience_carrier_ids = [int(c) for c in stored if c is not None]

        event: dict = {
            "carrier_id": message.carrier_id,
            "inbox_id": message.inbox_id,
            "conversation_id": message.conversation_id,
            "message_id": message.id,
            "event": UcEventType.CALL_STATUS_UPDATED.value,
            "call_sid": call_sid,
            "call_status": call_status,
            "call_direction": data.get("call_direction"),
            "from": data.get("from"),
            "to": data.get("to"),
            "contact_name": contact.name if contact else None,
            "contact_phone": contact.phone_number if contact else None,
            "call_duration": duration_int,
        }
        if audience_carrier_ids is not None:
            event["audience_carrier_ids"] = audience_carrier_ids
        await self.dispatcher.dispatch(UcEventType.CALL_STATUS_UPDATED, event)

        # Also push a MESSAGE_UPDATED so the chat bubble status refreshes.
        message_updated_event: dict = {
            "carrier_id": message.carrier_id,
            "inbox_id": message.inbox_id,
            "channel_type": message.channel_type,
            "conversation_id": message.conversation_id,
            "message_id": message.id,
            "status": message.status,
            "event": UcEventType.MESSAGE_UPDATED.value,
        }
        if audience_carrier_ids is not None:
            message_updated_event["audience_carrier_ids"] = audience_carrier_ids
        await self.dispatcher.dispatch(
            UcEventType.MESSAGE_UPDATED,
            message_updated_event,
        )

        if conversation and call_status in _TERMINAL_STATUSES:
            inbox_updated_event: dict = {
                "carrier_id": conversation.carrier_id,
                "inbox_id": conversation.inbox_id,
                "event": UcEventType.INBOX_UPDATED.value,
            }
            if audience_carrier_ids is not None:
                inbox_updated_event["audience_carrier_ids"] = audience_carrier_ids
            await self.dispatcher.dispatch(
                UcEventType.INBOX_UPDATED,
                inbox_updated_event,
            )

    async def _bill(
        self, message: UcMessage, data: dict, call_sid: str, duration: int
    ) -> None:
        if not message.inbox_id:
            return
        inbox = await UcInbox.find(self.db, message.inbox_id)
        if inbox is None:
            return
        # Status callbacks fire on the leg that owns the recording — the
        # recording inbox's Twilio account is the one that paid for the call.
        # Use the recording inbox both as transport check and as the inbox
        # stamped on the usage record.
        direction = (
            "outgoing"
            if (data.get("call_direction") or "").lower() == "outbound"
            else "incoming"
        )
        await track_call_completed(
            self.db,
            carrier_id=message.carrier_id,
            transport_inbox=inbox,
            direction=direction,
            duration_seconds=duration,
            inbox_id=inbox.id,
            call_sid=call_sid,
            user_id=message.sender_id,
            message_id=message.id,
        )

    async def _find_message(self, call_sid: str) -> UcMessage | None:
        result = await self.db.exec(
            select(UcMessage).where(UcMessage.source_id == call_sid)
        )
        return result.first()
