"""Process inbound voice events pushed by a RingCentral webhook.

The RC telephony-sessions event payload looks like::

    {
      "uuid": "...",
      "event": "/restapi/v1.0/account/~/extension/~/telephony/sessions",
      "body": {
        "telephonySessionId": "s-xyz",
        "parties": [{
          "id": "p-1",
          "direction": "Inbound",
          "status": {"code": "Setup"},
          "from": {"phoneNumber": "+1..."},
          "to": {"phoneNumber": "+1..."}
        }]
      }
    }

We translate that into the same UcMessage shape the Twilio inbound flow
produces so the conversation UI behaves identically regardless of the
underlying provider.
"""

from __future__ import annotations

from typing import Any

import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_channel_phone import ChannelPhone
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
    mark_contact_inbox_used,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.inbox_resolver import (
    find_carrier_ids_with_contact_phone,
    resolve_record_inbox,
)
from src.services.unifiedchat_service.ingest_locks import (
    channel_lock_key,
    message_lock_key,
    uc_advisory_xact_lock,
)

logger = structlog.get_logger(__name__)


# RingCentral status code → our UC call status string. ``Setup``/``Proceeding``
# correspond to ringing; ``Answered`` to in-progress; ``Disconnected`` to
# completed (with ``reason`` discriminating completed vs busy/no-answer).
_STATUS_MAP = {
    "Setup": "ringing",
    "Proceeding": "ringing",
    "Answered": "in-progress",
    "Disconnected": "completed",
    "Gone": "completed",
    "Parked": "in-progress",
    "Hold": "in-progress",
    "VoiceMail": "completed",
    "FaxReceive": "completed",
    "VoiceMailScreening": "in-progress",
}


def _format_e164(phone: str | None) -> str | None:
    if not phone:
        return None
    return BaseSmsService.format_phone_number(phone)


# How a call that ended without being completed ended, by the party's
# ``status.reason``. Anything else that disconnects is a completed call.
_UNCOMPLETED_REASONS = {
    "TargetBusy": "busy",
    "Busy": "busy",
    "NoAnswer": "no-answer",
    "Timeout": "no-answer",
    "InternalError": "failed",
    "InvalidNumber": "failed",
    "InternationalDisabled": "failed",
    "DestinationBlocked": "failed",
    "NotEnoughFunds": "failed",
    "NoSuchUser": "failed",
}

_TERMINAL_STATUSES = frozenset({"completed", "failed", "busy", "no-answer"})


def _map_status(party: dict[str, Any]) -> str:
    status = party.get("status") or {}
    code = status.get("code") or ""
    mapped = _STATUS_MAP.get(code, code.lower() or "unknown")
    if code in ("Disconnected", "Gone"):
        reason = _UNCOMPLETED_REASONS.get(status.get("reason") or "")
        if reason:
            return reason
        if party.get("missedCall"):
            return "no-answer"
    return mapped


def _extract_recording_id(parties: list[Any]) -> str:
    """Return the first recording id found on any party, or ``""``.

    RC attaches ``recordings: [{"id": ..., "active": bool}]`` to whichever
    party is being recorded; the id is stable for the session.
    """
    for p in parties:
        if not isinstance(p, dict):
            continue
        recordings = p.get("recordings") or []
        if not isinstance(recordings, list):
            continue
        for rec in recordings:
            if isinstance(rec, dict) and rec.get("id"):
                return str(rec["id"])
    return ""


class RingCentralCallIncomingService:
    """Handle the ``Setup`` (ringing) phase of an inbound RC telephony session."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        dispatcher: UcEventDispatcher,
    ):
        self.db = db
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(
        self, payload: dict[str, Any], *, from_status_event: bool = False
    ) -> tuple[int, int, str]:
        """Record the inbound call ``payload`` announces.

        ``from_status_event`` records it from a later status event when the
        ringing one never arrived — RingCentral does not redeliver, and a
        status for a call with no record would otherwise be dropped. The record
        is then created as ringing and the caller applies the status, so no
        ringing event is published for a call already past it.
        """
        body = payload.get("body") or payload
        if not isinstance(body, dict):
            return (0, 0, "")

        session_id = str(body.get("telephonySessionId") or body.get("sessionId") or "")
        parties = body.get("parties") or []
        if not isinstance(parties, list) or not parties:
            return (0, 0, session_id)

        # Only act on the inbound leg in its initial state — subsequent
        # status transitions for the same session are handled by the
        # status processor below.
        inbound = next(
            (
                p
                for p in parties
                if isinstance(p, dict)
                and (p.get("direction") or "").lower() == "inbound"
            ),
            None,
        )
        if not inbound:
            return (0, 0, session_id)

        status_code = ((inbound.get("status") or {}).get("code")) or ""
        if status_code not in ("Setup", "Proceeding") and not from_status_event:
            return (0, 0, session_id)

        from_phone = _format_e164((inbound.get("from") or {}).get("phoneNumber"))
        to_phone = _format_e164((inbound.get("to") or {}).get("phoneNumber"))
        if not from_phone:
            logger.warning("rc_call_incoming_missing_from", session_id=session_id)
            return (0, 0, session_id)

        # Idempotency — RC redelivers events so dedupe on session id.
        if session_id:
            existing = await self.db.exec(
                select(UcMessage).where(UcMessage.source_id == session_id)
            )
            if existing.first():
                return (0, 0, session_id)

        contact, contact_inbox = await self._set_contact(from_phone, None)
        contact_inbox_id = contact_inbox.id
        record_inbox = await resolve_record_inbox(self.db, self.inbox, contact, "phone")

        builder = ConversationBuilder(
            db=self.db,
            inbox_id=record_inbox.id,
            contact_id=contact.id,
            carrier_id=record_inbox.carrier_id,
            lock_to_single=record_inbox.lock_to_single_conversation,
        )
        conversation, created = await builder.find_or_create()

        # A lock-to-single inbox finds its one conversation whatever its
        # status; a call into one the operator archived reopens it.
        reopened_from = (
            ConversationStatus.archived
            if not created and conversation.status == ConversationStatus.archived
            else None
        )

        audience_carrier_ids: list[int] | None = None
        if record_inbox.type == UcInboxType.primary:
            audience_carrier_ids = await find_carrier_ids_with_contact_phone(
                self.db, from_phone
            )
            attrs = dict(conversation.additional_attributes or {})
            if attrs.get("voice_audience_carrier_ids") != audience_carrier_ids:
                attrs["voice_audience_carrier_ids"] = audience_carrier_ids
                conversation.additional_attributes = attrs
                flag_modified(conversation, "additional_attributes")
                await conversation.save(self.db)

        await self._ensure_channel_phone(from_phone)

        if session_id:
            # The ringing event and a status event can both create the record.
            await uc_advisory_xact_lock(
                self.db, message_lock_key(self.inbox.id, f"rc-call:{session_id}")
            )
            existing = await self.db.exec(
                select(UcMessage).where(UcMessage.source_id == session_id)
            )
            if existing.first():
                return (0, 0, session_id)

        msg_builder = MessageBuilder(
            db=self.db,
            carrier_id=record_inbox.carrier_id,
            conversation_id=conversation.id,
            inbox_id=record_inbox.id,
        )
        message = await msg_builder.create(
            content=f"Incoming call from {from_phone}",
            content_type=ContentType.voice_call,
            message_type=MessageType.incoming,
            source_id=session_id or None,
            contact_id=contact.id,
            channel_type=ChannelType.phone_call,
            status=MessageStatus.pending,
            sender_name=contact.name,
            content_attributes={
                "data": {
                    "session_id": session_id,
                    "party_id": inbound.get("id"),
                    "status": "ringing",
                    "call_direction": "inbound",
                    "provider": "ringcentral",
                    "from": from_phone,
                    "to": to_phone,
                }
            },
        )
        await mark_contact_inbox_used(self.db, contact_inbox_id)

        await self._dispatch(
            conversation=conversation,
            record_inbox=record_inbox,
            message=message,
            contact=contact,
            from_phone=from_phone,
            to_phone=to_phone,
            session_id=session_id,
            audience_carrier_ids=audience_carrier_ids,
            created=created,
            reopened_from=reopened_from,
            announce_ringing=not from_status_event,
        )
        return (conversation.id, message.id, session_id)

    async def _set_contact(self, phone_number: str, name: str | None):
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=phone_number,
            carrier_id=self.inbox.carrier_id,
        )
        return await builder.find_or_create(name=name, phone_number=phone_number)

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

    async def _dispatch(
        self,
        *,
        conversation,
        record_inbox: UcInbox,
        message,
        contact,
        from_phone: str,
        to_phone: str | None,
        session_id: str,
        audience_carrier_ids: list[int] | None,
        created: bool,
        reopened_from: str | None = None,
        announce_ringing: bool = True,
    ) -> None:
        carrier_name: str | None = None
        if conversation.carrier_id is not None:
            carrier_obj = await Carrier.find(self.db, conversation.carrier_id)
            carrier_name = carrier_obj.name if carrier_obj else None
        base_event: dict[str, Any] = {
            "carrier_id": conversation.carrier_id,
            "carrier_name": carrier_name,
            "inbox_id": record_inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
        }
        if audience_carrier_ids is not None:
            base_event["audience_carrier_ids"] = audience_carrier_ids
        await self.dispatcher.dispatch(
            UcEventType.MESSAGE_CREATED,
            {
                **base_event,
                "event": UcEventType.MESSAGE_CREATED.value,
                "message_type": MessageType.incoming,
                "channel_type": ChannelType.phone_call,
                "contact_id": contact.id,
                "contact_name": contact.name,
                "content_preview": f"Incoming call from {from_phone}",
            },
        )
        if created:
            await self.dispatcher.dispatch(
                UcEventType.CONVERSATION_CREATED,
                {
                    **base_event,
                    "channel_type": ChannelType.phone_call,
                    "event": UcEventType.CONVERSATION_CREATED.value,
                },
            )
        if announce_ringing:
            await self.dispatcher.dispatch(
                UcEventType.CALL_STATUS_UPDATED,
                {
                    **base_event,
                    "event": UcEventType.CALL_STATUS_UPDATED.value,
                    "call_sid": session_id,
                    "call_status": "ringing",
                    "call_direction": "inbound",
                    "provider": "ringcentral",
                    "from": from_phone,
                    "to": to_phone,
                    "contact_name": contact.name,
                    "contact_phone": contact.phone_number,
                    "call_duration": None,
                },
            )
        if reopened_from and conversation.status != reopened_from:
            await self.dispatcher.dispatch(
                UcEventType.CONVERSATION_STATUS_CHANGED,
                {
                    **base_event,
                    "event": UcEventType.CONVERSATION_STATUS_CHANGED.value,
                    "old_status": reopened_from,
                    "new_status": conversation.status,
                },
            )
        inbox_updated_event: dict[str, Any] = {
            "carrier_id": conversation.carrier_id,
            "inbox_id": record_inbox.id,
            "event": UcEventType.INBOX_UPDATED.value,
        }
        if audience_carrier_ids is not None:
            inbox_updated_event["audience_carrier_ids"] = audience_carrier_ids
        await self.dispatcher.dispatch(UcEventType.INBOX_UPDATED, inbox_updated_event)


class RingCentralCallStatusService:
    """Update an existing call message as RC pushes status transitions.

    Looks up the persisted message by the telephony session id (which we
    stored as ``source_id``), patches its status + duration, and dispatches
    a CALL_STATUS_UPDATED so the UI re-renders.

    When the call ends and a recording rode along on the telephony event
    (RC puts a ``recordings`` array on the party when call recording is
    enabled), it hands the recording off to ``RingCentralRecordingService``
    to attach the media URL and kick off transcription — the RC analogue of
    Twilio's separate recording-status callback.
    """

    def __init__(
        self,
        db: AsyncSession,
        dispatcher: UcEventDispatcher,
        inbox: UcInbox | None = None,
    ):
        self.db = db
        self.dispatcher = dispatcher
        # Needed to mint the RC OAuth token when attaching a recording. The
        # webhook always supplies it; it's optional only so older call sites
        # that just patch status keep working.
        self.inbox = inbox

    async def process(self, payload: dict[str, Any]) -> None:
        body = payload.get("body") or payload
        if not isinstance(body, dict):
            return
        session_id = str(body.get("telephonySessionId") or body.get("sessionId") or "")
        if not session_id:
            return

        parties = body.get("parties") or []
        if not isinstance(parties, list) or not parties:
            return
        party = parties[0]
        if not isinstance(party, dict):
            return

        message = await self._find_message(session_id)
        if message is None and self.inbox is not None:
            # The status overtook the ringing event, or the ringing event was
            # lost. RingCentral does not redeliver either, so an inbound call
            # is recorded from this event instead of being dropped.
            await RingCentralCallIncomingService(
                db=self.db, inbox=self.inbox, dispatcher=self.dispatcher
            ).process(payload, from_status_event=True)
            message = await self._find_message(session_id)
        if message is None:
            logger.info("rc_call_status_no_message", session_id=session_id)
            return

        new_status = _map_status(party)
        duration = None
        # Disconnected events carry the call length on the party.
        if (party.get("status") or {}).get("code") == "Disconnected":
            duration = (party.get("status") or {}).get("rcc")
            duration = (party.get("status") or {}).get("callDuration", duration)

        # Recording id rides on a party's ``recordings`` array when call
        # recording is enabled on the RC account. It can appear on any party
        # and persists across status transitions, so scan all of them.
        recording_id = _extract_recording_id(parties)

        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        is_terminal = new_status in _TERMINAL_STATUSES
        # Only attach once the call has ended (the media isn't available
        # before then) and only if we haven't already attached it — this
        # also dedupes RC's event redelivery.
        attach_recording = (
            bool(recording_id) and is_terminal and not data.get("recording_url")
        )

        # Diagnostic: surface the recording-attach decision so we can see why a
        # call did/didn't kick off transcription. ``party_keys`` reveals whether
        # RC even ships a ``recordings`` array on this account's telephony event.
        logger.info(
            "rc_call_status_recording_check",
            session_id=session_id,
            new_status=new_status,
            status_code=(party.get("status") or {}).get("code"),
            recording_id=recording_id or None,
            is_terminal=is_terminal,
            already_attached=bool(data.get("recording_url")),
            attach_recording=attach_recording,
            party_count=len(parties),
            party_keys=sorted(party.keys()),
        )

        if (
            data.get("status") == new_status
            and duration is None
            and not attach_recording
        ):
            return
        # An ended call stays ended: events are not delivered in order, and a
        # late ``Answered`` would otherwise reopen a finished call.
        if data.get("status") in _TERMINAL_STATUSES and not is_terminal:
            logger.info(
                "rc_call_status_late_ignored",
                session_id=session_id,
                status=data.get("status"),
                late_status=new_status,
            )
            return
        data["status"] = new_status
        if duration is not None:
            data["call_duration"] = duration
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        if is_terminal:
            message.status = (
                MessageStatus.delivered
                if new_status == "completed"
                else MessageStatus.failed
            )
        await message.save(self.db)

        # Re-emit the caller identity on every transition so the UI's terminal
        # toast ("Call with … ended") and modal can render the contact instead
        # of falling back to "Unknown". ``from``/``to`` were stamped on the
        # message at incoming time; the contact carries the resolved name.
        contact = (
            await UcContact.find(self.db, message.contact_id)
            if message.contact_id
            else None
        )
        await self.dispatcher.dispatch(
            UcEventType.CALL_STATUS_UPDATED,
            {
                "carrier_id": message.carrier_id,
                "inbox_id": message.inbox_id,
                "conversation_id": message.conversation_id,
                "message_id": message.id,
                "call_sid": session_id,
                "call_status": new_status,
                "call_direction": data.get("call_direction"),
                "provider": "ringcentral",
                "from": data.get("from"),
                "to": data.get("to"),
                "contact_name": contact.name if contact else None,
                "contact_phone": contact.phone_number if contact else None,
                "call_duration": duration,
                "event": UcEventType.CALL_STATUS_UPDATED.value,
            },
        )

        # Hand the recording off to the recording service, which attaches the
        # media URL and auto-enqueues transcription. The telephony event only
        # carries the recording id, so we construct the content URL ourselves.
        if attach_recording and self.inbox is not None:
            from src.services.unifiedchat_service.providers import (
                get_ringcentral_service_for_inbox,
            )
            from src.services.unifiedchat_service.ringcentral_calls.recording import (
                RingCentralRecordingService,
            )

            try:
                rc_service = get_ringcentral_service_for_inbox(self.inbox)
                content_uri = rc_service.recording_content_uri(recording_id)
            except Exception:
                logger.warning(
                    "rc_recording_uri_build_failed",
                    session_id=session_id,
                    recording_id=recording_id,
                    exc_info=True,
                )
                content_uri = ""
            if content_uri:
                await RingCentralRecordingService(
                    db=self.db, inbox=self.inbox, dispatcher=self.dispatcher
                ).process(
                    {
                        "body": {
                            "telephonySessionId": session_id,
                            "recordingId": recording_id,
                            "contentUri": content_uri,
                        }
                    }
                )

    async def _find_message(self, session_id: str) -> UcMessage | None:
        result = await self.db.exec(
            select(UcMessage)
            .where(UcMessage.source_id == session_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.first()
