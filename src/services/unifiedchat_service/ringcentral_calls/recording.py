"""Persist a RingCentral recording onto the UC call message.

Attaches the recording ``contentUri`` (+ duration / media type) to the call
message, then auto-enqueues Gemini transcription so the dialogue is ready by
the time an operator opens the call bubble — the RingCentral analogue of the
Twilio ``_process_call_recording_url_async`` recording handler.
"""

from __future__ import annotations

from typing import Any

import structlog
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.message_attributes import reread_for_update

logger = structlog.get_logger(__name__)


class RingCentralRecordingService:
    """Attach a RingCentral recording URI + (optional) transcript to the call message.

    The webhook payload looks like::

      {
        "body": {
          "telephonySessionId": "s-xyz",
          "recordingId": "12345",
          "contentUri": "https://media.ringcentral.com/restapi/v1.0/...",
          "duration": 42,
          "contentType": "audio/mpeg"
        }
      }
    """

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
            return

        session_id = str(body.get("telephonySessionId") or body.get("sessionId") or "")
        recording_id = str(body.get("recordingId") or body.get("id") or "")
        content_uri = body.get("contentUri") or body.get("uri") or ""
        if not session_id or not content_uri:
            return

        result = await self.db.exec(
            select(UcMessage).where(UcMessage.source_id == session_id)
        )
        message = result.first()
        if not message:
            logger.info(
                "rc_recording_orphan",
                session_id=session_id,
                recording_id=recording_id,
            )
            return

        await reread_for_update(self.db, message)
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["recording_url"] = content_uri
        if recording_id:
            data["recording_id"] = recording_id
        if "duration" in body:
            data["call_duration"] = body.get("duration")
        content_type = body.get("contentType") or body.get("content_type")
        if content_type:
            # Stash the media type so the recording-proxy endpoint and the
            # Gemini transcription task hand the audio back/forward with the
            # right Content-Type (RC recordings are typically audio/mpeg).
            data["recording_content_type"] = content_type
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        await message.save(self.db)

        # Auto-kick AI transcription so the dialogue is ready by the time an
        # operator opens the call bubble — mirrors the Twilio recording-url
        # handler. RingCentral has no out-of-band transcription product we can
        # rely on, so we transcribe the recording audio with Gemini in a
        # Celery task (it downloads the media, which needs an RC OAuth token).
        # The summary stays on-demand, generated when the operator opens the
        # Call Summary tab. Enqueued lazily to avoid importing Celery at the
        # service module's import time.
        from src.workers.celery_app import app as celery_app

        celery_app.send_task(
            "src.workers.tasks.uc_calls.process_ringcentral_call_transcription",
            args=[{"CallSid": session_id}],
        )
        logger.info(
            "rc_call_transcription_auto_enqueued",
            session_id=session_id,
            message_id=message.id,
            recording_id=recording_id,
        )

        await self.dispatcher.dispatch(
            UcEventType.CALL_STATUS_UPDATED,
            {
                "carrier_id": message.carrier_id,
                "inbox_id": message.inbox_id,
                "conversation_id": message.conversation_id,
                "message_id": message.id,
                "call_sid": session_id,
                "call_status": data.get("status") or "completed",
                "call_duration": data.get("call_duration"),
                "recording_url": content_uri,
                "event": UcEventType.CALL_STATUS_UPDATED.value,
            },
        )
