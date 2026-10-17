"""AI summary for a call transcript.

This is the DB-bound counterpart to ``summary.summarise_dialogue`` (which is
the pure LLM helper). It owns the persistence + event-dispatch + usage-
tracking lifecycle so the endpoint and Celery task are thin shells.

Every recorded call is summarised as soon as its transcript lands
(``queue_summary_for_transcript``, called by both providers' transcript
services): the inbox shows the summary under the call bubble, with a
headline as its label, without anyone asking for it (ENG-1183). It is still
its own task, not part of the transcript write, so a summary failure never
marks a good transcript failed.
"""

from datetime import UTC, datetime

import structlog
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.calls.summary import summarise_dialogue
from src.services.unifiedchat_service.usage_tracking import (
    track_call_summary_tokens,
)

logger = structlog.get_logger(__name__)

SUMMARY_TASK_NAME = "src.workers.tasks.uc_calls.process_call_summary"


def queue_summary_for_transcript(message: UcMessage) -> bool:
    """Queue the AI summary for a call whose transcript was just written.

    Nothing is queued when there is no dialogue to summarise, or when a
    summary is already attached or being written: a redelivered transcript
    webhook, or a transcript re-run on the same recording, must not pay for a
    second. Returns whether a task was sent.

    A failure to enqueue is logged, never raised — the caller has just saved
    a good transcript and must not mark it failed over the summary. The inbox
    asks for a missing summary itself when it shows the call.
    """
    data = (message.content_attributes or {}).get("data") or {}
    transcript = data.get("transcript") or {}
    if transcript.get("status") != "ready":
        return False
    if not (transcript.get("dialogue") or "").strip():
        return False
    if (data.get("summary") or {}).get("status") in ("ready", "processing"):
        return False

    try:
        # Imported here so the service module does not load Celery on import.
        from src.workers.celery_app import app as celery_app

        celery_app.send_task(SUMMARY_TASK_NAME, args=[{"CallSid": message.source_id}])
    except Exception:
        logger.exception(
            "call_summary_auto_enqueue_failed",
            call_sid=message.source_id,
            message_id=message.id,
        )
        return False

    logger.info(
        "call_summary_auto_enqueued",
        call_sid=message.source_id,
        message_id=message.id,
    )
    return True


class CallSummaryService:
    """Runs Gemini summarisation against a call's persisted transcript dialogue."""

    def __init__(self, db: AsyncSession, dispatcher: UcEventDispatcher):
        self.db = db
        self.dispatcher = dispatcher

    async def process(self, payload: dict) -> None:
        call_sid = payload.get("CallSid")
        if not call_sid:
            logger.info("call_summary_skip_missing_sid")
            return

        message = await self._find_message(call_sid)
        if not message:
            logger.info("call_summary_no_message", call_sid=call_sid)
            return

        data = (message.content_attributes or {}).get("data") or {}
        transcript = data.get("transcript") or {}
        dialogue = (transcript.get("dialogue") or "").strip()

        if transcript.get("status") != "ready" or not dialogue:
            # Endpoint should keep us out of here, but defend in case the
            # task was enqueued before the transcript reached ``ready``.
            logger.info(
                "call_summary_skipped_transcript_not_ready",
                call_sid=call_sid,
                transcript_status=transcript.get("status"),
                has_dialogue=bool(dialogue),
            )
            await self._mark_failed(
                call_sid,
                message,
                RuntimeError("Transcript is not ready yet — cannot generate summary."),
            )
            return

        # Flip to processing + notify so the tab shows a spinner instead of
        # the stale "no summary available" state.
        await self._mark_processing(call_sid, message)

        try:
            summary_blob, summary_usage = await summarise_dialogue(dialogue)
        except Exception as exc:
            logger.exception("call_summary_generation_failed", call_sid=call_sid)
            try:
                await self._mark_failed(call_sid, message, exc)
            except Exception:
                logger.exception("call_summary_mark_failed_error", call_sid=call_sid)
            raise

        message = await self._find_message(call_sid) or message
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["summary"] = summary_blob
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        await message.save(self.db)
        await self._dispatch_message_updated(message, attrs)

        inbox = (
            await UcInbox.find(self.db, message.inbox_id) if message.inbox_id else None
        )
        await track_call_summary_tokens(
            self.db,
            carrier_id=message.carrier_id,
            input_tokens=summary_usage["input_tokens"],
            output_tokens=summary_usage["output_tokens"],
            model_spec=summary_usage["model_spec"],
            cost_usd=summary_usage.get("cost_usd"),
            inbox_id=inbox.id if inbox else None,
            call_sid=call_sid,
            user_id=message.sender_id,
            message_id=message.id,
        )

        logger.info(
            "call_summary_attached",
            call_sid=call_sid,
            message_id=message.id,
            action_count=len(summary_blob.get("suggested_actions") or []),
        )

    async def _find_message(self, call_sid: str) -> UcMessage | None:
        result = await self.db.exec(
            select(UcMessage).where(UcMessage.source_id == call_sid)
        )
        return result.first()

    async def _mark_processing(self, call_sid: str, message: UcMessage) -> None:
        message = await self._find_message(call_sid) or message
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        summary = dict(data.get("summary") or {})
        summary.update(
            status="processing",
            started_at=datetime.now(UTC).isoformat(),
        )
        summary.pop("error", None)
        data["summary"] = summary
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        await message.save(self.db)
        await self._dispatch_message_updated(message, attrs)

    async def _mark_failed(
        self, call_sid: str, message: UcMessage, exc: Exception
    ) -> None:
        message = await self._find_message(call_sid) or message
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        summary = dict(data.get("summary") or {})
        summary.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}"[:500],
            completed_at=datetime.now(UTC).isoformat(),
        )
        data["summary"] = summary
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        await message.save(self.db)
        await self._dispatch_message_updated(message, attrs)

    async def _dispatch_message_updated(
        self, message: UcMessage, content_attributes: dict
    ) -> None:
        await self.dispatcher.dispatch(
            UcEventType.MESSAGE_UPDATED,
            {
                "carrier_id": message.carrier_id,
                "inbox_id": message.inbox_id,
                "channel_type": message.channel_type,
                "conversation_id": message.conversation_id,
                "message_id": message.id,
                "status": message.status,
                "content_attributes": content_attributes,
                "event": UcEventType.MESSAGE_UPDATED.value,
            },
        )
