"""Celery beat task: poll custom carrier inboxes for new incoming email.

Custom carrier inboxes read mail directly from the carrier's own mailbox
instead of relying on forwarding/webhooks (the platform primary inbox still
uses AgentMail/Resend webhooks). This task runs on a fixed cadence, fetches
messages newer than each inbox's stored watermark, and processes them through
the same ``IncomingEmailService`` the webhook path uses.

Whether a given inbox is read over IMAP, through the Gmail REST API or through
Microsoft Graph is decided by ``providers.fetch_incoming_email``; the watermark
it advances differs to match (an IMAP UID, a Gmail ``historyId``, a Graph
arrival timestamp), which ``advance_email_watermark`` hides. Nothing in this
task depends on either.
"""

import asyncio

import structlog

from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.uc_imap_poll.poll_imap_inboxes",
    soft_time_limit=240,
    time_limit=300,
)
def poll_imap_inboxes():
    """Poll every custom inbox with a reachable mailbox for new email."""
    run_async(_poll_imap_inboxes_async())


async def _poll_imap_inboxes_async():
    from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
    from redis.asyncio import Redis
    from sqlmodel import select

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.providers import has_incoming_email_config
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        result = await db.exec(
            select(UcInbox).where(UcInbox.type == UcInboxType.custom)
        )
        inboxes = [inbox for inbox in result.all() if has_incoming_email_config(inbox)]
        if not inboxes:
            logger.warning("imap_poll no inboxes")
            return

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            for inbox in inboxes:
                await _poll_one_inbox(db, dispatcher, inbox)
        finally:
            await redis.aclose()


async def _poll_one_inbox(db, dispatcher, inbox) -> None:
    from src.services.unifiedchat_service.compliance_inbound import (
        capture_compliance_reply,
    )
    from src.services.unifiedchat_service.email.incoming import IncomingEmailService
    from src.services.unifiedchat_service.inbox_channels import (
        advance_email_watermark,
        describe_email_transport,
    )
    from src.services.unifiedchat_service.providers import fetch_incoming_email

    try:
        # Mailbox + S3 work is blocking — keep it off the event loop.
        payloads = await asyncio.to_thread(fetch_incoming_email, inbox)
    except Exception:
        # Name the mailbox provider (gmail/outlook/custom) and how it
        # authenticates — a bare inbox id can't be triaged from the log alone,
        # and this path also covers OAuth refreshes that fail before any
        # connection is opened.
        logger.warning(
            "imap_poll_fetch_failed",
            inbox_id=inbox.id,
            **describe_email_transport(inbox),
            exc_info=True,
        )
        return

    # Persist any watermark set during a first-time poll (returns []).
    await inbox.save(db)

    processed = 0
    for payload in payloads:
        # A PEV request or insurance notice sent from this carrier inbox gets
        # its answer back here, through whichever mailbox transport the inbox
        # uses — the webhook that carries platform-mailbox replies never sees
        # it. Capture onto the compliance record first, then record the message
        # in UnifiedChat as usual: a carrier inbox is already carrier-scoped,
        # so the recruiter is meant to see the reply in the thread too.
        #
        # Deliberately non-fatal, and outside the block below that breaks the
        # loop: a correlation failure must cost this one reply its PEV/insurance
        # capture, not stall the inbox's whole mail flow behind an unmoving
        # watermark.
        try:
            await capture_compliance_reply(
                db,
                payload,
                carrier_inbox_email=inbox.email,
                carrier_id=inbox.carrier_id,
            )
        except Exception:
            logger.warning(
                "imap_poll_compliance_capture_failed",
                inbox_id=inbox.id,
                message_id=payload.get("message_id"),
                exc_info=True,
            )

        try:
            service = IncomingEmailService(db=db, inbox=inbox, dispatcher=dispatcher)
            await service.process(payload)
        except Exception:
            # Leave the watermark where it is so this message is retried on
            # the next poll rather than silently dropped.
            logger.warning("imap_poll_process_failed", inbox_id=inbox.id, exc_info=True)
            break
        advance_email_watermark(inbox, payload)
        await inbox.save(db)
        processed += 1

    if processed:
        logger.info("imap_poll_inbox_done", inbox_id=inbox.id, processed=processed)
