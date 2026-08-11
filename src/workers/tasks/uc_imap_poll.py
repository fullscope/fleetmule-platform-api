"""Celery beat task: poll custom-inbox IMAP servers for new incoming email.

Custom carrier inboxes read mail directly over IMAP instead of relying on
forwarding/webhooks (the platform primary inbox still uses AgentMail/Resend
webhooks). This task runs on a fixed cadence, fetches messages newer than
each inbox's stored watermark, and processes them through the same
``IncomingEmailService`` the webhook path uses.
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
    """Poll every custom inbox that has IMAP configured for new email."""
    run_async(_poll_imap_inboxes_async())


async def _poll_imap_inboxes_async():
    from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
    from redis.asyncio import Redis
    from sqlmodel import select

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.providers import has_imap_config
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        result = await db.exec(
            select(UcInbox).where(UcInbox.type == UcInboxType.custom)
        )
        inboxes = [inbox for inbox in result.all() if has_imap_config(inbox)]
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
    from src.services.unifiedchat_service.inbox_channels import set_email_imap_uid
    from src.services.unifiedchat_service.providers import fetch_new_emails

    try:
        # IMAP + S3 work is blocking — keep it off the event loop.
        payloads = await asyncio.to_thread(fetch_new_emails, inbox)
    except Exception:
        logger.warning("imap_poll_fetch_failed", inbox_id=inbox.id, exc_info=True)
        return

    # Persist any watermark set during a first-time poll (returns []).
    await inbox.save(db)

    processed = 0
    for payload in payloads:
        # A PEV request or insurance notice sent from this carrier inbox gets
        # its answer back here, over IMAP — the webhook that carries
        # platform-mailbox replies never sees it. Capture onto the compliance
        # record first, then record the message in UnifiedChat as usual: a
        # carrier inbox is already carrier-scoped, so the recruiter is meant to
        # see the reply in the thread too.
        #
        # Deliberately non-fatal, and outside the block below that breaks the
        # loop: a correlation failure must cost this one reply its PEV/insurance
        # capture, not stall the inbox's whole mail flow behind an unmoving
        # watermark.
        try:
            await capture_compliance_reply(db, payload, carrier_inbox_email=inbox.email)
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
        set_email_imap_uid(inbox, payload.get("imap_uid") or 0)
        await inbox.save(db)
        processed += 1

    if processed:
        logger.info("imap_poll_inbox_done", inbox_id=inbox.id, processed=processed)
