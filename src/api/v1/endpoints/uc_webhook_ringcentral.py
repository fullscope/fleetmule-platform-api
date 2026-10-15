"""RingCentral webhook receiver — SMS, telephony sessions, and recordings.

All four event types arrive on a single endpoint scoped by inbox id so
we can look up the carrier's credentials without parsing the event body.

Auth model
----------
RingCentral pushes events as ``application/json``. On subscription create
we register a ``verificationToken`` that RC echoes back via the
``Verification-Token`` header on every subsequent POST — we compare it
constant-time against the value stored in the inbox phone channel.

Subscription validation
-----------------------
When RC creates a webhook subscription it first sends a request carrying a
``Validation-Token`` header that we must echo back as a header in our
response. We always handle this on the same endpoint.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fleetmule_core.models.uc_inbox import UcInbox
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.requests import ClientDisconnect

from src.api.deps import get_uc_db, get_uc_dispatcher
from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.inbox_channels import (
    get_ringcentral_credentials,
)
from src.services.unifiedchat_service.ringcentral_calls.incoming import (
    RingCentralCallIncomingService,
    RingCentralCallStatusService,
)
from src.services.unifiedchat_service.ringcentral_calls.recording import (
    RingCentralRecordingService,
)
from src.services.unifiedchat_service.ringcentral_sms.incoming import (
    RingCentralSmsIncomingService,
)
from src.utils.secret_compare import secrets_equal
from src.utils.webhook_body import as_dict, json_object

logger = structlog.get_logger(__name__)
router = APIRouter()


def _classify_event(event: str) -> str:
    """Bucket the RC ``event`` filter string into one of our handlers."""
    if "message-store/instant" in event:
        return "sms"
    if "telephony/sessions" in event or "presence" in event:
        return "call_status"
    if "/recording" in event:
        return "recording"
    return "unknown"


@router.post("/{inbox_id}")
async def receive_ringcentral_event(
    inbox_id: int,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher: UcEventDispatcher = Depends(get_uc_dispatcher),
):
    """Single entry point for all RC webhook events for one inbox.

    The inbox id in the path is the credential lookup key — every RC
    subscription we create points at a different ``/inbox_id`` URL so we
    never need to demultiplex events by phoneNumber/account.
    """
    # Handshake: RC sends a Validation-Token header on subscription create
    # which must be echoed back as a response header for the subscription
    # to be activated. The body can be empty.
    validation_token = request.headers.get("Validation-Token")
    if validation_token:
        response.headers["Validation-Token"] = validation_token
        return {"ok": True}

    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
        raise HTTPException(status_code=404, detail="Inbox not found")

    creds = get_ringcentral_credentials(inbox)
    expected_token = creds.get("ringcentral_webhook_verification_token") or ""
    received_token = request.headers.get("Verification-Token") or ""

    # When no token is configured we accept the event but log a warning —
    # this matches the existing Twilio dev-mode behaviour where signature
    # validation is skipped on empty secrets.
    if expected_token:
        if not secrets_equal(received_token, expected_token):
            logger.warning(
                "rc_webhook_invalid_token",
                inbox_id=inbox.id,
                has_header=bool(received_token),
            )
            raise HTTPException(status_code=403, detail="Invalid verification token")
    else:
        logger.info("rc_webhook_unverified", inbox_id=inbox.id)

    try:
        raw_body = await request.body()
    except ClientDisconnect:
        # RC occasionally tears down the connection before we read the body
        # (its retry/dedup logic). Nothing to process — ack so RC doesn't flag
        # the delivery as failed and back off the subscription.
        logger.info("rc_webhook_client_disconnect", inbox_id=inbox.id)
        return {"ok": True}
    payload: dict[str, Any] = json_object(raw_body)
    event = str(payload.get("event") or "").lower()
    kind = _classify_event(event)
    logger.info(
        "rc_webhook_received",
        inbox_id=inbox.id,
        kind=kind,
        # ``event`` is structlog's positional log-message key; use ``rc_event``
        # for the RC event-filter string to avoid a kwarg collision (500).
        rc_event=event,
        uuid=payload.get("uuid"),
    )

    if kind == "sms":
        service = RingCentralSmsIncomingService(
            db=db, inbox=inbox, dispatcher=dispatcher
        )
        try:
            await service.process(payload)
        except Exception:
            # RingCentral does not redeliver an event whose webhook failed, so
            # a failure here (a contact merge holding the sender's rows, a
            # dropped connection) would lose the text. The retrying task takes
            # it instead; ingest dedupes by message id, so a text stored before
            # the failure is not stored twice.
            # ``inbox_id`` from the path: after a failed write the ORM instance
            # is expired and reading ``inbox.id`` would raise here.
            logger.exception(
                "rc_sms_inline_failed", inbox_id=inbox_id, uuid=payload.get("uuid")
            )
            _queue_sms_retry(inbox_id, payload)
    elif kind == "call_status":
        body = as_dict(payload.get("body"))
        parties = body.get("parties") or []
        if not isinstance(parties, list):
            parties = []
        # Setup/Proceeding from inbound leg → create new incoming-call message;
        # everything else → patch an existing message.
        is_initial_inbound = any(
            isinstance(p, dict)
            and (p.get("direction") or "").lower() == "inbound"
            and ((p.get("status") or {}).get("code")) in ("Setup", "Proceeding")
            for p in parties
        )
        if is_initial_inbound:
            incoming = RingCentralCallIncomingService(
                db=db, inbox=inbox, dispatcher=dispatcher
            )
            await incoming.process(payload)
        else:
            status_service = RingCentralCallStatusService(
                db=db, dispatcher=dispatcher, inbox=inbox
            )
            await status_service.process(payload)
    elif kind == "recording":
        recording = RingCentralRecordingService(
            db=db, inbox=inbox, dispatcher=dispatcher
        )
        await recording.process(payload)
    else:
        logger.info("rc_webhook_unhandled_event", rc_event=event)

    return {"ok": True}


def _queue_sms_retry(inbox_id: int, payload: dict[str, Any]) -> None:
    from src.workers.celery_app import app as celery_app

    try:
        celery_app.send_task(
            "src.workers.tasks.uc_ingest_recovery.retry_ringcentral_sms",
            args=[inbox_id, payload],
        )
    except Exception:
        logger.exception("rc_sms_retry_not_queued", inbox_id=inbox_id)
