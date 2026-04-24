import base64
import hashlib
import hmac
import json
import time
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fleetmule_core.models.driver import Driver
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.api.v1.endpoints.auth import limiter
from src.settings import get_settings

logger = structlog.get_logger()

router = APIRouter()

# Checkr signs each webhook request with HMAC-SHA256.
# The signature is sent in the ``X-Checkr-Signature`` header as
# ``sha256=<hex_digest>``.  See https://docs.checkr.com/reference/webhooks.
_CHECKR_SIG_HEADER = "X-Checkr-Signature"


def _verify_checkr_signature(body: bytes, header: str, secret: str) -> bool:
    """Return True if the HMAC-SHA256 signature in *header* matches *body*.

    Checkr sends the header as ``sha256=<hex_digest>``.  The prefix is
    mandatory — bare hex digests are rejected to prevent accidental bypass.
    """
    if not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    received = header[len("sha256=") :]
    return hmac.compare_digest(expected, received)


# Resend uses Svix for webhook signing.  The signature is sent in the
# ``svix-signature`` header as comma-separated ``v1,<base64_hmac>``
# entries.  See https://docs.svix.com/receiving/verifying-payloads/how
_SVIX_TOLERANCE_SECONDS = 300  # 5-minute timestamp tolerance


def _verify_svix_signature(
    body: bytes,
    *,
    svix_id: str,
    svix_timestamp: str,
    svix_signature: str,
    secret: str,
) -> bool:
    """Verify a Svix-style webhook signature (used by Resend).

    *secret* is the raw signing key from the provider dashboard, typically
    prefixed with ``whsec_``.  The prefix is stripped before decoding the
    base64 key material.

    Returns ``True`` when at least one ``v1`` signature entry matches the
    expected HMAC-SHA256 over ``{svix_id}.{svix_timestamp}.{body}``.
    Also rejects stale timestamps (> 5 min) to prevent replay attacks.
    """
    # Validate timestamp freshness
    try:
        ts = int(svix_timestamp)
    except (ValueError, TypeError):
        return False
    if abs(time.time() - ts) > _SVIX_TOLERANCE_SECONDS:
        return False

    # Decode the signing key (strip optional whsec_ prefix)
    raw_secret = secret.removeprefix("whsec_")
    try:
        key = base64.b64decode(raw_secret)
    except Exception:
        return False
    if len(key) < 16:
        # Reject misconfigured secrets with insufficient key material
        # (e.g. operator pasted just "whsec_" without the base64 payload)
        return False

    # Compute expected signature
    signed_content = f"{svix_id}.{svix_timestamp}.".encode() + body
    expected = base64.b64encode(
        hmac.new(key, signed_content, hashlib.sha256).digest()
    ).decode()

    # Check each v1 entry in the comma-separated signature header
    for entry in svix_signature.split(" "):
        parts = entry.split(",", 1)
        if len(parts) == 2 and parts[0] == "v1":
            if hmac.compare_digest(expected, parts[1]):
                return True
    return False


@router.post("/checkr")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def checkr_webhook(
    request: Request,
    db: AsyncSessionDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Handle Checkr webhooks.

    Signature validation uses HMAC-SHA256 with the shared secret configured
    via ``APP_CHECKR_WEBHOOK_SECRET``.  When the secret is not configured the
    request is accepted but a warning is logged (dev/local-only behaviour).
    """
    raw_body = await request.body()

    # ------------------------------------------------------------------
    # Signature validation
    # ------------------------------------------------------------------
    webhook_secret = get_settings().CHECKR_WEBHOOK_SECRET.get_secret_value()
    if webhook_secret:
        sig_header = request.headers.get(_CHECKR_SIG_HEADER, "")
        if not sig_header:
            logger.warning(
                "checkr_webhook_missing_signature",
                hint=f"Expected header: {_CHECKR_SIG_HEADER}",
            )
            raise HTTPException(status_code=401, detail="Missing webhook signature")

        if not _verify_checkr_signature(raw_body, sig_header, webhook_secret):
            logger.warning("checkr_webhook_invalid_signature")
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

        logger.info("checkr_webhook_signature_verified")
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "checkr_webhook_secret_not_configured_in_strict_env",
                env=env,
                hint="Set APP_CHECKR_WEBHOOK_SECRET — signature validation is mandatory in prod/staging",
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook signature verification not configured",
            )
        logger.warning(
            "checkr_webhook_no_secret_configured",
            hint="Set APP_CHECKR_WEBHOOK_SECRET to enable signature validation",
        )

    payload = json.loads(raw_body)

    event_type = payload.get("type")
    obj = payload.get("data", {}).get("object", {})

    if event_type == "report.completed":
        # report.completed is the top-level report — maps to background check
        report_id = obj.get("id")
        if not report_id:
            return {"status": "received"}

        result = await db.execute(
            select(Driver).where(Driver.checkr_report_id == report_id)
        )
        driver = result.scalar_one_or_none()
        if not driver:
            return {"status": "received"}  # idempotent

        check_result = obj.get("result", "")  # clear / consider / suspended
        driver.checkr_background_status = check_result
        driver.checkr_background_result = check_result
        await driver.save(db)

        # In-app notification for background check result
        from fleetmule_core.services.notification_service import (
            notify_screening_complete,
        )

        await notify_screening_complete(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            screening_type="Background Check",
            passed=check_result == "clear",
            db=db,
        )

        # SMS temporarily disabled — uncomment when ready to enable
        # from fleetmule_core.integrations.sms import get_sms_service
        # sms_service = get_sms_service()
        # if sms_service.is_configured() and driver.phone:
        #     sms_type = (
        #         "background_passed" if check_result == "clear" else "background_failed"
        #     )
        #     background_tasks.add_task(
        #         sms_service.send_hiring_sms,
        #         driver,
        #         sms_type,
        #         {
        #             "candidateName": f"{driver.first_name} {driver.last_name}",
        #         },
        #     )

    elif event_type == "motor_vehicle_report.completed":
        # MVR subreport completed — only update MVR fields
        parent_report_id = obj.get("report_id")
        if not parent_report_id:
            return {"status": "received"}

        result = await db.execute(
            select(Driver).where(Driver.checkr_report_id == parent_report_id)
        )
        driver = result.scalar_one_or_none()
        if not driver:
            return {"status": "received"}

        mvr_result = obj.get("result", "")
        driver.checkr_mvr_status = mvr_result
        driver.checkr_mvr_result = mvr_result
        await driver.save(db)

        # In-app notification for MVR result
        from fleetmule_core.services.notification_service import (
            notify_screening_complete,
        )

        await notify_screening_complete(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            screening_type="MVR",
            passed=mvr_result == "clear",
            db=db,
        )

        # SMS temporarily disabled — uncomment when ready to enable
        # from fleetmule_core.integrations.sms import get_sms_service
        # sms_service = get_sms_service()
        # if sms_service.is_configured() and driver.phone:
        #     sms_type = "mvr_passed" if mvr_result == "clear" else "mvr_failed"
        #     background_tasks.add_task(
        #         sms_service.send_hiring_sms,
        #         driver,
        #         sms_type,
        #         {
        #             "candidateName": f"{driver.first_name} {driver.last_name}",
        #         },
        #     )

    return {"status": "received"}


@router.post("/tazworks")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def tazworks_webhook(
    request: Request,
    db: AsyncSessionDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """
    Handle TazWorks MVR order status postback (data postback).

    TazWorks sends a JSON postback when an order status changes (configured
    in the TazWorks portal under client postback settings).

    Expected JSON payload:
        {
          "orderGuid": "3d3429e3-...",
          "orderStatus": "complete",    # or "new", "pending", "internal-error", etc.
          "reportUrl": "https://..."    # optional — link to the report
        }

    TazWorks orderStatus values:
        new, pending, app-pending, app-ready, pending review,
        complete, internal-error, canceled, client message,
        dispatched qc, draft, end-user, pre-pull, qa review, archived

    Configure postback URL in TazWorks portal:  <base_url>/api/v1/webhooks/tazworks
    """
    # ------------------------------------------------------------------
    # Shared-secret validation (defense-in-depth; IP allow-listing is
    # configured in the TazWorks portal).
    # ------------------------------------------------------------------
    webhook_secret = get_settings().tazworks.webhook_secret.get_secret_value()
    if webhook_secret:
        # Accept secret from ?secret= query param (simplest for TazWorks
        # postback URL config) or Authorization: Bearer <token> header.
        provided = request.query_params.get("secret", "")
        if not provided:
            auth_header = request.headers.get("authorization", "")
            if auth_header.lower().startswith("bearer "):
                provided = auth_header[7:]
        if not hmac.compare_digest(provided.encode(), webhook_secret.encode()):
            logger.warning("tazworks_webhook_invalid_secret")
            raise HTTPException(status_code=401, detail="Invalid webhook secret")
        logger.info("tazworks_webhook_secret_verified")
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "tazworks_webhook_secret_not_configured_in_strict_env",
                env=env,
                hint="Set APP_TAZWORKS__WEBHOOK_SECRET — postback verification is mandatory in prod/staging",
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook signature verification not configured",
            )
        logger.warning(
            "tazworks_webhook_no_secret_configured",
            hint="Set APP_TAZWORKS__WEBHOOK_SECRET to enable postback verification",
        )

    payload = await request.json()
    logger.info("tazworks_webhook_received", payload=payload)

    # Support both flat postback format {"orderGuid", "orderStatus", "reportUrl"}
    # and nested format {"orderDetail": {"status", "reportUrl"}, ...}
    order_detail = payload.get("orderDetail") or {}

    order_guid: str = (
        payload.get("orderGuid") or order_detail.get("orderGuid") or ""
    ).strip()
    if not order_guid:
        return {"status": "received"}

    raw_status: str = (
        (payload.get("orderStatus") or order_detail.get("status") or "").strip().lower()
    )
    report_url: str | None = (
        payload.get("reportUrl") or order_detail.get("reportUrl") or None
    )

    # Normalize TazWorks orderStatus → our standard values
    # "complete" is terminal — everything else is still in-flight or errored
    STATUS_MAP: dict[str, str] = {
        "new": "pending",
        "pending": "pending",
        "app-pending": "pending",
        "app-ready": "pending",
        "dispatched qc": "pending",
        "draft": "pending",
        "end-user": "pending",
        "pre-pull": "pending",
        "pending review": "pending",
        "qa review": "pending",
        "client message": "pending",
        "archived": "pending",
        "complete": "clear",
        "internal-error": "error",
        "canceled": "cancelled",
    }
    normalized_status = STATUS_MAP.get(raw_status, "pending")
    is_complete = raw_status == "complete"

    result = await db.execute(select(Driver).where(Driver.mvr_order_id == order_guid))
    driver = result.scalar_one_or_none()
    if not driver:
        return {"status": "received"}  # idempotent — unknown order GUID

    driver.mvr_status = normalized_status
    # Derive mvr_result from normalized status
    if normalized_status == "clear":
        driver.mvr_result = "pass"
    elif normalized_status in ("error", "cancelled"):
        driver.mvr_result = None
    elif normalized_status != "pending":
        driver.mvr_result = "review"
    if report_url:
        driver.mvr_report_url = report_url
    if is_complete:
        driver.mvr_completed_at = datetime.now(UTC)
    await driver.save(db)

    if is_complete:
        # Attempt to fetch + attach the MVR PDF report. Non-fatal on failure.
        # Guard against re-delivery: skip if a document is already attached.
        if not driver.mvr_report_document_id:
            try:
                from fleetmule_core.services.mvr_service import get_mvr_service
                from fleetmule_core.services.screening_report_service import (
                    attach_screening_report,
                )

                mvr_service = get_mvr_service()
                pdf_bytes = await mvr_service.get_order_report_pdf(order_guid)
                if pdf_bytes:
                    filename = f"MVR_{driver.last_name}_{order_guid}.pdf"
                    _, doc_id = await attach_screening_report(
                        db,
                        driver,
                        pdf_bytes,
                        document_type="MVR Report",
                        filename=filename,
                        uploaded_by_id=None,  # webhook-initiated, no user actor
                    )
                    driver.mvr_report_document_id = doc_id
                    await driver.save(db)
            except Exception as exc:
                logger.error(
                    "mvr_pdf_attach_failed",
                    driver_id=driver.id,
                    order_guid=order_guid,
                    error=str(exc),
                )

        passed = normalized_status == "clear"

        # In-app notification
        from fleetmule_core.services.notification_service import (
            notify_screening_complete,
        )

        await notify_screening_complete(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            screening_type="MVR",
            passed=passed,
            db=db,
        )

        # SMS temporarily disabled — uncomment when ready to enable
        # from fleetmule_core.integrations.sms import get_sms_service
        # sms_service = get_sms_service()
        # if sms_service.is_configured() and driver.phone:
        #     sms_type = "mvr_passed" if passed else "mvr_failed"
        #     background_tasks.add_task(
        #         sms_service.send_hiring_sms,
        #         driver,
        #         sms_type,
        #         {"candidateName": f"{driver.first_name} {driver.last_name}"},
        #     )

    return {"status": "received"}


@router.post("/resend")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def resend_webhook(
    request: Request,
    db: AsyncSessionDep,
) -> Any:
    """Handle Resend email webhooks.

    Resend signs webhooks using the Svix protocol.  The signing secret is
    configured via ``APP_RESEND__WEBHOOK_SECRET`` (format: ``whsec_<b64>``).
    When the secret is not set, signature verification is skipped with a
    warning (dev/local-only behaviour).
    """
    raw_body = await request.body()

    # ------------------------------------------------------------------
    # Svix signature validation (Resend uses Svix for webhook delivery)
    # ------------------------------------------------------------------
    webhook_secret = get_settings().resend.webhook_secret.get_secret_value()
    if webhook_secret:
        svix_id = request.headers.get("svix-id", "")
        svix_timestamp = request.headers.get("svix-timestamp", "")
        svix_signature = request.headers.get("svix-signature", "")

        if not (svix_id and svix_timestamp and svix_signature):
            logger.warning(
                "resend_webhook_missing_svix_headers",
                hint="Expected svix-id, svix-timestamp, svix-signature",
            )
            raise HTTPException(
                status_code=401, detail="Missing webhook signature headers"
            )

        if not _verify_svix_signature(
            raw_body,
            svix_id=svix_id,
            svix_timestamp=svix_timestamp,
            svix_signature=svix_signature,
            secret=webhook_secret,
        ):
            logger.warning("resend_webhook_invalid_signature")
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

        logger.info("resend_webhook_signature_verified")
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "resend_webhook_secret_not_configured_in_strict_env",
                env=env,
                hint="Set APP_RESEND__WEBHOOK_SECRET — signature validation is mandatory in prod/staging",
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook signature verification not configured",
            )
        logger.warning(
            "resend_webhook_no_secret_configured",
            hint="Set APP_RESEND__WEBHOOK_SECRET to enable signature validation",
        )

    payload = json.loads(raw_body)
    event_type = payload.get("type")
    logger.info("resend_webhook_received", event_type=event_type)

    return {"status": "received"}


@router.post("/agentphone/sms")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT_SMS)
async def agentphone_sms_webhook(
    request: Request,
) -> Any:
    """Handle AgentPhone inbound SMS webhooks.

    AgentPhone sends a POST request with an HMAC SHA-256 signature in the
    ``x-webhook-signature`` header (format: ``sha256=<hex>``) when an inbound
    message is received.

    Expected JSON payload (``agent.message`` event)::

        {
          "event": "agent.message",
          "agent_id": "...",
          "conversation_id": "...",
          "from": "+15551234567",
          "body": "Hello"
        }

    The webhook secret is sourced from the AgentPhone service instance
    (auto-discovered via SDK registration when ``webhook_url`` is configured)
    with a fallback to ``APP_AGENTPHONE_SMS__WEBHOOK_SECRET`` for manual setup.

    Configure webhook URL via ``APP_AGENTPHONE_SMS__WEBHOOK_URL`` (auto-registers
    on startup) or manually in the AgentPhone dashboard::

        <base_url>/api/v1/webhooks/agentphone/sms
    """
    # Prefer the auto-discovered secret from the service instance (populated by
    # _ensure_webhook() at startup); fall back to the static config value for
    # manual/legacy setups.
    from fleetmule_core.integrations.sms import get_agentphone_sms_service

    svc = get_agentphone_sms_service()
    webhook_secret = svc.webhook_secret
    if not webhook_secret:
        webhook_secret = get_settings().agentphone_sms.webhook_secret.get_secret_value()

    raw_body = await request.body()

    if webhook_secret:
        try:
            from agentphone import WebhookVerificationError, verify_webhook
        except ImportError as exc:
            logger.warning("agentphone_sdk_not_installed_for_webhook_verification")
            raise HTTPException(
                status_code=500, detail="AgentPhone SDK not installed"
            ) from exc

        signature = request.headers.get("x-webhook-signature", "")
        try:
            verify_webhook(raw_body, signature, webhook_secret)
        except WebhookVerificationError as exc:
            logger.warning("agentphone_sms_webhook_invalid_signature")
            raise HTTPException(
                status_code=403, detail="Invalid webhook signature"
            ) from exc
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "agentphone_sms_webhook_secret_not_configured_in_strict_env",
                env=env,
                hint="Set APP_AGENTPHONE_SMS__WEBHOOK_SECRET or APP_AGENTPHONE_SMS__WEBHOOK_URL — signature validation is mandatory in prod/staging",
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook signature verification not configured",
            )
        logger.warning(
            "agentphone_sms_webhook_no_secret",
            hint="Set APP_AGENTPHONE_SMS__WEBHOOK_SECRET or APP_AGENTPHONE_SMS__WEBHOOK_URL to auto-register",
        )

    payload = json.loads(raw_body)

    event = payload.get("event", "")
    from_number = payload.get("from", "")
    body_preview = (payload.get("body") or "")[:80]
    agent_id = payload.get("agent_id", "")
    conversation_id = payload.get("conversation_id", "")

    logger.info(
        "agentphone_sms_inbound",
        sms_event=event,
        from_number=from_number,
        body_preview=body_preview,
        agent_id=agent_id,
        conversation_id=conversation_id,
    )

    return {"status": "received"}
