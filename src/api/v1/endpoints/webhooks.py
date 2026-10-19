from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

import structlog
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fleetmule_core.constants.required_documents import MVR_REPORT_DOC_TYPE
from fleetmule_core.integrations.stripe import StripeNotConfigured, get_stripe_service
from fleetmule_core.models.driver import Driver
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.api.v1.endpoints.auth import limiter
from src.services import subscription_webhook
from src.settings import get_settings
from src.utils import webhook_replay
from src.utils.secret_compare import secrets_equal
from src.utils.svix_sig import verify_svix_signature
from src.utils.webhook_body import as_dict, json_object

if TYPE_CHECKING:
    from fleetmule_core.integrations.accusource.client import AccuSourceClient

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
    return secrets_equal(received, expected)


@router.post("/checkr")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def checkr_webhook(
    request: Request,
    db: AsyncSessionDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Handle Checkr webhooks.

    Signature validation uses HMAC-SHA256 with the shared secret configured
    via ``CHECKR_WEBHOOK_SECRET``.  When the secret is not configured the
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
            hint="Set CHECKR_WEBHOOK_SECRET to enable signature validation",
        )

    payload = json_object(raw_body)

    event_type = payload.get("type")
    obj = as_dict(as_dict(payload.get("data")).get("object"))

    # Checkr signs no timestamp, so a captured delivery stays valid for good;
    # each repeat re-sent the notification and re-ran the paid AI review.
    claim_key = webhook_replay.delivery_key("checkr", raw_body, payload.get("id"))
    if not await webhook_replay.claim(claim_key):
        logger.info("checkr_webhook_repeat_delivery", event_type=event_type)
        return {"status": "received"}

    try:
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

            # Enqueue AI review + notification for MVR result
            from src.workers.tasks.screening_ai_review import run_screening_ai_review

            run_screening_ai_review.delay(
                driver_id=driver.id,
                screening_type="mvr",
                send_notification=True,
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
    except BaseException:
        # Not processed: Checkr's retry of this delivery has to run.
        await webhook_replay.release(claim_key)
        raise

    return {"status": "received"}


# Regex to extract the order GUID from TazWorks resourcePath.
# Matches the UUID-like segment immediately after "/orders/".
# Path formats:
#   order.completed / order.canceled:
#       /clients/{clientGuid}/orders/{orderGuid}
#   order.search.completed:
#       /clients/{clientGuid}/orders/{orderGuid}/searches/{searchGuid}
_TAZWORKS_ORDER_GUID_RE = re.compile(
    r"/orders/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)

# Normalize TazWorks orderDetail.status → our standard values.
# "complete" is terminal — everything else is still in-flight or errored.
_TAZWORKS_STATUS_MAP: dict[str, str] = {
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


async def _process_tazworks_order_completed(
    order_guid: str,
    event_timestamp: int | None,
) -> None:
    """Background task: fetch real order status from TazWorks API, update driver, attach PDF.

    Called for ``order.completed`` and ``order.canceled`` events. All I/O is
    done here so the webhook handler can return 200 immediately and satisfy
    TazWorks' 5-second response window.

    A fresh DB session is opened here because the request-scoped session is
    already closed by the time the background task runs.
    """
    from fleetmule_core.db.session import async_session_factory
    from fleetmule_core.services.mvr_service import get_mvr_service
    from fleetmule_core.services.screening_report_service import attach_screening_report

    async with async_session_factory() as db:
        result = await db.execute(
            select(Driver).where(Driver.mvr_order_id == order_guid)
        )
        driver = result.scalar_one_or_none()
        if not driver:
            logger.warning(
                "tazworks_bg_driver_not_found",
                order_guid=order_guid,
            )
            return

        # Duplicate / out-of-order guard: if mvr_completed_at is already set and the
        # incoming event's timestamp is older, skip — the order was already processed.
        if driver.mvr_completed_at is not None and event_timestamp is not None:
            completed_ts = int(driver.mvr_completed_at.timestamp())
            if event_timestamp < completed_ts:
                logger.info(
                    "tazworks_bg_stale_event_skipped",
                    driver_id=driver.id,
                    order_guid=order_guid,
                    event_ts=event_timestamp,
                    completed_ts=completed_ts,
                )
                return

        # AccuSource is carrier-scoped and raises from get_mvr_service.
        # This handler is TazWorks-only (lookup is by TazWorks order GUID).
        provider = (driver.mvr_provider or "").strip().lower()
        if provider == "accusource":
            logger.warning(
                "tazworks_bg_skipped_accusource_provider",
                driver_id=driver.id,
                order_guid=order_guid,
                provider=provider,
            )
            return

        mvr_service = get_mvr_service(driver.mvr_provider)
        try:
            status_response = await mvr_service.get_order_status(order_guid)
        except Exception as exc:
            logger.error(
                "tazworks_bg_get_order_status_failed",
                order_guid=order_guid,
                error=str(exc),
            )
            return

        order_detail = status_response.get("orderDetail") or {}
        raw_status: str = (order_detail.get("status") or "").strip().lower()
        report_url: str | None = order_detail.get("reportUrl") or None

        normalized_status = _TAZWORKS_STATUS_MAP.get(raw_status, "pending")
        is_terminal = normalized_status in ("clear", "cancelled", "error")

        driver.mvr_status = normalized_status
        if normalized_status == "clear":
            driver.mvr_result = "pass"
        elif normalized_status in ("error", "cancelled"):
            driver.mvr_result = None
        elif normalized_status != "pending":
            driver.mvr_result = "review"
        if report_url:
            driver.mvr_report_url = report_url
        if is_terminal:
            driver.mvr_completed_at = datetime.now(UTC)
        await driver.save(db)

        # Credit back the MVR charge when the order failed. The debit was taken
        # at placement time (status "pending"), so an error/cancelled terminal
        # status means the owner paid for nothing — refund it. Idempotent, so a
        # webhook re-delivery (or a concurrent manual poll) never double-refunds.
        if normalized_status in ("error", "cancelled"):
            from fleetmule_core.models.billing import LedgerEntryType
            from fleetmule_core.services.billing import balance_service

            try:
                await balance_service.refund_screening(
                    db,
                    entry_type=LedgerEntryType.mvr,
                    reference=order_guid,
                    description=f"MVR {normalized_status} — automatic refund",
                )
            except Exception:
                logger.warning(
                    "mvr_refund_failed",
                    driver_id=driver.id,
                    order_guid=order_guid,
                    exc_info=True,
                )

        if normalized_status == "clear":
            # Attempt to fetch + attach the MVR PDF report. Non-fatal on failure.
            # Guard against re-delivery: skip if a document is already attached.
            if not driver.mvr_report_document_id:
                try:
                    pdf_bytes = await mvr_service.get_order_report_pdf(order_guid)
                    if pdf_bytes:
                        filename = f"MVR_{driver.last_name}_{order_guid}.pdf"
                        _, doc_id = await attach_screening_report(
                            db,
                            driver,
                            pdf_bytes,
                            document_type=MVR_REPORT_DOC_TYPE,
                            filename=filename,
                            uploaded_by_id=None,  # webhook-initiated, no user actor
                        )
                        driver.mvr_report_document_id = doc_id
                        await driver.save(db)
                except Exception as exc:
                    logger.error(
                        "tazworks_bg_pdf_attach_failed",
                        driver_id=driver.id,
                        order_guid=order_guid,
                        error=str(exc),
                    )

        # Only enqueue AI review + notification for actionable results;
        # skip cancelled/error orders to avoid misleading summaries.
        if normalized_status in ("clear", "review", "not-found"):
            from src.workers.tasks.screening_ai_review import run_screening_ai_review

            run_screening_ai_review.delay(
                driver_id=driver.id,
                screening_type="mvr",
                send_notification=True,
                document_id=driver.mvr_report_document_id,
            )
        elif normalized_status in ("cancelled", "error"):
            from fleetmule_core.services.notification_service import (
                notify_screening_complete,
            )

            await notify_screening_complete(
                client_id=driver.client_id,
                candidate_id=driver.id,
                candidate_name=f"{driver.first_name} {driver.last_name}",
                screening_type="MVR",
                passed=False,
                db=db,
            )
            # The honest event, alongside the notification (which keeps its
            # wording for now): the order failed, no result is coming. Keyed on
            # the provider's order id so a redelivered webhook is one event.
            from src.services.order_failure_events import record_order_failed

            await record_order_failed(
                db,
                driver,
                screening_type="mvr",
                reason_code=(
                    "cancelled"
                    if normalized_status == "cancelled"
                    else "provider_error"
                ),
                provider=driver.mvr_provider or "tazworks",
                order_ref=order_guid,
            )

        # Insurance auto-send + stage auto-advance are pipeline decisions, so
        # they only fire while this result is still the live hiring signal. A
        # human who already completed the MVR step by hand (e.g. ran it in
        # Samba) or already moved the candidate takes precedence over a late
        # or unsolicited callback; the report above is ingested either way.
        if normalized_status in ("clear", "review"):
            from fleetmule_core.services import hiring_service

            try:
                fire_pipeline_effects = (
                    await hiring_service.should_auto_advance_after_mvr_completion(
                        db, candidate=driver
                    )
                )
            except Exception:
                # Fail closed: never move a candidate on an unverifiable state.
                logger.warning(
                    "mvr_completion_gate_failed",
                    driver_id=driver.id,
                    order_guid=order_guid,
                    exc_info=True,
                )
                fire_pipeline_effects = False

            if fire_pipeline_effects:
                try:
                    await hiring_service.maybe_auto_send_insurance_notification(
                        db,
                        candidate=driver,
                        trigger_step="mvr",
                    )
                except Exception:
                    logger.warning(
                        "insurance_auto_send_failed_after_mvr",
                        driver_id=driver.id,
                        exc_info=True,
                    )

                try:
                    await hiring_service.maybe_auto_advance(
                        db,
                        candidate=driver,
                        trigger_step="mvr",
                    )
                except Exception:
                    logger.warning(
                        "auto_advance_failed_after_mvr",
                        driver_id=driver.id,
                        exc_info=True,
                    )

        # Opportunistic composite score recompute after MVR result
        try:
            from src.workers.tasks.driver_scoring_sync import recompute_driver_score

            recompute_driver_score.delay(driver.id)
        except Exception:
            logger.warning(
                "composite_score_recompute_dispatch_failed_after_mvr",
                driver_id=driver.id,
                exc_info=True,
            )

        logger.info(
            "tazworks_bg_order_processed",
            driver_id=driver.id,
            order_guid=order_guid,
            normalized_status=normalized_status,
        )


@router.post("/tazworks")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def tazworks_webhook(
    request: Request,
    db: AsyncSessionDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Handle TazWorks Advanced API event-notification webhooks.

    TazWorks sends a JSON notification when an order or search changes state.
    The payload is a *notification only* — it does NOT contain order results.
    We must call the TazWorks API to fetch the actual status after receipt.

    Expected JSON payload::

        {
          "version": 1,
          "resourceGuid": "<search-or-order-guid>",
          "event": "order.completed",
          "resourcePath": "/clients/{clientGuid}/orders/{orderGuid}",
          "timestamp": 1580153480,
          "baseClientGuid": "<clientGuid>",
          "instanceGuid": "<instanceGuid>"
        }

    Events handled:
      - ``order.completed``        — terminal; triggers full status fetch + PDF attach
      - ``order.canceled``         — terminal; triggers status fetch (sets cancelled)
      - ``order.search.completed`` — partial; logged only, no further processing
      - any other event            — logged and acknowledged

    TazWorks retries if we don't respond 2XX within 5 seconds, so we return
    200 immediately and do all heavy work in a ``BackgroundTasks`` callback.

    Auth: ``Authorization: <token>`` header (raw token, no "Bearer " prefix) or
    ``?secret=`` query param (for postback URL embedding).

    Configure notification URL in TazWorks portal:
        <base_url>/api/v1/webhooks/tazworks[?secret=<token>]
    """
    # ------------------------------------------------------------------
    # Shared-secret validation (defense-in-depth; IP allow-listing is
    # configured in the TazWorks portal).
    # ------------------------------------------------------------------
    webhook_secret = get_settings().tazworks.webhook_secret.get_secret_value()
    if webhook_secret:
        # Primary: Authorization: <raw-token>  (TazWorks sends no "Bearer " prefix)
        # Fallback: ?secret= query param (convenient for postback URL embedding)
        provided = request.headers.get("authorization", "").strip()
        if not provided:
            provided = request.query_params.get("secret", "")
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

    raw_body = await request.body()
    payload = json_object(raw_body)

    tw_event: str = str(payload.get("event") or "")
    resource_guid: str = str(payload.get("resourceGuid") or "")
    resource_path: str = str(payload.get("resourcePath") or "")
    # Compared against stored instants in the background task, where anything
    # but an int raised; a value that is not one is treated as absent.
    raw_timestamp = payload.get("timestamp")
    event_timestamp: int | None = (
        raw_timestamp
        if isinstance(raw_timestamp, int) and not isinstance(raw_timestamp, bool)
        else None
    )

    logger.info(
        "tazworks_webhook_received",
        tw_event=tw_event,
        resource_guid=resource_guid,
        resource_path=resource_path,
        timestamp=event_timestamp,
    )

    if tw_event == "order.search.completed":
        # Individual search completed — useful for progress tracking but not terminal.
        # Log it and return 200; we only act on the full order completion.
        logger.info(
            "tazworks_webhook_search_completed_ignored",
            resource_guid=resource_guid,
            resource_path=resource_path,
        )
        return {"status": "received"}

    if tw_event not in ("order.completed", "order.canceled"):
        # Unknown / future event type — acknowledge and move on.
        logger.info(
            "tazworks_webhook_unknown_event_ignored",
            tw_event=tw_event,
            resource_guid=resource_guid,
        )
        return {"status": "received"}

    # Extract the order GUID from resourcePath.
    # Path format: /clients/{clientGuid}/orders/{orderGuid}[/searches/{searchGuid}]
    match = _TAZWORKS_ORDER_GUID_RE.search(resource_path)
    if not match:
        logger.warning(
            "tazworks_webhook_no_order_guid_in_path",
            tw_event=tw_event,
            resource_path=resource_path,
        )
        return {"status": "received"}

    order_guid = match.group(1)

    # A retry or replay of a delivery already handed off re-ran the refund,
    # the AI review and the notifications; acknowledge it and stop.
    if not await webhook_replay.claim(
        webhook_replay.delivery_key("tazworks", raw_body)
    ):
        logger.info("tazworks_webhook_repeat_delivery", order_guid=order_guid)
        return {"status": "received"}

    # Return 200 immediately — TazWorks will retry if we take > 5 seconds.
    # All heavy processing (API calls, DB writes, PDF fetch, notifications)
    # happens inside the background task using a fresh DB session.
    background_tasks.add_task(
        _process_tazworks_order_completed,
        order_guid,
        event_timestamp,
    )

    return {"status": "received"}


# ---------------------------------------------------------------------------
# AccuSource SourceDirect API V2 webhooks
# ---------------------------------------------------------------------------

# Profile-level status strings (account-configurable). Map only to
# non-terminal / process-complete states — never to adjudicated pass.
_ACCUSOURCE_MVR_STATUS_MAP: dict[str, str] = {
    "pre-screen": "pending",
    "prescreen": "pending",
    "in progress": "pending",
    "in-progress": "pending",
    # Doc: "Completed"/"complete" = processing finished, not "clean record"
    "completed": "report_ready",
    "complete": "report_ready",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "error": "error",
}

_SERVICE_COMPLETE_STATUSES = frozenset({"completed", "complete"})
_MVR_TERMINAL_ADJUDICATED = frozenset({"clear", "consider", "error", "cancelled"})
_DRUG_PRE_RESULT = frozenset({None, "scheduled", "pending"})
# Must match DrugTestStatus / PG enum drugteststatus (no cancelled).
_DRUG_LOOKUP_STATUSES = [
    "scheduled",
    "pending",
    "results_ready",
    "passed",
    "failed",
]
# Profile-status phrases that mean collection is underway (not yet results).
_DRUG_SCHEDULED_STATUS_HINTS = (
    "schedul",
    "collection",
    "at lab",
    "specimen",
    "waiting for donor",
    "donor scheduled",
)


def _is_service_complete(status: str) -> bool:
    return status.strip().lower() in _SERVICE_COMPLETE_STATUSES


def _drug_profile_status_implies_scheduled(raw: str) -> bool:
    text = raw.strip().lower()
    return any(hint in text for hint in _DRUG_SCHEDULED_STATUS_HINTS)


# Lifecycle-text keys seen across AccuSource profile/order payloads (same
# family ``AccuSourceClient.normalize_mvr_status`` reads).
_ACCUSOURCE_STATUS_TEXT_KEYS = (
    "status",
    "profile_status",
    "profileStatus",
    "order_status",
    "orderStatus",
)


def _accusource_status_text(payload: dict) -> str:
    """Return the lifecycle status text of a profile/order status webhook.

    Only plain, non-numeric strings count: statusId is sometimes the
    lifecycle string itself ("in progress"), sometimes a numeric id. A
    generic ``status`` of ok/success/error is an envelope value, not a
    lifecycle one (same rule as ``normalize_mvr_status``).
    """
    for key in (*_ACCUSOURCE_STATUS_TEXT_KEYS, "statusId", "status_id"):
        val = payload.get(key)
        if not isinstance(val, str):
            continue
        text = val.strip()
        if not text or text.isdigit():
            continue
        if key == "status" and text.lower() in ("ok", "success", "error"):
            continue
        return text
    return ""


async def _resolve_service_channel(payload: dict, client=None) -> str | None:
    """Map AccuSource service_id/service_name → 'mvr' | 'drug' | None.

    When *client* is provided, use the platform AccuSource client's service
    catalog to match numeric service ids.
    """
    from fleetmule_core.integrations.accusource.client import AccuSourceClient

    sid_raw = payload.get("service_id")
    name = str(payload.get("service_name") or "").strip()

    ids: dict = {}
    if client is not None:
        try:
            ids = await client.get_service_ids()
        except Exception:
            ids = {}

    try:
        sid = int(sid_raw) if sid_raw is not None else None
    except (TypeError, ValueError):
        sid = None

    if sid is not None:
        if ids.get("mvr") == sid:
            return "mvr"
        if ids.get("drug_screen") == sid:
            return "drug"

    fake = {"type": "", "service": name}
    if name and AccuSourceClient._is_mvr_service(fake):
        return "mvr"
    if name and AccuSourceClient._is_drug_service(fake):
        return "drug"
    return None


async def _find_drivers_by_accusource_profile(
    db, profile_id: str, client_id_hint: str | None = None
) -> list[tuple[Driver, str]]:
    """Return list of (driver, channel) for a profile_id — tenant-safe.

    AccuSource ``profile_id`` values are small sequential integers scoped
    *per AccuSource account* (per-carrier OAuth). Never fan out and mutate
    more than one driver per channel:

      - MVR lookups are scoped to ``Driver.mvr_provider == "accusource"``.
      - Drug lookups are scoped to ``drug_test_notes.provider == "accusource"``.
      - When the webhook payload carries a client_id hint (AccuSource
        ``clientId`` == our ``driver.id``, set when we create the profile —
        see ``mvr_service/accusource_provider.py`` and
        ``drug_test_service/accusource_provider.py``), it is applied
        authoritatively at the query level.
      - If, after scoping, a channel still resolves to more than one driver
        (e.g. colliding profile_id with no usable hint), that channel is
        treated as ambiguous: it is logged and excluded from the returned
        matches — never mutated.
      - If the remaining matches span more than one ``client_id`` and there
        is no usable client_id hint, the whole set is treated as ambiguous
        (cross-channel collisions are realistic now that each carrier has
        its own AccuSource account and profile ids restart from small
        integers).
    """
    pid = str(profile_id)

    hinted_driver_id: int | None = None
    if client_id_hint is not None and client_id_hint.isdigit():
        hinted_driver_id = int(client_id_hint)

    mvr_query = select(Driver).where(
        Driver.mvr_order_id == pid,
        Driver.mvr_provider == "accusource",
    )
    if hinted_driver_id is not None:
        mvr_query = mvr_query.where(Driver.id == hinted_driver_id)
    mvr_result = await db.execute(mvr_query)
    mvr_drivers = list(mvr_result.scalars().all())

    drug_query = select(Driver).where(
        Driver.drug_test_status.in_(_DRUG_LOOKUP_STATUSES)
    )
    if hinted_driver_id is not None:
        drug_query = drug_query.where(Driver.id == hinted_driver_id)
    drug_result = await db.execute(drug_query)
    drug_drivers = [
        candidate
        for candidate in drug_result.scalars().all()
        if str((candidate.drug_test_notes or {}).get("profile_id") or "") == pid
        and str((candidate.drug_test_notes or {}).get("provider") or "").strip().lower()
        == "accusource"
    ]

    matches: list[tuple[Driver, str]] = []

    if len(mvr_drivers) > 1:
        logger.warning(
            "accusource_webhook_ambiguous_profile",
            profile_id=pid,
            channel="mvr",
            match_count=len(mvr_drivers),
            client_ids=sorted({d.client_id for d in mvr_drivers}),
            client_id_hint=client_id_hint,
        )
    elif mvr_drivers:
        matches.append((mvr_drivers[0], "mvr"))

    if len(drug_drivers) > 1:
        logger.warning(
            "accusource_webhook_ambiguous_profile",
            profile_id=pid,
            channel="drug",
            match_count=len(drug_drivers),
            client_ids=sorted({d.client_id for d in drug_drivers}),
            client_id_hint=client_id_hint,
        )
    elif drug_drivers:
        matches.append((drug_drivers[0], "drug"))

    if matches and hinted_driver_id is None:
        client_ids = {d.client_id for d, _ in matches}
        if len(client_ids) > 1:
            logger.warning(
                "accusource_webhook_ambiguous_profile",
                profile_id=pid,
                channel="cross_tenant",
                match_count=len(matches),
                client_ids=sorted(client_ids),
                client_id_hint=client_id_hint,
            )
            return []

    return matches


async def _attach_mvr_pdf(db, driver, client, pid: str, report_url: str | None) -> None:
    from fleetmule_core.constants.required_documents import MVR_REPORT_DOC_TYPE
    from fleetmule_core.services.screening_report_service import attach_screening_report

    if driver.mvr_report_document_id:
        return

    pdf_bytes = None
    if report_url:
        pdf_bytes = await client.download_report_url(str(report_url))
    if not pdf_bytes:
        # Use the carrier-scoped client — never the AccuSource MVR singleton.
        pdf_bytes = await client.get_report_pdf(pid)
    if not pdf_bytes:
        return

    try:
        _, doc_id = await attach_screening_report(
            db,
            driver,
            pdf_bytes,
            document_type=MVR_REPORT_DOC_TYPE,
            filename=f"MVR_{driver.last_name}_{pid}.pdf",
            uploaded_by_id=None,
        )
        driver.mvr_report_document_id = doc_id
        await driver.save(db)
    except Exception as exc:
        logger.error(
            "accusource_mvr_pdf_attach_failed",
            driver_id=driver.id,
            error=str(exc),
        )


def _dispatch_mvr_ai_review(driver) -> None:
    """Enqueue adjudication. AI sets mvr_result; do not set pass here."""
    try:
        from src.workers.tasks.screening_ai_review import run_screening_ai_review

        run_screening_ai_review.delay(
            driver_id=driver.id,
            screening_type="mvr",
            send_notification=True,
            document_id=driver.mvr_report_document_id,
        )
    except Exception:
        logger.warning(
            "accusource_mvr_ai_review_dispatch_failed",
            driver_id=driver.id,
            exc_info=True,
        )


async def _mark_mvr_report_ready(driver, report_url: str | None) -> None:
    """Processing finished. Do not set mvr_result or clear."""
    if driver.mvr_status not in _MVR_TERMINAL_ADJUDICATED:
        driver.mvr_status = "report_ready"
    driver.mvr_completed_at = datetime.now(UTC)
    if report_url:
        driver.mvr_report_url = str(report_url)


async def _process_accusource_webhook(
    event_type: str,
    payload: dict,
) -> None:
    """Background task: apply AccuSource webhook to driver MVR / drug fields.

    Status semantics (SourceDirect API V2):
      - service_status_change + Completed → service finished (no report URL
        in payload). MVR → mvr_status=report_ready; drug stores status only
        until drug_report_ready.
      - final_report_ready → report_ready + PDF URL + attach + AI (MVR); for a
        drug-only profile, a backstop for a missed drug_report_ready
      - drug_report_ready → every drug order is Completed *or Cancelled*:
        ``accusource_drug_tracking.reconcile`` reads which before moving the
        record (results_ready + PDF, or a cancelled outcome)
      - profile_status_change stores AccuSource status; may advance a drug
        test to ``scheduled`` when the status text implies collection is
        underway. Ignored once a drug test has results or an MVR is
        report_ready.
      - order_status_change: per-order status. MVR as profile_status_change;
        drug orders are tracked one by one, and an all-cancelled set ends
        the test at once.
      - drug_order_updates (no ``type`` field): the drug vendor's
        registration / collection / lab / MRO events, for the timeline.
      - Adjudication (AI / manual) sets clear|consider / passed|failed

    AccuSource OAuth is per-carrier. PDF fetches use that carrier's vault
    credentials.
    """
    from fleetmule_core.db.session import async_session_factory
    from fleetmule_core.integrations.accusource import (
        AccuSourceCredentialsError,
        build_accusource_client,
    )

    from src.services import accusource_drug_tracking as drug_tracking

    # drug_order_updates spells these profileID / clientId.
    profile_id = drug_tracking.webhook_profile_id(payload)
    if profile_id is None:
        logger.warning(
            "accusource_webhook_missing_profile_id",
            event_type=event_type,
            payload_keys=sorted(payload.keys()),
        )
        return

    pid = str(profile_id)
    client_id_hint = str(drug_tracking.webhook_client_id(payload) or "").strip() or None

    async with async_session_factory() as db:
        matches = await _find_drivers_by_accusource_profile(
            db, pid, client_id_hint=client_id_hint
        )

        if not matches:
            logger.warning(
                "accusource_webhook_driver_not_found",
                profile_id=pid,
                event_type=event_type,
            )
            return

        clients_by_carrier: dict[int, AccuSourceClient] = {}

        async def _client_for(driver):
            carrier_id = driver.client_id
            if carrier_id not in clients_by_carrier:
                clients_by_carrier[carrier_id] = await build_accusource_client(
                    db, carrier_id
                )
            return clients_by_carrier[carrier_id]

        channel_client = None
        try:
            channel_client = await _client_for(matches[0][0])
        except AccuSourceCredentialsError as exc:
            logger.warning(
                "accusource_webhook_credentials_missing",
                profile_id=pid,
                client_id=matches[0][0].client_id,
                error=str(exc),
            )

        service_channel = await _resolve_service_channel(payload, client=channel_client)
        now = datetime.now(UTC)

        async def _drug_client(driver):
            try:
                return await _client_for(driver)
            except AccuSourceCredentialsError as exc:
                logger.warning(
                    "accusource_webhook_pdf_skipped_no_creds",
                    driver_id=driver.id,
                    client_id=driver.client_id,
                    error=str(exc),
                )
                return None

        async def _reconcile_drug(driver, *, source, report_url=None):
            as_client = await _drug_client(driver)
            live = None
            if as_client is not None:
                live = await drug_tracking.fetch_drug_orders(as_client, pid)
            await drug_tracking.reconcile(
                db,
                driver,
                as_client,
                source=source,
                live=live,
                report_url=report_url,
            )

        drug_matches = [d for d, ch in matches if ch == "drug"]

        if event_type == "drug_order_updates":
            # The drug vendor's own events, passed through by AccuSource.
            logger.info(
                "accusource_drug_vendor_update",
                profile_id=pid,
                code=payload.get("code"),
                short=payload.get("short"),
                match_count=len(drug_matches),
            )
            for driver in drug_matches:
                if driver.drug_test_status not in _DRUG_PRE_RESULT:
                    continue
                notes, milestone = drug_tracking.record_vendor_update(
                    dict(driver.drug_test_notes or {}), payload, received_at=now
                )
                driver.drug_test_notes = notes
                if driver.drug_test_status == "pending" and milestone is not None:
                    # A site, a collection, a lab: the test is under way.
                    driver.drug_test_status = "scheduled"
                await driver.save(db)
            return

        if event_type == "order_status_change" and drug_matches:
            state = drug_tracking.normalize_order_state(
                payload.get("status_id", payload.get("statusId")),
                payload.get("status"),
            )
            raw = _accusource_status_text(payload)
            logger.info(
                "accusource_webhook_status",
                event_type=event_type,
                profile_id=pid,
                order_id=payload.get("order_id"),
                accusource_status=raw,
                order_state=state,
                status_id=payload.get("status_id") or payload.get("statusId"),
                payload_keys=sorted(payload.keys()),
            )
            for driver in drug_matches:
                if driver.drug_test_status not in _DRUG_PRE_RESULT:
                    # Results are in; a late progress event must not
                    # overwrite the status text shown for them.
                    continue
                notes = dict(driver.drug_test_notes or {})
                if state != "unknown":
                    notes, _ = drug_tracking.record_order_status(
                        notes,
                        order_id=payload.get("order_id"),
                        state=state,
                        status_text=raw,
                        at=now,
                        source="webhook",
                    )
                if raw:
                    notes["accusource_status"] = raw
                    notes["accusource_status_id"] = payload.get(
                        "status_id"
                    ) or payload.get("statusId")
                driver.drug_test_notes = notes
                if (
                    driver.drug_test_status == "pending"
                    and raw
                    and _drug_profile_status_implies_scheduled(raw)
                ):
                    driver.drug_test_status = "scheduled"
                await driver.save(db)
                if state == "cancelled":
                    # Nothing more is coming for a cancelled order but a
                    # drug_report_ready whose report is mostly empty: end the
                    # test now if every drug order is cancelled. A completed
                    # order waits for that report instead.
                    await _reconcile_drug(driver, source=event_type)
            if all(ch == "drug" for _, ch in matches):
                return

        if event_type in ("profile_status_change", "order_status_change"):
            # order_status_change is what AccuSource actually sends for
            # order/profile progress; profile_status_change is kept for
            # accounts configured to send it. Drug matches of an
            # order_status_change were handled above.
            raw = _accusource_status_text(payload)
            # An order's own status, read from its id first: AccuSource's
            # text is not always there, and the id is what they document.
            order_state = (
                drug_tracking.normalize_order_state(
                    payload.get("status_id", payload.get("statusId")),
                    payload.get("status"),
                )
                if event_type == "order_status_change"
                else "unknown"
            )
            logger.info(
                "accusource_webhook_status",
                event_type=event_type,
                profile_id=pid,
                accusource_status=raw,
                order_state=order_state,
                status_id=payload.get("status_id") or payload.get("statusId"),
                payload_keys=sorted(payload.keys()),
            )
            if not raw and order_state == "unknown":
                return
            for driver, channel in matches:
                notes = dict(driver.drug_test_notes or {})
                if channel == "mvr":
                    if order_state != "unknown":
                        mapped = drug_tracking.MVR_STATUS_FOR_ORDER_STATE.get(
                            order_state, "pending"
                        )
                    else:
                        mapped = _ACCUSOURCE_MVR_STATUS_MAP.get(
                            raw.strip().lower(), "pending"
                        )
                    # Once the report is ready, final_report_ready and
                    # adjudication own the status — a progress event must
                    # not move it back or lock it as cancelled/error.
                    if driver.mvr_status not in _MVR_TERMINAL_ADJUDICATED | {
                        "report_ready"
                    }:
                        if mapped == "cancelled":
                            # Recorded and announced here: the final report
                            # that follows finds it settled and says nothing,
                            # so this is the carrier's only word of it.
                            await drug_tracking.mark_mvr_cancelled(db, driver, pid)
                            continue
                        driver.mvr_status = mapped
                elif channel == "drug":
                    if event_type == "order_status_change":
                        continue
                    if driver.drug_test_status not in _DRUG_PRE_RESULT:
                        # Results are in; a late progress event must not
                        # overwrite the status text shown for them.
                        continue
                    notes["accusource_status"] = raw
                    notes["accusource_status_id"] = payload.get(
                        "status_id"
                    ) or payload.get("statusId")
                    driver.drug_test_notes = notes
                    if (
                        driver.drug_test_status == "pending"
                        and _drug_profile_status_implies_scheduled(raw)
                    ):
                        driver.drug_test_status = "scheduled"
                await driver.save(db)
            return

        if event_type == "service_status_change":
            # AccuSource docs: payload has status "Completed", service_id /
            # service_name — no report URL. Final PDF arrives via
            # final_report_ready / drug_report_ready.
            service_name = str(payload.get("service_name") or "")
            status = str(payload.get("status") or "")

            for driver, match_channel in matches:
                channel = service_channel or match_channel
                notes = dict(driver.drug_test_notes or {})

                if channel == "mvr" and _is_service_complete(status):
                    # Service finished; PDF/report URL comes later.
                    await _mark_mvr_report_ready(driver, report_url=None)
                    await driver.save(db)

                elif channel == "drug":
                    events = list(notes.get("service_events") or [])
                    events.append(
                        {
                            "service_name": service_name,
                            "service_id": payload.get("service_id"),
                            "status": status,
                            "status_id": payload.get("status_id"),
                        }
                    )
                    notes["service_events"] = events
                    if _is_service_complete(status):
                        notes = drug_tracking.record_event(
                            notes,
                            "service",
                            f"{service_name or 'Drug screen'} completed",
                            at=now,
                        )
                        notes["accusource_status"] = status or "Completed"
                        notes["accusource_status_id"] = payload.get("status_id")
                        # Do not advance to results_ready — wait for
                        # drug_report_ready (payload includes drug_report_url).
                        driver.drug_test_notes = notes
                        await driver.save(db)
                    else:
                        if driver.drug_test_status == "pending":
                            notes["accusource_status"] = status or service_name
                        driver.drug_test_notes = notes
                        await driver.save(db)

                else:
                    await driver.save(db)
            return

        # AccuSource sends ``profile_complete``; its guide says
        # ``profile_completed``. Both are the same event.
        if event_type in (
            "profile_complete",
            "profile_completed",
            "final_report_ready",
        ):
            report_url = payload.get("final_report_url") or payload.get("report_url")
            mvr_matches = [(d, ch) for d, ch in matches if ch == "mvr"]

            for driver, _ in mvr_matches:
                if driver.mvr_status == "cancelled":
                    # Already cancelled (order_status_change 33). Its report
                    # is empty whatever the profile read says, and the AI
                    # review would flag it as a result.
                    continue
                try:
                    as_client = await _client_for(driver)
                except AccuSourceCredentialsError as exc:
                    logger.warning(
                        "accusource_webhook_pdf_skipped_no_creds",
                        driver_id=driver.id,
                        client_id=driver.client_id,
                        error=str(exc),
                    )
                    as_client = None
                # The profile completes once its orders are Completed *or
                # Cancelled*. A cancelled MVR's report is no driving record,
                # and the AI review would grade it — and could clear it.
                if (
                    as_client is not None
                    and await drug_tracking.fetch_mvr_verdict(as_client, pid)
                    == "cancelled"
                ):
                    await drug_tracking.mark_mvr_cancelled(db, driver, pid)
                    continue
                await _mark_mvr_report_ready(driver, report_url)
                await driver.save(db)
                if as_client is not None:
                    await _attach_mvr_pdf(db, driver, as_client, pid, report_url)
                if event_type == "final_report_ready" or driver.mvr_report_document_id:
                    _dispatch_mvr_ai_review(driver)

            # A drug-only profile: drug_report_ready is the drug signal, and
            # comes first. This is the backstop for one that never arrived
            # (AccuSource does not send it when report generation fails):
            # read the orders and finish the test if they are done.
            if not mvr_matches:
                for driver in drug_matches:
                    if event_type != "final_report_ready":
                        notes = dict(driver.drug_test_notes or {})
                        notes["profile_completed_at"] = now.isoformat()
                        driver.drug_test_notes = notes
                        await driver.save(db)
                    if driver.drug_test_status in _DRUG_PRE_RESULT:
                        await _reconcile_drug(driver, source=event_type)
            return

        if event_type == "drug_report_ready":
            report_url = payload.get("drug_report_url") or payload.get("report_url")
            if not drug_matches:
                drug_matches = [
                    driver
                    for driver, _ in matches
                    if str((driver.drug_test_notes or {}).get("profile_id") or "")
                    == pid
                ]

            # Sent once every drug order is Completed *or Cancelled*, with a
            # report either way; reconcile reads which before moving anything.
            for driver in drug_matches:
                await _reconcile_drug(
                    driver, source="drug_report_ready", report_url=report_url
                )
            return

        logger.info(
            "accusource_webhook_unhandled",
            event_type=event_type,
            profile_id=pid,
            match_count=len(matches),
            service_channel=service_channel,
            status=payload.get("status"),
            status_id=payload.get("status_id"),
            payload_keys=sorted(payload.keys()),
        )


@router.post("/accusource")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def accusource_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
) -> Any:
    """Handle AccuSource SourceDirect API V2 webhooks.

    Expected JSON::

        {"type": "final_report_ready"|"drug_report_ready"|..., "payload": {...}}

    Auth: ``?secret=`` query param matching ``APP_ACCUSOURCE__WEBHOOK_SECRET``.
    """
    webhook_secret = get_settings().accusource.webhook_secret.get_secret_value()
    if webhook_secret:
        provided = request.query_params.get("secret", "")
        if not hmac.compare_digest(provided.encode(), webhook_secret.encode()):
            logger.warning("accusource_webhook_invalid_secret")
            raise HTTPException(status_code=401, detail="Invalid webhook secret")
        logger.info("accusource_webhook_secret_verified")
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "accusource_webhook_secret_not_configured_in_strict_env",
                env=env,
                hint="Set APP_ACCUSOURCE__WEBHOOK_SECRET",
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook signature verification not configured",
            )
        logger.warning(
            "accusource_webhook_no_secret_configured",
            hint="Set APP_ACCUSOURCE__WEBHOOK_SECRET to enable verification",
        )

    from src.services import accusource_drug_tracking as drug_tracking

    raw_body = await request.body()
    body = json_object(raw_body)
    event_type = str(body.get("type") or "")
    payload = body.get("payload") or {}
    if not isinstance(payload, dict):
        payload = {}
    if not event_type and drug_tracking.is_drug_order_update(payload):
        # The one AccuSource webhook with no ``type``: the drug vendor's own
        # events, passed through, under a code/status/message envelope.
        event_type = "drug_order_updates"

    logger.info(
        "accusource_webhook_received",
        event_type=event_type,
        profile_id=drug_tracking.webhook_profile_id(payload),
    )

    # A repeat re-ran the AI review and the results notification, and grew the
    # service-event history; acknowledge it and stop.
    if not await webhook_replay.claim(
        webhook_replay.delivery_key("accusource", raw_body)
    ):
        logger.info("accusource_webhook_repeat_delivery", event_type=event_type)
        return {"status": "received"}

    background_tasks.add_task(_process_accusource_webhook, event_type, payload)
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

        if not verify_svix_signature(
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

    payload = json_object(raw_body)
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

    payload = json_object(raw_body)

    event = payload.get("event", "")
    from_number = payload.get("from", "")
    body_preview = str(payload.get("body") or "")[:80]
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


# ---------------------------------------------------------------------------
# Stripe — subscription / recurring billing webhook
# ---------------------------------------------------------------------------
@router.post("/stripe")
async def stripe_webhook(request: Request, db: AsyncSessionDep) -> Any:
    """Handle Stripe subscription webhooks (checkout, invoices, subscription).

    Verifies the ``Stripe-Signature`` header against ``APP_STRIPE__WEBHOOK_SECRET``
    and reconciles subscription state.  Handlers are idempotent, so a Stripe
    re-delivery is safe.  Always returns 200 after a verified event is dispatched
    (individual handlers swallow their own errors) so Stripe doesn't hammer
    retries for a transient hiccup.
    """
    # Subscription webhooks are the only Stripe webhooks in the codebase
    # (balance top-ups confirm inline). When the subscription feature is off,
    # the endpoint should not exist — mirror the router-level 404 gate.
    if not get_settings().SUBSCRIPTION_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Subscription feature is not enabled",
        )

    raw_body = await request.body()
    sig_header = request.headers.get("stripe-signature", "")

    svc = get_stripe_service()
    if not svc.configured:
        raise HTTPException(status_code=503, detail="Stripe is not configured")

    try:
        event = svc.construct_webhook_event(raw_body, sig_header)
    except StripeNotConfigured as exc:
        raise HTTPException(
            status_code=503, detail="Stripe webhook secret is not configured"
        ) from exc
    except Exception as exc:  # noqa: BLE001 — signature/parse failure
        logger.warning("stripe_webhook_invalid_signature")
        raise HTTPException(
            status_code=400, detail="Invalid webhook signature"
        ) from exc

    try:
        await subscription_webhook.process_stripe_event(db, event)
    except Exception:
        logger.exception("stripe_webhook_processing_failed")

    return {"received": True}


# ---------------------------------------------------------------------------
# Quest ESP inbound OrderStatus / OrderResult (unified endpoint, REST XML body)
#
# Per ESP spec §4.41, one ResponseURL receives both OrderStatus (§3.1) and
# OrderResult (§3.2) messages. Dispatch is based on the XML root element only.
# ---------------------------------------------------------------------------


_QUEST_WEBHOOK_BASE = "/api/v1/webhooks/quest"


def _require_quest_webhook_path(request: Request) -> None:
    """Accept a Quest callback only on the configured ResponseURL path.

    Quest signs nothing and sends no secret, so the secret is the URL: each
    order carries ``APP_API_BASE_URL + APP_QUEST_ESP__WEBHOOK_PATH`` as its
    ResponseURL (fleetmule-core ``build_quest_response_url``), and that path is
    set to ``/api/v1/webhooks/quest/<random token>``. Without it anyone could
    post a result for any pending candidate — ``ClientReferenceID`` is just
    ``{client_id}:{driver_id}``.
    """
    configured = "/" + (get_settings().quest_esp.webhook_path or "").strip().strip("/")
    if configured.rstrip("/") == _QUEST_WEBHOOK_BASE:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "quest_webhook_secret_path_not_configured_in_strict_env",
                env=env,
                hint=f"Set APP_QUEST_ESP__WEBHOOK_PATH to {_QUEST_WEBHOOK_BASE}/<token>",
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook verification not configured",
            )
        if request.url.path.rstrip("/") != _QUEST_WEBHOOK_BASE:
            raise HTTPException(status_code=404, detail="Not Found")
        return
    if not secrets_equal(request.url.path.rstrip("/"), configured.rstrip("/")):
        logger.warning("quest_webhook_wrong_path")
        raise HTTPException(status_code=404, detail="Not Found")


@router.post("/quest")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def quest_webhook(
    request: Request,
    db: AsyncSessionDep,
) -> Any:
    """Unified Quest ESP webhook (ESP spec §3.1 / §3.2), without a path token.

    Served only where ``APP_QUEST_ESP__WEBHOOK_PATH`` is the bare default,
    which prod and staging refuse; see :func:`_require_quest_webhook_path`.
    """
    return await _handle_quest_webhook(request, db)


@router.post("/quest/{token}")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def quest_webhook_with_token(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Unified Quest ESP webhook at the configured ResponseURL path."""
    return await _handle_quest_webhook(request, db)


async def _handle_quest_webhook(request: Request, db: AsyncSessionDep) -> Any:
    """Receive OrderStatus and OrderResult XML and dispatch on the root element.

    The response carries no driver id or error text: whoever reaches this has
    the path, but a body naming which candidates have a test pending answers
    more than Quest needs.
    """
    _require_quest_webhook_path(request)
    raw = await request.body()
    xml_text = raw.decode("utf-8", errors="replace")

    from xml.etree import ElementTree as ET

    from fleetmule_core.integrations.quest_esp.xml_parse import (
        parse_inbound_order_result,
        parse_inbound_order_status,
    )
    from fleetmule_core.services.quest_webhook_service import (
        process_quest_order_result,
        process_quest_order_status,
    )

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("quest_webhook_parse_error", error=str(exc))
        raise HTTPException(status_code=400, detail="Invalid XML") from exc

    root_tag = root.tag.rsplit("}", 1)[-1] if "}" in root.tag else root.tag

    try:
        if root_tag == "OrderStatus":
            data = parse_inbound_order_status(xml_text)
            logger.info(
                "quest_webhook_received_status",
                quest_order_id=data.get("QuestOrderID"),
                reference_test_id=data.get("ReferenceTestID"),
                status=data.get("OrderStatusID"),
            )
            await process_quest_order_status(db, xml_text)
            return {"message_type": "OrderStatus", "received": True}

        if root_tag == "OrderResult":
            data = parse_inbound_order_result(xml_text)
            logger.info(
                "quest_webhook_received_result",
                quest_order_id=data.get("QuestOrderID"),
                reference_test_id=data.get("ReferenceTestID"),
                result=data.get("OrderResultID"),
            )
            await process_quest_order_result(db, xml_text)
            return {"message_type": "OrderResult", "received": True}

        logger.warning("quest_webhook_unknown_root_element", root_tag=root_tag)
        raise HTTPException(
            status_code=400,
            detail=f"Unknown root element: {root_tag}. Expected OrderStatus or OrderResult.",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("quest_webhook_unhandled_error", error=str(exc))
        raise HTTPException(status_code=500, detail="Internal server error") from exc


# ---------------------------------------------------------------------------
# Samsara — safety event alert webhook (AlertIncident, triggers 5033 / 5039)
# ---------------------------------------------------------------------------
#
# Unlike the other webhooks above, Samsara signs each webhook with a secret
# that is unique *per webhook registration* (i.e. per CarrierIntegration),
# not a single shared secret for the whole app. The inbound URL therefore
# carries an opaque per-integration routing token
# (``CarrierIntegration.samsara_webhook_token``) instead of relying on a
# global ``APP_SAMSARA__WEBHOOK_SECRET``.
#
# Samsara has not published the payload schema for the safety-event triggers
# this integration subscribes to (5033 "A safety event occurred with a
# driver assigned" / 5039 "A safety event occurred") — every other
# AlertIncident trigger Samsara documents follows the same
# ``data.conditions[].details.<camelCaseKey>.{vehicle,driver,trailer}``
# shape, so the parser below assumes that shape but never trusts it: the
# raw payload is always stored first, and a parse failure is logged +
# recorded, never raised — Samsara only retries 5 times before disabling an
# unhealthy webhook, so this handler must always return 2xx once signature
# verification (or the deliberate skip of it) has passed.


#: How far a Samsara timestamp may be from now, either way — Svix's tolerance.
SAMSARA_TIMESTAMP_TOLERANCE_SECONDS = 5 * 60


def _samsara_timestamp_age(timestamp: str) -> float | None:
    """Seconds since ``X-Samsara-Timestamp``, negative when it is ahead of now;
    ``None`` when it is not a number.

    Samsara documents Unix seconds; a value too large to be seconds is read as
    milliseconds rather than refused, so a unit mismatch costs nothing.
    """
    import time

    try:
        ts = int(timestamp)
    except (TypeError, ValueError):
        return None
    if ts > 10**11:
        ts //= 1000
    return time.time() - ts


def _verify_samsara_signature(
    body: bytes, timestamp: str, signature: str, secret_b64: str
) -> bool:
    """Return True if the Samsara webhook signature is valid.

    Samsara signs with HMAC-SHA256 over ``v1:{timestamp}:{raw body}``, keyed
    by the *base64-decoded* per-webhook secret key. The header carries a
    ``v1=`` prefix; any other prefix means the request did not come from
    Samsara. See https://developers.samsara.com/docs/webhooks#webhook-signatures.
    """
    import base64
    import binascii

    if not signature.startswith("v1="):
        return False
    try:
        secret = base64.b64decode(secret_b64)
    except (binascii.Error, ValueError):
        return False
    message = f"v1:{timestamp}:".encode() + body
    expected = "v1=" + hmac.new(secret, message, hashlib.sha256).hexdigest()
    return secrets_equal(signature, expected)


def _extract_samsara_condition_identity(payload: dict) -> dict[str, str | int | None]:
    """Best-effort extraction of vehicle/driver identity from an AlertIncident payload.

    Assumes the same ``details.<key>.{vehicle,driver}`` shape Samsara uses
    for every *documented* AlertIncident trigger (Harsh Event, Geofence
    Entry, Severe Speeding, etc.) — the safety-event triggers (5033/5039)
    are not documented, so this is a deliberate assumption, not a
    confirmed contract. Returns an all-``None`` dict (never raises) if the
    shape doesn't match, so the caller can fall back to a full reconciliation
    sync instead of silently dropping the event.
    """
    result: dict[str, str | int | None] = {
        "trigger_id": None,
        "vehicle_id": None,
        "driver_id": None,
        "happened_at_time": None,
    }

    data = as_dict(payload.get("data"))
    result["happened_at_time"] = data.get("happenedAtTime")

    conditions = data.get("conditions") or []
    if not conditions or not isinstance(conditions, list):
        return result

    condition = conditions[0]
    if not isinstance(condition, dict):
        return result

    result["trigger_id"] = condition.get("triggerId")

    details = condition.get("details") or {}
    if not isinstance(details, dict) or not details:
        return result

    # The details object nests one more level under a trigger-specific key
    # (e.g. "harshEvent", "geofenceEntry") whose exact name is undocumented
    # for 5033/5039 — read positionally instead of by name so an unexpected
    # key doesn't break extraction.
    inner = next(iter(details.values()), None)
    if not isinstance(inner, dict):
        return result

    vehicle = inner.get("vehicle") or {}
    driver = inner.get("driver") or {}
    if isinstance(vehicle, dict):
        result["vehicle_id"] = vehicle.get("id")
    if isinstance(driver, dict):
        result["driver_id"] = driver.get("id")

    return result


@router.post("/samsara/{token}")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def samsara_webhook(
    token: str,
    request: Request,
    db: AsyncSessionDep,
) -> Any:
    """Handle Samsara AlertIncident webhooks (safety-event triggers).

    Routes by an opaque per-integration ``token`` (``samsara_webhook_token``)
    rather than a shared secret, since Samsara issues one signing secret per
    webhook registration. Always returns 200 once the request is authenticated
    so Samsara does not retry-storm a transient downstream failure; all
    processing beyond raw storage happens in a background Celery task.

    Configure in Samsara as the webhook URL, then attach an Alert
    Configuration for trigger 5033 and/or 5039 to it:

        <base_url>/api/v1/webhooks/samsara/<token>
    """
    from fleetmule_core.db.encryption import get_encryption_service
    from fleetmule_core.models.carrier_integration import CarrierIntegration
    from fleetmule_core.models.samsara_webhook_event import SamsaraWebhookEvent

    result = await db.execute(
        select(CarrierIntegration).where(
            CarrierIntegration.samsara_webhook_token == token
        )
    )
    integration = result.scalar_one_or_none()
    if integration is None:
        # Deliberately generic — do not reveal whether a token ever existed.
        raise HTTPException(status_code=404, detail="Not found")

    raw_body = await request.body()

    # ------------------------------------------------------------------
    # Signature validation
    # ------------------------------------------------------------------
    if integration.samsara_webhook_secret_encrypted:
        timestamp = request.headers.get("X-Samsara-Timestamp", "")
        signature = request.headers.get("X-Samsara-Signature", "")
        if not (timestamp and signature):
            logger.warning(
                "samsara_webhook_missing_signature_headers",
                integration_id=integration.id,
            )
            raise HTTPException(status_code=401, detail="Missing webhook signature")

        encryption_svc = get_encryption_service()
        secret_b64 = encryption_svc.decrypt(
            integration.samsara_webhook_secret_encrypted
        )
        if not _verify_samsara_signature(raw_body, timestamp, signature, secret_b64):
            logger.warning(
                "samsara_webhook_invalid_signature", integration_id=integration.id
            )
            raise HTTPException(status_code=401, detail="Invalid webhook signature")
        # A late timestamp is logged, not refused. Samsara retries a failed
        # delivery up to five times without saying whether each attempt is
        # re-signed, and every 401 counts toward it disabling the webhook. A
        # replayed delivery is harmless already: the event-id store below is
        # never pruned, so an event seen once is not processed again. A
        # timestamp from the future cannot be a retry and is still refused.
        age = _samsara_timestamp_age(timestamp)
        if age is None or age < -SAMSARA_TIMESTAMP_TOLERANCE_SECONDS:
            logger.warning(
                "samsara_webhook_bad_timestamp", integration_id=integration.id
            )
            raise HTTPException(status_code=401, detail="Invalid webhook timestamp")
        if age > SAMSARA_TIMESTAMP_TOLERANCE_SECONDS:
            logger.info(
                "samsara_webhook_late_delivery",
                integration_id=integration.id,
                age_seconds=int(age),
            )

        logger.info("samsara_webhook_signature_verified", integration_id=integration.id)
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "samsara_webhook_secret_not_configured_in_strict_env",
                env=env,
                integration_id=integration.id,
                hint="Webhook was registered without a stored secret — signature validation is mandatory in prod/staging",
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook signature verification not configured",
            )
        logger.warning(
            "samsara_webhook_no_secret_configured",
            integration_id=integration.id,
            hint="Integration has no samsara_webhook_secret_encrypted — signature validation skipped (dev/local only)",
        )

    # Past the signature check a body Samsara sent is acknowledged even when
    # it does not parse: it disables a webhook that keeps failing.
    try:
        payload = json_object(raw_body)
    except HTTPException:
        logger.warning(
            "samsara_webhook_unparseable_body", integration_id=integration.id
        )
        return {"status": "received"}

    # `Ping` test events (Samsara dashboard "Test" button) — acknowledge, no-op.
    if payload.get("eventType") == "Ping":
        logger.info("samsara_webhook_ping", integration_id=integration.id)
        return {"status": "received"}

    external_event_id = payload.get("eventId")
    if not external_event_id:
        logger.warning(
            "samsara_webhook_missing_event_id", integration_id=integration.id
        )
        return {"status": "received"}

    identity = _extract_samsara_condition_identity(payload)

    # Idempotent store: a Samsara retry (up to 5 attempts) or accidental
    # re-delivery must not create a duplicate row or re-dispatch processing.
    existing = await db.execute(
        select(SamsaraWebhookEvent).where(
            SamsaraWebhookEvent.integration_id == integration.id,
            SamsaraWebhookEvent.external_event_id == external_event_id,
        )
    )
    if existing.scalar_one_or_none() is not None:
        logger.info(
            "samsara_webhook_duplicate_event",
            integration_id=integration.id,
            external_event_id=external_event_id,
        )
        return {"status": "received"}

    webhook_event = SamsaraWebhookEvent(
        integration_id=integration.id,
        external_event_id=external_event_id,
        trigger_id=identity["trigger_id"],
        raw_payload=payload,
        parse_error=None
        if identity["vehicle_id"] or identity["driver_id"]
        else "no vehicle/driver identity found in payload — see raw_payload",
    )
    # Two concurrent deliveries of one event both pass the check above; the
    # second then fails the unique constraint, which answered 500 — a failure
    # Samsara counts towards disabling the webhook.
    integration_id = integration.id  # a rollback expires every loaded row
    try:
        await webhook_event.save(db)
    except IntegrityError:
        await db.rollback()
        logger.info(
            "samsara_webhook_duplicate_event",
            integration_id=integration_id,
            external_event_id=external_event_id,
            raced=True,
        )
        return {"status": "received"}

    integration.last_webhook_at = datetime.now(UTC)
    await integration.save(db)

    from src.workers.tasks.safety_event_webhook import handle_samsara_webhook_event

    handle_samsara_webhook_event.delay(webhook_event.id)

    logger.info(
        "samsara_webhook_received",
        integration_id=integration.id,
        external_event_id=external_event_id,
        trigger_id=identity["trigger_id"],
        has_vehicle_id=bool(identity["vehicle_id"]),
        has_driver_id=bool(identity["driver_id"]),
    )

    return {"status": "received"}


# ---------------------------------------------------------------------------
# i3screen outbound status / result (HTTP Basic Auth we issue to i3screen)
# ---------------------------------------------------------------------------
_I3SCREEN_WEBHOOK_REALM = "i3screen"


def _i3screen_error(
    status_code: int, message: str, *, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "errorMessage": message},
        headers=headers or None,
    )


def _verify_i3screen_basic_auth(
    authorization: str | None, username: str, password: str
) -> bool:
    if not authorization or not authorization.startswith("Basic "):
        return False
    try:
        decoded = base64.b64decode(authorization[6:].strip(), validate=True).decode(
            "utf-8"
        )
    except Exception:
        return False
    if ":" not in decoded:
        return False
    user, pwd = decoded.split(":", 1)
    user_ok = hmac.compare_digest(user.encode(), username.encode())
    pass_ok = hmac.compare_digest(pwd.encode(), password.encode())
    return user_ok and pass_ok


async def _process_i3screen_webhook(
    kind: Literal["status", "result"],
    payload: dict[str, Any],
) -> None:
    from fleetmule_core.db.session import async_session_factory
    from fleetmule_core.services.i3screen_webhook_service import (
        process_i3screen_webhook,
    )

    try:
        async with async_session_factory() as db:
            await process_i3screen_webhook(db, kind, payload)
    except Exception:
        logger.exception("i3screen_webhook_processing_failed", kind=kind)


async def _i3screen_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    kind: Literal["status", "result"],
) -> JSONResponse:
    """ACK quickly with ``{success: true}``; apply the payload in a background task.

    Guide: 401 is not retried. Other non-200 are retried (6× / 5 min) so the
    handler must be idempotent. Unparseable JSON is 400 so they retry. Unmatched
    / orphan results (null ``customerReferenceId``) ACK 200 and are logged.
    """
    cfg = get_settings().i3screen
    username = (cfg.webhook_username or "").strip()
    password = cfg.webhook_password.get_secret_value()
    if username and password:
        if not _verify_i3screen_basic_auth(
            request.headers.get("Authorization"), username, password
        ):
            logger.warning("i3screen_webhook_invalid_basic_auth", kind=kind)
            return _i3screen_error(
                401,
                "Invalid credentials",
                headers={
                    "WWW-Authenticate": f'Basic realm="{_I3SCREEN_WEBHOOK_REALM}"'
                },
            )
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "i3screen_webhook_auth_not_configured_in_strict_env",
                env=env,
                kind=kind,
                hint="Set APP_I3SCREEN__WEBHOOK_USERNAME and APP_I3SCREEN__WEBHOOK_PASSWORD",
            )
            return _i3screen_error(503, "Webhook authentication not configured")
        logger.warning(
            "i3screen_webhook_no_auth_configured",
            kind=kind,
            hint="Set APP_I3SCREEN__WEBHOOK_USERNAME and APP_I3SCREEN__WEBHOOK_PASSWORD",
        )

    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except ValueError:  # malformed, or not UTF-8 (UnicodeDecodeError)
        logger.warning("i3screen_webhook_invalid_json", kind=kind)
        return _i3screen_error(400, "Invalid JSON")
    if not isinstance(payload, dict):
        return _i3screen_error(400, "JSON object required")

    from fleetmule_core.integrations.i3screen.outbound import normalize_case_number

    if not normalize_case_number(payload.get("caseNumber")):
        logger.warning("i3screen_webhook_missing_case_number", kind=kind)
        return _i3screen_error(400, "caseNumber is required")

    logger.info(
        "i3screen_webhook_received",
        kind=kind,
        case_number=str(payload.get("caseNumber") or ""),
        customer_reference_id=payload.get("customerReferenceId"),
    )
    background_tasks.add_task(_process_i3screen_webhook, kind, payload)
    return JSONResponse(status_code=200, content={"success": True})


@router.post("/i3screen/status")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def i3screen_status_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
) -> JSONResponse:
    """i3screen outbound Order Status. Full URL is configured at i3screen onboarding."""
    return await _i3screen_webhook(request, background_tasks, "status")


@router.post("/i3screen/result")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def i3screen_result_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
) -> JSONResponse:
    """i3screen outbound Result. Body ``{success: true}`` ACK; PDF attach is async."""
    return await _i3screen_webhook(request, background_tasks, "result")
