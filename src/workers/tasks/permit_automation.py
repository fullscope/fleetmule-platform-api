"""Celery task: run permit automation via Playwright.

Dependencies: requires ``playwright`` and ``pyotp`` which are listed in the
main ``[project.dependencies]`` of ``pyproject.toml`` and are installed in
the standard Docker image.  The ``fleetmule_core.integrations.permits``
package uses a try/except ImportError guard so the API process starts
cleanly without them, but this task will fail at runtime if they are absent
from the worker environment.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from uuid import uuid4

import structlog
from fleetmule_core.integrations.permits.failure_capture import capture_permit_run
from fleetmule_core.integrations.permits.registry import portal_display_name

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


async def _load_carrier_permit_cards(db, carrier_id: int) -> list:
    """The permit card a carrier uses, as a single-element list (or empty).

    Resolves the carrier's assigned card (``CarrierPermitCard``), falling back to
    the owner's first active permit card when unassigned. The returned
    ``UserPaymentCard`` exposes the same ``*_decrypted`` / ``card_holder_name`` /
    ``billing_*`` attributes as before, so downstream dict-building is unchanged.
    One card per carrier — the old backup-card retry (``len(cards) > 1``) no-ops.
    """
    from fleetmule_core.services.billing import card_service

    card = await card_service.assigned_permit_card_for_carrier(db, carrier_id)
    if card is None:
        logger.warning("permit_card_resolved_none", carrier_id=carrier_id)
        return []
    # Record which card a run is about to be charged on — without this there is
    # no way to tell an assigned-card charge from a silent pool fallback.
    assignment = await card_service.get_assignment(db, carrier_id)
    logger.info(
        "permit_card_resolved",
        carrier_id=carrier_id,
        card_id=card.id,
        card_label=card.card_label,
        card_last_four=card.card_last_four,
        is_fallback=not (assignment and assignment.card_id == card.id),
    )
    return [card]


def _billing_address_fields(
    *,
    card_address: str | None = None,
    card_city: str | None = None,
    card_state: str | None = None,
    card_zip: str | None = None,
    carrier_address: str = "",
    carrier_city: str = "",
    carrier_state: str = "",
    carrier_zip: str = "",
) -> dict[str, str]:
    """The billing address a portal checkout should use, card first.

    State portals (NM GovHub, NY OSCAR/Converge, CA CTC SnapPay) run AVS against
    the *card's* billing address, which is not necessarily the carrier's yard
    address — so the card wins, field by field. Cards saved before the address
    columns existed have none, so each field independently falls back to the
    carrier's saved address, preserving the previous behaviour for them.
    """
    return {
        "billing_address": (card_address or "").strip() or carrier_address,
        "billing_city": (card_city or "").strip() or carrier_city,
        "billing_state": (card_state or "").strip() or carrier_state,
        "billing_zip": (card_zip or "").strip() or carrier_zip,
    }


# ---------------------------------------------------------------------------
# User-facing message sanitization
#
# The frontend "Get Permit" toast shows the returned ``message`` field.  It
# must NEVER contain raw automation internals (Playwright timeouts, selector
# errors, tracebacks, Celery noise).  Build messages from clean templates per
# error code, and only append a portal's own flash/alert text when that text
# is itself free of technical markers.
# ---------------------------------------------------------------------------

# Portal display names now come from fleetmule_core's single source of truth
# (`portal_display_name()` in fleetmule_core.integrations.permits.registry) —
# the local `_PORTAL_DISPLAY_NAMES` dict this module used to keep in parallel
# has been removed so there is exactly one place that mapping lives.

_CLEAN_MESSAGES = {
    "login_failed": (
        "We couldn't sign in to the {p} portal. Please double-check the saved "
        "portal credentials, or try again in a few minutes."
    ),
    "kyid_setup_required": (
        "Kentucky moved to a new KYID sign-in that needs a one-time account "
        "setup before permits can be pulled automatically. An administrator "
        "must sign in once at kyid.ky.gov with the saved credentials and "
        "complete the first-time setup (email verification code + account "
        "recovery method). After that, this will work automatically."
    ),
    "portal_unavailable": (
        "The {p} portal is temporarily unavailable. Please try again later."
    ),
    "enrollment_failed": (
        "We couldn't register this vehicle on the {p} portal automatically. "
        "Please review the vehicle's details (VIN, make, weight, plate/state) "
        "and try again."
    ),
    "verify_page_not_reached": (
        "The {p} portal didn't respond as expected during enrollment. Please "
        "try again in a few minutes."
    ),
    "transaction_summary_not_reached": (
        "The {p} portal didn't respond as expected during enrollment. Please "
        "try again in a few minutes."
    ),
    "payment_options_not_reached": (
        "The {p} portal didn't reach the payment step. Please try again in a "
        "few minutes."
    ),
    "vehicle_details_not_reached": (
        "The {p} portal didn't respond as expected during enrollment. Please "
        "try again in a few minutes."
    ),
    "converge_not_reached": (
        "The {p} payment page didn't load. Please try again in a few minutes."
    ),
    "converge_checkout_not_found": (
        "The {p} payment page didn't load. Please try again in a few minutes."
    ),
    "cart_checkout_failed": (
        "The {p} enrollment didn't complete checkout. Please try again in a "
        "few minutes."
    ),
    "cart_empty_after_enroll": (
        "The {p} enrollment didn't complete. Please try again in a few minutes."
    ),
    "step2_validation_failed": (
        "The {p} portal rejected the vehicle details during enrollment. Please "
        "review the vehicle's make, weight and plate/state and try again."
    ),
    "enrolled_but_no_pdf": (
        "The vehicle was registered on {p}, but the permit document isn't "
        "available yet. Please try again in a few minutes."
    ),
    "not_found_on_portal": ("This vehicle isn't registered on the {p} portal yet."),
    "payment_declined": (
        "The payment card was declined by the {p} payment processor. Please "
        "use a different card or contact the card issuer, then try again."
    ),
    "no_payment_card": (
        "A payment card is required to purchase this permit. Please add one in "
        "Permits settings and try again."
    ),
    "no_vin": ("This vehicle doesn't have a VIN, which is required to fetch a permit."),
    "missing_vehicle_fields": (
        "This vehicle is missing required fields for the {p} portal. "
        "Please edit the vehicle to add the missing information and try again."
    ),
    "s3_upload_failed": (
        "We retrieved the permit but couldn't save it. Please try again."
    ),
    "default": (
        "We couldn't complete the permit request on the {p} portal. Please try "
        "again in a few minutes."
    ),
}

# Required vehicle fields per portal type (beyond VIN which is checked separately).
# Mirror of PORTAL_REQUIRED_FIELDS in fleetmule-web/src/lib/permit-validation.ts
# and _PORTAL_REQUIRED_FIELDS in src/api/v1/endpoints/permit_portal.py.
# When adding a new portal, update ALL THREE locations.
_PORTAL_REQUIRED_FIELDS: dict[str, list[str]] = {
    "oregon": ["year", "make"],
    "kentucky": ["year", "make", "license_plate", "license_plate_state"],
    "new_york": ["year", "make", "license_plate"],
    "new_mexico": ["year", "make", "model"],
}

_TECH_MARKERS = (
    "timeout",
    "locator",
    "selector",
    "playwright",
    "traceback",
    "wait_for",
    "net::",
    "exceeded",
    "element is not",
    "strict mode",
    "elementhandle",
    "page.",
    "frame",
    "asyncio",
    "exception",
)


def _parse_gvwr(gvwr_str: str | None) -> int | None:
    """Parse a GVWR value to an int, ignoring any trailing units/text.

    Extracts the leading numeric portion (digits with optional thousands
    separators) and drops anything after it::

        "80000"       -> 80000
        "80,000"      -> 80000
        "80,000 lbs"  -> 80000
        "80,000 xxx " -> 80000
        None / ""     -> None
    """
    if not gvwr_str or not gvwr_str.strip():
        return None
    match = re.match(r"\s*([\d,]+)", gvwr_str)
    if not match:
        return None
    try:
        return int(match.group(1).replace(",", ""))
    except (ValueError, TypeError):
        return None


def _is_clean_message(text: str | None) -> bool:
    """True if *text* is safe to show a user (no technical markers)."""
    if not text or not text.strip():
        return False
    low = text.lower()
    return not any(marker in low for marker in _TECH_MARKERS)


# Error codes that mean the STATE PORTAL misbehaved — it went down, timed out,
# or never rendered a page the flow needed. Nothing the operator can correct in
# their own data, and worth running again later, so these get the portal-issue
# banner and make the failure eligible for a scheduled retry.
#
# Deliberately excludes ``login_failed`` (a wrong stored password looks the
# same as a portal outage from here) and every validation code — telling an
# operator "the portal is having issues" when their VIN is malformed sends them
# to wait instead of to fix it.
#
# Also deliberately excludes every mid-checkout / post-cart code and
# ``automation_interrupted`` (B4 — see
# docs/tickets/permit-monitoring-2-api-pr503-fixes.md):
#   - ``cart_checkout_failed``, ``cart_empty_after_enroll``,
#     ``converge_not_reached``, ``converge_checkout_not_found`` — these fire
#     at or after the point a payment could already have been submitted to
#     the portal/payment processor. Only the confirmation step is what
#     failed; treating them as auto-retryable risks running a full
#     enrollment + checkout a second time against a card that was already
#     charged. A human has to look before this runs again.
#   - ``automation_interrupted`` — an interrupted browser session may have
#     already enrolled the vehicle or submitted a payment before it dropped;
#     this must agree with ``classify_portal_exception`` in
#     ``fleetmule_core.integrations.permits.http_base``, which leaves
#     ``portal_issue`` unset (``None``) for this category for exactly the
#     same reason. Both code paths must land on "not retry-eligible" so a
#     direct retry-scheduling API call and an unhandled-exception path never
#     disagree about whether it is safe to run the request unattended again.
#
# ``captcha_failed`` and ``unknown`` were added after the B2 review round:
# the *primary* eligibility gate on POST /portal/retries is now the worker's
# own ``failure.retry_eligible`` verdict for the specific run being retried
# (read off the Celery task result, keyed by task_id — see
# ``schedule_permit_retry``), not this table. Several portal clients
# legitimately build their own ``PermitFailureSummary`` with ``portal_issue``
# set for these two categories (Kentucky's captcha/SSO fallbacks and its
# unclassified-failure fallback). This table is now only a SECOND,
# defense-in-depth check against that already-server-computed category, so
# it must not disagree with codes the primary gate already treats as
# eligible — that would just make the secondary check reject legitimate
# retries the worker itself approved.
#
# ``ambiguous_response`` is DELIBERATELY EXCLUDED, even though it also sets
# ``portal_issue`` (Oregon's "step 2 form never appeared", NM/NY's
# "confirmation_not_parsed", CTC's "payment_unconfirmed"). Every one of
# those emitters' own copy warns some version of "the payment may have gone
# through — check before retrying, to avoid a duplicate charge": the
# ambiguity IS about whether a payment already landed, which is exactly the
# double-charge risk this whole gate exists to prevent. The worker's primary
# gate still computes ``retry_eligible=True`` for this category in the
# ordinary enrollment/document-fetch flow (only payment-only operations like
# the CTC past-due fee task force ``retry_offer=False``), so this table is
# the ONLY backstop against it today — it must hold. A fleetmule-core
# follow-up should give payment-confirmation-ambiguous failures their own
# ``retry_offer=False``-equivalent treatment at the source; until then, do
# not add this back.
#
# Note this table has no say over *operation-scoped* ineligibility: a
# failure whose task ran with ``retry_offer=False`` (e.g. the CTC past-due
# fee payment) is never retry-eligible regardless of category, because that
# is decided per-run by the worker, not by this table.
_PORTAL_SIDE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "portal_unavailable",
        "verify_page_not_reached",
        "transaction_summary_not_reached",
        "payment_options_not_reached",
        "vehicle_details_not_reached",
        "cart_checkout_unavailable",
        "enrolled_but_no_pdf",
        "document_not_ready",
        "portal_error",
        "portal_layout_changed",
        "automation_error",
        "captcha_failed",
        "unknown",
    }
)

# Codes the operator resolves by correcting data or credentials — the modal
# tells them exactly what to fix and offers no retry, because running the same
# request again in 30 minutes would fail identically.
_OPERATOR_ACTION_HINTS: dict[str, str] = {
    "login_failed": (
        "Check the portal username and password saved for this carrier under "
        "Settings → Integrations → Permits, then try again."
    ),
    "enrollment_failed": (
        "Review this vehicle's VIN, make, model year, weight and plate/state, "
        "correct anything that looks wrong, then try again."
    ),
    "step2_validation_failed": (
        "Review this vehicle's make, weight and plate/state — the portal "
        "rejected one of them — then try again."
    ),
    "missing_vehicle_fields": (
        "Edit the vehicle to fill in the fields this portal requires, then try again."
    ),
    "no_vin": "Add this vehicle's VIN, then try again.",
    "payment_declined": (
        "Use a different permit card, or contact the card issuer, then try again."
    ),
    "no_payment_card": (
        "Add a permit card under Settings → Permit Cards, then try again."
    ),
    "not_found_on_portal": (
        "Enrol the vehicle on the portal first, then fetch its permit."
    ),
}


async def _poll_permit_document(portal_client, vin: str, **kwargs) -> bytes | None:
    """Fetch the permit PDF during a post-enrollment wait, tolerating blips.

    These calls run in a retry loop *after* the vehicle is already enrolled on
    the portal, polling for a document the portal has not finished generating.
    A timeout on one of those polls means "not ready yet, and the portal is
    slow", not "the request failed" — so it must not abort the loop and throw
    away a successful enrollment.
    """
    try:
        return await portal_client.get_permit_document(vin, **kwargs)
    except Exception as exc:  # noqa: BLE001 — a poll blip is not a failure
        logger.info("permit_document_poll_attempt_failed", error=str(exc)[:200])
        return None


async def _poll_inventory_proof(portal_client, vin: str, **kwargs) -> bytes | None:
    """Best-effort proof-of-enrollment PDF; ``None`` if the portal won't give one."""
    try:
        return await portal_client.get_inventory_proof_pdf(vin, **kwargs)
    except Exception as exc:  # noqa: BLE001 — proof is a nicety, not the result
        logger.info("permit_inventory_proof_failed", error=str(exc)[:200])
        return None


def _enrollment_failure_info(op_result, permit_type: str) -> tuple:
    """Build the ``(error, message, screenshot, content_type)`` tuple for a
    failed enrollment.

    Prefers the portal client's own classification when it made one. The
    fallback "enrollment_failed" copy tells the operator to go and check the
    vehicle's details — right when the portal rejected the data, wrong when
    the portal simply never responded, which is what a classified summary is
    telling us. Getting this right matters beyond the modal: this code is the
    error the engineering ticket is titled with.
    """
    summary = getattr(op_result, "failure", None)
    screenshot = getattr(op_result, "screenshot_bytes", None)
    content_type = getattr(op_result, "screenshot_content_type", "image/png")
    if summary is not None:
        return (summary.category, summary.detail, screenshot, content_type)

    flash = op_result.message if _is_clean_message(op_result.message) else None
    return (
        "enrollment_failed",
        _user_message(permit_type, "enrollment_failed", portal_flash=flash),
        screenshot,
        content_type,
    )


def _enrollment_exception_result(exc: BaseException, portal_client, permit_type: str):
    """Convert a blown-up ``add_vehicle`` call into a failed result object.

    Enrollment runs a long browser wizard, and any step in it can raise —
    a form field that never rendered, a navigation that never resolved. Left
    unhandled these escape the task and the operator gets ``str(exception)``:
    this is where the Oregon "``waiting for locator("#VIN")``" toast came from.

    Returning a :class:`PermitOperationResult` instead of re-raising lets the
    existing per-portal failure branches handle it exactly like a portal-
    reported enrollment failure, screenshot and all.
    """
    from fleetmule_core.integrations.permits.http_base import (
        PermitOperationResult,
        classify_portal_exception,
    )

    portal_display = portal_display_name(permit_type)
    summary = classify_portal_exception(
        exc, portal_label=portal_display, operation_label="vehicle enrollment"
    )
    logger.warning(
        "permit_enrollment_raised",
        permit_type=permit_type,
        category=summary.category,
        error=str(exc)[:300],
    )
    return PermitOperationResult(
        success=False,
        message=summary.detail,
        error=summary.category,
        failure=summary,
        # Captured by the portal client's browser session as it unwound; None
        # when the page was already gone.
        screenshot_bytes=getattr(portal_client, "_last_failure_screenshot", None),
    )


def _fallback_failure_summary(permit_type: str, error_code: str, message: str) -> dict:
    """Build a user-facing failure summary when the portal client gave none.

    Older code paths (and any portal client that has not been taught to
    classify a particular branch yet) return only an error code and a clean
    sentence. The failure modal still needs a title, a body, a suggested
    action, and a verdict on whose fault it was — so synthesise them from the
    code rather than letting the UI fall back to showing the code itself.
    """
    portal = portal_display_name(permit_type)
    is_portal_side = error_code in _PORTAL_SIDE_ERROR_CODES
    if is_portal_side:
        title = f"The {portal} portal did not complete this permit request"
        action = (
            "Try again in a few minutes — state portals are often slow or "
            "briefly offline."
        )
    else:
        title = f"This {portal} permit request could not be completed"
        action = _OPERATOR_ACTION_HINTS.get(error_code)

    return {
        "title": title,
        "detail": message,
        "category": error_code or "unknown",
        "suggested_action": action,
        "portal_issue": (
            f"The {portal} portal is having issues right now"
            if is_portal_side
            else None
        ),
        "portal_name": portal,
        "retry_eligible": False,
        "evidence": {"error_code": error_code},
    }


def _user_message(
    permit_type: str, error_code: str, portal_flash: str | None = None
) -> str:
    """Build a clean, user-facing message for *error_code*.

    Appends the portal's own flash/alert text only when it is itself clean.
    """
    portal = portal_display_name(permit_type)
    base = _CLEAN_MESSAGES.get(error_code, _CLEAN_MESSAGES["default"]).format(p=portal)
    if portal_flash and _is_clean_message(portal_flash):
        return f"{base} Portal said: “{portal_flash.strip()[:200]}”"
    return base


@app.task(
    name="src.workers.tasks.permit_automation.run_permit_automation",
    bind=True,
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    soft_time_limit=540,
    time_limit=600,
    queue="permits",
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def run_permit_automation(self, permit_id: int) -> dict:
    """Run permit automation for a specific VehiclePermit record."""
    with capture_permit_run():
        try:
            return run_async(_run_automation(permit_id))
        except Exception as exc:
            logger.error(
                "permit_automation_task_failed",
                permit_id=permit_id,
                error=str(exc),
                exc_info=True,
            )
            try:
                self.retry(exc=exc)
            except self.MaxRetriesExceededError:
                run_async(_mark_permit_failed(permit_id, str(exc)))
                raise


async def _run_automation(permit_id: int) -> dict:
    """Load permit, credentials, instantiate automation, run, handle results."""
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.driver import Vehicle
    from fleetmule_core.models.permit import PermitStatus, VehiclePermit
    from sqlmodel import select

    from src.services.permit_alert_service import create_permit_failure_task
    from src.services.permit_credential_service import resolve_permit_credential
    from src.services.permit_document_service import attach_permit_document

    async with get_async_db() as db:
        permit = await db.get(VehiclePermit, permit_id)
        if not permit:
            logger.warning("permit_not_found", permit_id=permit_id)
            return {"success": False, "error": "Permit not found"}

        # Mark as in_progress
        permit.status = PermitStatus.in_progress
        await permit.save(db)

        # Load vehicle info
        vehicle = await db.get(Vehicle, permit.vehicle_id)
        # Repeats the route's carrier check: a permit written before the route
        # had one can still name another carrier's vehicle, whose VIN would go
        # to a portal under this carrier's login.
        if not vehicle or vehicle.client_id != permit.client_id:
            permit.status = PermitStatus.failed
            permit.error_message = "Vehicle not found"
            await permit.save(db)
            return {"success": False, "error": "Vehicle not found"}

        # Load carrier info
        carrier = await db.get(Client, permit.client_id)
        carrier_info = {
            "name": carrier.name if carrier else "Unknown",
            "usdot_number": carrier.usdot_number if carrier else None,
        }

        vehicle_info = {
            "vin": vehicle.vin,
            "unit_number": vehicle.unit_number,
            "vehicle_type": vehicle.type,
        }

        # Load credentials for the permit portal. Resolved by the portal the
        # carrier bound the login to — never by portal_name, which is free text.
        credential = await resolve_permit_credential(
            db, permit.client_id, permit.permit_type
        )

        if not credential:
            permit.status = PermitStatus.failed
            permit.error_message = (
                f"No usable login found for the {permit.permit_type} permit portal. "
                "Add the portal login under Settings → Credentials and select "
                "that portal on it."
            )
            await permit.save(db)
            await create_permit_failure_task(db, permit, permit.error_message)
            return {"success": False, "error": permit.error_message}

        # NY OSCAR signs in with USDOT# + NYS Tax ID + password. The Tax ID lives
        # on the credential's secondary_identifier column (older rows kept it in
        # notes) and must be handed to the automation via carrier_info.
        if permit.permit_type == "new_york":
            carrier_info["nys_tax_id"] = (
                credential.secondary_identifier or credential.notes or ""
            )

        # Resolve the carrier's assigned permit card (one card per carrier).
        cards = await _load_carrier_permit_cards(db, permit.client_id)

        payment_card = None
        if cards:
            payment_card = {
                "card_number": cards[0].card_number_decrypted,
                "expiry": cards[0].card_expiry_decrypted,
                "cvv": cards[0].card_cvv_decrypted,
                "card_holder_name": cards[0].card_holder_name or "",
                **_billing_address_fields(
                    card_address=cards[0].billing_address,
                    card_city=cards[0].billing_city,
                    card_state=cards[0].billing_state,
                    card_zip=cards[0].billing_zip,
                    carrier_address=getattr(carrier, "address", "") or "",
                    carrier_city=getattr(carrier, "city", "") or "",
                    carrier_state=getattr(carrier, "state", "") or "",
                    carrier_zip=getattr(carrier, "zip_code", "") or "",
                ),
                "billing_email": cards[0].billing_email or "",
                "billing_phone": cards[0].billing_phone or "",
            }
            # Add CAPSolver key for Cloudflare Turnstile solving on GovHub
            # (used by the NM TAP payment flow).
            if permit.permit_type == "new_mexico":
                from src.settings import get_settings as _get_settings

                _capsolver_key = _get_settings().CAPSOLVER_API_KEY.get_secret_value()
                if _capsolver_key:
                    payment_card["capsolver_api_key"] = _capsolver_key

        # Get the automation class for this permit type
        automation_class = _get_automation_class(permit.permit_type)
        if automation_class is None:
            permit.status = PermitStatus.failed
            permit.error_message = f"No automation class for {permit.permit_type}"
            await permit.save(db)
            await create_permit_failure_task(db, permit, permit.error_message)
            return {"success": False, "error": permit.error_message}

        # Run automation
        automation = automation_class(
            portal_url="",  # Set by subclass
            username=credential.username,
            password=credential.password,
            totp_secret=credential.totp_secret,
            vehicle_info=vehicle_info,
            carrier_info=carrier_info,
            payment_card=payment_card,
            # NY OSCAR runs headed for now; other portals run headless.
            headless=permit.permit_type != "new_york",
        )

        automation_result = await automation.run()

        if automation_result.success:
            permit.status = PermitStatus.completed
            permit.acquired_at = datetime.now(UTC)
            permit.permit_number = automation_result.permit_number
            if automation_result.cost_cents is not None:
                permit.cost_cents = automation_result.cost_cents
            permit.error_message = None
            await permit.save(db)

            # Attach document if available
            if automation_result.document_bytes:
                await attach_permit_document(
                    db,
                    permit,
                    automation_result.document_bytes,
                    filename=f"{permit.permit_type}_permit_{permit.id}.pdf",
                )

            logger.info(
                "permit_automation_succeeded",
                permit_id=permit_id,
                permit_type=permit.permit_type,
                permit_number=permit.permit_number,
            )
            _state = str(permit.permit_type).replace("_", " ").title()
            _msg = f"{_state} permit acquired"
            if permit.permit_number:
                _msg += f" (#{permit.permit_number})"
            _msg += (
                ". Certificate attached to the vehicle's documents."
                if automation_result.document_bytes
                else "."
            )
            return {
                "success": True,
                "permit_number": permit.permit_number,
                "message": _msg,
            }
        else:
            # Check if we should retry with backup payment card
            if (
                payment_card
                and len(cards) > 1
                and "payment" in (automation_result.error or "").lower()
            ):
                logger.info(
                    "permit_automation_retrying_backup_card",
                    permit_id=permit_id,
                )
                # Try with backup card (explicitly flagged is_default_backup, else last card)
                backup_cards = [c for c in cards if c.is_default_backup]
                backup_card = backup_cards[0] if backup_cards else cards[-1]
                automation._payment_card = {
                    "card_number": backup_card.card_number_decrypted,
                    "expiry": backup_card.card_expiry_decrypted,
                    "cvv": backup_card.card_cvv_decrypted,
                    "card_holder_name": backup_card.card_holder_name or "",
                    **_billing_address_fields(
                        card_address=backup_card.billing_address,
                        card_city=backup_card.billing_city,
                        card_state=backup_card.billing_state,
                        card_zip=backup_card.billing_zip,
                        carrier_address=getattr(carrier, "address", "") or "",
                        carrier_city=getattr(carrier, "city", "") or "",
                        carrier_state=getattr(carrier, "state", "") or "",
                        carrier_zip=getattr(carrier, "zip_code", "") or "",
                    ),
                    "billing_email": backup_card.billing_email or "",
                    "billing_phone": backup_card.billing_phone or "",
                }
                retry_result = await automation.run()
                if retry_result.success:
                    permit.status = PermitStatus.completed
                    permit.acquired_at = datetime.now(UTC)
                    permit.permit_number = retry_result.permit_number
                    if retry_result.cost_cents is not None:
                        permit.cost_cents = retry_result.cost_cents
                    permit.error_message = None
                    await permit.save(db)
                    if retry_result.document_bytes:
                        await attach_permit_document(
                            db,
                            permit,
                            retry_result.document_bytes,
                            filename=f"{permit.permit_type}_permit_{permit.id}.pdf",
                        )
                    _state = str(permit.permit_type).replace("_", " ").title()
                    _msg = f"{_state} permit acquired"
                    if retry_result.permit_number:
                        _msg += f" (#{retry_result.permit_number})"
                    _msg += (
                        ". Certificate attached to the vehicle's documents."
                        if retry_result.document_bytes
                        else "."
                    )
                    return {
                        "success": True,
                        "permit_number": retry_result.permit_number,
                        "message": _msg,
                    }

            # Duplicate-enrollment: the vehicle is already active on the
            # portal — not a failure.  Sync the permit and dispatch the
            # document-fetch task to retrieve the existing certificate.
            if automation_result.error in ("duplicate_enrollment", "duplicate_vin"):
                from fleetmule_core.models.user import User
                from fleetmule_core.models.user_carrier_role import UserCarrierRole

                from src.utils.service_accounts import not_service_account

                permit.status = PermitStatus.synced
                permit.error_message = None
                permit.acquired_at = permit.acquired_at or datetime.now(UTC)
                permit.last_synced_at = datetime.now(UTC)
                await permit.save(db)

                # Resolve a user_id for the document upload attribution.
                # VehiclePermit carries no requesting-user field, so look up
                # the first carrier-member user (deterministic).  Falls back
                # to 0 (system-initiated). A service account is not a person to
                # attribute an upload to, so Molly is never "the first member".
                _ucr_stmt = (
                    select(UserCarrierRole.user_id)
                    .join(User, User.id == UserCarrierRole.user_id)
                    .where(
                        UserCarrierRole.carrier_id == permit.client_id,
                        not_service_account(),
                    )
                    .order_by(UserCarrierRole.user_id.asc())
                    .limit(1)
                )
                _ucr_result = await db.execute(_ucr_stmt)
                _fallback_user_id: int = _ucr_result.scalar_one_or_none() or 0

                get_permit_document_browser.delay(
                    permit.client_id,
                    str(permit.permit_type),
                    permit.vehicle_id,
                    _fallback_user_id,
                )

                logger.info(
                    "permit_automation_duplicate_enrollment_synced",
                    permit_id=permit_id,
                    permit_type=permit.permit_type,
                    error=automation_result.error,
                )
                _state = str(permit.permit_type).replace("_", " ").title()
                _msg = (
                    f"This vehicle already has an active {_state} permit. "
                    "Syncing the existing certificate to the vehicle's documents."
                )
                return {
                    "success": True,
                    "synced": True,
                    "permit_id": permit_id,
                    "message": _msg,
                }

            # Final failure
            permit.status = PermitStatus.failed
            permit.error_message = automation_result.error or automation_result.message
            permit.retry_count += 1
            await permit.save(db)
            await create_permit_failure_task(db, permit, permit.error_message)

            logger.warning(
                "permit_automation_failed",
                permit_id=permit_id,
                error=permit.error_message,
            )
            return {"success": False, "error": permit.error_message}


async def _mark_permit_failed(permit_id: int, error: str) -> None:
    """Mark a permit as permanently failed after max retries."""
    from fleetmule_core.models.permit import PermitStatus, VehiclePermit

    from src.services.permit_alert_service import create_permit_failure_task

    async with get_async_db() as db:
        permit = await db.get(VehiclePermit, permit_id)
        if permit:
            permit.status = PermitStatus.failed
            permit.error_message = f"Permanently failed after max retries: {error}"
            permit.retry_count += 1
            await permit.save(db)
            await create_permit_failure_task(db, permit, permit.error_message)


@app.task(
    name="src.workers.tasks.permit_automation.get_permit_document_browser",
    bind=True,
    # max_retries=0: do NOT auto-retry this task.
    #
    # The Oregon (and KY) flow enrolls the vehicle on an external portal
    # BEFORE polling for the PDF.  If Celery retried the task after a
    # transient failure (e.g. the RDS connection was closed during the long
    # poll loop), the whole function — including add_vehicle() — would run
    # again, producing a duplicate enrollment on the portal.  We confirmed
    # this happened in production (or_wmt_add_vehicle_cart_processed fired
    # 3×).  Users can safely re-click "Get Permit" to trigger a fresh task;
    # the portal's own duplicate-enrollment detection then routes to the
    # PDF-fetch branch instead of re-enrolling.
    max_retries=0,
    soft_time_limit=540,
    time_limit=600,
    queue="permits",
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def get_permit_document_browser(
    self,
    carrier_id: int,
    permit_type: str,
    vehicle_id: int,
    user_id: int,
    auto_retry: bool = False,
) -> dict:
    """Fetch permit document via Playwright browser automation (KY/OR/NM/NY).

    Never raises. A permit request that blows up unexpectedly still has to
    reach the operator as a sentence about their permit — letting the
    exception escape would mark the Celery task FAILURE and leave the UI with
    nothing but ``str(exception)`` to show, which is exactly how Playwright
    selector dumps used to end up in a toast.

    Args:
        auto_retry: True when this run is the scheduled second attempt at a
            request that already failed. It suppresses the "retry
            automatically" offer on any resulting failure, and is recorded on
            the engineering ticket.
    """
    task_id = getattr(self.request, "id", None)
    # Opened here, in the task's *synchronous* body, rather than inside any
    # one of the `run_async` calls below: `loop.create_task` copies the
    # context of the frame that calls it, so a scope opened out here is the
    # same mutable evidence object in all of them. Opened inside one of them, a
    # screenshot taken during the run would be gone by the time the failure
    # is reported from the next one. Every `run_async` in this task must sit
    # inside it — `tests/unit/test_permit_failure_proof_capture.py` enforces
    # that, including for calls that collect no evidence themselves.
    with capture_permit_run():
        # Claim the run record before any work and settle it in `finally`, at
        # the outermost frame of the task. Both matter: the caller that
        # dispatched this may not have created a row (the post-payment
        # re-fetch and the duplicate-enrollment resync dispatch straight from
        # a worker), and there are two ways out of the block below — a
        # handled failure and an unhandled one — so anything narrower leaves
        # runs stuck claiming to be running until they go stale.
        run_id = run_async(
            _open_run_record(
                carrier_id=carrier_id,
                permit_type=permit_type,
                vehicle_id=vehicle_id,
                user_id=user_id,
                task_id=task_id,
                auto_retry=auto_retry,
            )
        )
        # Stays `{}` if the task dies before either branch assigns it, which
        # `_close_run_record` reads as a failure — the only honest reading of
        # a run that produced no result at all.
        result: dict = {}
        try:
            try:
                raw = run_async(
                    _get_document_browser(
                        carrier_id,
                        permit_type,
                        vehicle_id,
                        user_id,
                        task_id=task_id,
                        auto_retry=auto_retry,
                    )
                )
            except Exception as exc:
                logger.error(
                    "permit_document_browser_task_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    vehicle_id=vehicle_id,
                    error=str(exc),
                    exc_info=True,
                )
                result = run_async(
                    _unexpected_failure_result(
                        exc,
                        carrier_id=carrier_id,
                        permit_type=permit_type,
                        vehicle_id=vehicle_id,
                        user_id=user_id,
                        task_id=task_id,
                        auto_retry=auto_retry,
                    )
                )
            else:
                result = run_async(
                    _finalize_permit_result(
                        raw,
                        carrier_id=carrier_id,
                        permit_type=permit_type,
                        vehicle_id=vehicle_id,
                        user_id=user_id,
                        task_id=task_id,
                        auto_retry=auto_retry,
                    )
                )
            return result
        finally:
            # Guarded here as well as inside `_close_run_record`: that function
            # cannot raise, but `run_async` can — Celery raises
            # SoftTimeLimitExceeded into whichever sync frame is executing, and
            # an exception escaping a `finally` replaces the real one with a
            # bookkeeping detail.
            try:
                run_async(_close_run_record(run_id, result))
            except Exception as exc:  # noqa: BLE001 — must not mask the result
                logger.warning(
                    "permit_run_record_close_dispatch_failed",
                    run_id=run_id,
                    error=type(exc).__name__,
                )


async def _open_run_record(
    *,
    carrier_id: int,
    permit_type: str,
    vehicle_id: int,
    user_id: int,
    task_id: str | None,
    auto_retry: bool,
) -> int | None:
    """Make sure this run has a record, and mark it running.

    Adopts the row the API created when the request came from a user, and
    creates one when it did not — the post-payment re-fetch and the
    duplicate-enrollment resync dispatch straight from a worker, and a run
    nobody recorded is a run the permit page cannot show.

    Never raises: a bookkeeping failure must not cost the carrier a permit.
    Returning ``None`` means this run goes unrecorded, which the caller
    tolerates.
    """
    from fleetmule_core.models.permit import PermitRunSource, PermitType

    from src.services.permit_run_service import (
        attach_task_id,
        get_run_by_task_id,
        mark_run_running,
        start_permit_run,
    )

    try:
        async with get_async_db() as db:
            run = await get_run_by_task_id(db, task_id) if task_id else None
            if run is None:
                # The second element says whether this call created the row.
                # It is ignored on purpose: when a request for this vehicle +
                # portal was already in flight, the task is running anyway —
                # it was dispatched before anything could stop it — so adopt
                # the existing row rather than opening a second one, and let
                # the outcome land on the run the UI is already showing.
                run, _created = await start_permit_run(
                    db,
                    carrier_id=carrier_id,
                    vehicle_id=vehicle_id,
                    permit_type=PermitType(permit_type),
                    source=PermitRunSource.system,
                    requested_by=user_id or None,
                    is_retry=auto_retry,
                )
            # Record the task id on any run that lacks one, not just a run we
            # just created: the API commits the row before dispatching, so a
            # write that fails between those two steps leaves a run the worker
            # can only be tied back to here.
            if task_id and not run.celery_task_id:
                await attach_task_id(db, run.id, task_id)
                await db.refresh(run)
            await mark_run_running(db, run)
            return run.id
    except Exception as exc:  # noqa: BLE001 — bookkeeping must not fail the run
        logger.warning(
            "permit_run_record_open_failed",
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            permit_type=permit_type,
            error=type(exc).__name__,
        )
        return None


async def _close_run_record(run_id: int | None, result: dict) -> None:
    """Land the run record on whatever the task actually produced.

    ``result`` is ``{}`` when the task died in a way that produced no result
    at all; that is a failure, and recording it as one is the whole point —
    the alternative is a row that claims to be running until it goes stale.

    Never raises, for the same reason as :func:`_open_run_record`, and because
    it runs from a ``finally`` where an exception would mask the real one.
    """
    if run_id is None:
        return

    from fleetmule_core.models.permit import PermitRun

    from src.services.permit_run_service import finish_permit_run

    success = bool(result) and result.get("success") is not False
    failure = result.get("failure") if isinstance(result.get("failure"), dict) else None

    try:
        async with get_async_db() as db:
            run = await db.get(PermitRun, run_id)
            if run is None:
                return
            await finish_permit_run(db, run, success=success, failure=failure)
    except Exception as exc:  # noqa: BLE001 — see docstring
        logger.warning(
            "permit_run_record_close_failed",
            run_id=run_id,
            error=type(exc).__name__,
        )


async def _unexpected_failure_result(
    exc: BaseException,
    *,
    carrier_id: int,
    permit_type: str,
    vehicle_id: int,
    user_id: int,
    task_id: str | None,
    auto_retry: bool,
) -> dict:
    """Turn an unhandled exception into the same shape a handled failure has.

    The portal clients classify what they can see; this covers everything they
    could not — a parser blowing up, a Playwright timeout raised outside a
    guarded call, a driver dying mid-run. The operator gets a clean summary
    and the engineering ticket gets the stack.
    """
    from fleetmule_core.integrations.permits.http_base import (
        classify_portal_exception,
    )

    portal_display = portal_display_name(permit_type)
    summary = classify_portal_exception(
        exc, portal_label=portal_display, operation_label="permit request"
    )
    return await _save_failure_proof(
        carrier_id=carrier_id,
        vehicle_id=vehicle_id,
        user_id=user_id,
        permit_type=permit_type,
        portal_name=portal_display,
        error=summary.category,
        message=summary.detail,
        proof_bytes=None,
        failure=summary.to_dict(),
        task_id=task_id,
        auto_retry=auto_retry,
    )


async def _finalize_permit_result(
    result: dict,
    *,
    carrier_id: int,
    permit_type: str,
    vehicle_id: int,
    user_id: int,
    task_id: str | None,
    auto_retry: bool,
) -> dict:
    """Settle everything that depends on how a permit run turned out.

    On success: drop any retry still queued for this vehicle+portal. The
    operator got the permit themselves, and letting a scheduled retry run an
    enrollment the portal has already accepted is how duplicate registrations
    happen.

    On failure: guarantee a complete failure summary. Most failures funnel
    through :func:`_save_failure_proof`, which already does this; a handful of
    branches return early with their own dict (the "enrolled but the PDF isn't
    ready yet" cases, say). Catching those here makes the contract the
    frontend relies on hold for *every* result — a failed run always carries
    ``failure.title``/``detail``/``portal_name`` and an explicit
    ``retry_eligible`` verdict, and engineering always hears about it once.
    """
    if not isinstance(result, dict):
        return result

    if result.get("success") is not False:
        try:
            from fleetmule_core.models.permit import PermitType

            from src.services.permit_retry_service import cancel_pending_retries_for

            async with get_async_db() as db:
                await cancel_pending_retries_for(
                    db,
                    carrier_id=carrier_id,
                    vehicle_id=vehicle_id,
                    permit_type=PermitType(permit_type),
                )
        except Exception as exc:  # noqa: BLE001 — cleanup must not fail the run
            logger.warning("permit_retry_supersede_failed", error=str(exc))
        return result

    portal_display = portal_display_name(permit_type)
    error_code = str(result.get("error") or "unknown")
    message = str(result.get("message") or "")

    failure = result.get("failure")
    if not isinstance(failure, dict):
        failure = _fallback_failure_summary(permit_type, error_code, message)
        result["failure"] = failure
    failure.setdefault("portal_name", portal_display)

    evidence = failure.setdefault("evidence", {})
    already_reported = isinstance(evidence, dict) and "linear_issue" in evidence
    if not already_reported:
        failure["retry_eligible"] = bool(failure.get("portal_issue")) and not auto_retry
        try:
            from src.services.permit_dev_alert_service import report_permit_failure

            # `db=None`: this function does not otherwise touch the database, so
            # opening a session here would exist solely to satisfy an unused
            # parameter — see `report_permit_failure`'s docstring.
            await report_permit_failure(
                None,
                source="automation",
                portal=permit_type,
                carrier_id=carrier_id,
                error_message=message,
                summary=failure,
                vehicle_id=vehicle_id,
                task_id=task_id,
                user_id=user_id,
                auto_retry=auto_retry,
            )
        except Exception as exc:  # noqa: BLE001 — reporting must not mask the failure
            logger.warning("permit_failure_linear_report_skipped", error=str(exc))

    # `failure`/`evidence` may now carry a presigned S3 screenshot URL (AWS
    # STS credentials) and a Linear issue reference — `report_permit_failure`
    # just wrote them in place for the dev-alert/Linear services, which is
    # the only place they belong. PERM-LEAK-02: nothing past this line may
    # carry them further — `result["failure"]` becomes this task's Celery
    # result (read verbatim by `get_permit_task_status`, and from there by
    # the web app and the AI agent), so it is replaced with the public view
    # here rather than relying on the API layer to catch it on the way out.
    from src.services.permit_failure_public import public_failure_view

    result["failure"] = public_failure_view(failure)
    return result


async def _get_document_browser(
    carrier_id: int,
    permit_type: str,
    vehicle_id: int,
    user_id: int,
    *,
    task_id: str | None = None,
    auto_retry: bool = False,
) -> dict:
    """Fetch permit document, auto-enrolling the vehicle if not found.

    Smart flow:
    1. Try ``get_permit_document(vin)`` to fetch an existing permit PDF.
    2. If the vehicle is not on the portal (returns ``None``):
       - **KY / OR** (free): call ``add_vehicle()`` then retry get.
       - **NY** ($1.50): run the full purchase automation (``run()``), which
         handles payment, then use the resulting document bytes.
       - **NM** ($10/yr): run the full Playwright enrollment automation
         (``run()``), which handles payment via TOTP + card, then use the
         resulting document bytes.
    3. Upload the PDF to S3 and create EntityDocument records.

    DB session lifetime
    -------------------
    The RDS idle-connection timeout is ~300 s.  The Oregon (and KY) PDF-poll
    loop can sleep for up to ~420 s (6 × 20/40/60/80/100/120 s).  Holding a
    single session open across that wait causes
    ``asyncpg.exceptions.InterfaceError: cannot call Transaction.rollback():
    the underlying connection is closed`` when we try to write results.

    Fix: split the session into two short-lived contexts:
      1. **Read phase** — open a session, load vehicle/credential/config/card
         data as plain Python dicts and primitive values, then CLOSE the
         session before any browser or sleep work begins.
      2. **Write phase** — after all browser work completes, open a FRESH
         session to persist the EntityDocument/EntityDocumentFile records.
    """
    import asyncio
    from datetime import date

    from fleetmule_core.integrations.s3 import get_s3_service
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.document import (
        EntityDocument,
        EntityDocumentFile,
        EntityType,
    )
    from fleetmule_core.models.driver import Vehicle
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential
    from src.services.permit_document_service import (
        supersede_existing_permit_documents,
    )
    from src.services.permit_document_types import canonical_permit_document_type

    # ------------------------------------------------------------------
    # Phase 1: Read all DB data we need, then close the session.
    # Nothing in this block sleeps or does browser I/O.
    # ------------------------------------------------------------------
    async with get_async_db() as db:
        # Load and validate the vehicle
        vehicle = await db.get(Vehicle, vehicle_id)
        if not vehicle or vehicle.client_id != carrier_id:
            logger.warning(
                "permit_document_browser_vehicle_not_found",
                carrier_id=carrier_id,
                vehicle_id=vehicle_id,
            )
            return {
                "success": False,
                "error": "vehicle_not_found",
                "message": "Vehicle not found",
            }
        if not vehicle.vin:
            logger.warning(
                "permit_document_browser_vehicle_no_vin",
                carrier_id=carrier_id,
                vehicle_id=vehicle_id,
            )
            return {
                "success": False,
                "error": "no_vin",
                "message": "Vehicle does not have a VIN",
            }

        # Validate portal-specific required fields before browser work.
        required = _PORTAL_REQUIRED_FIELDS.get(permit_type, [])
        missing = [f for f in required if not getattr(vehicle, f, None)]
        if missing:
            logger.warning(
                "permit_document_browser_missing_fields",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vehicle_id=vehicle_id,
                missing_fields=missing,
            )
            return {
                "success": False,
                "error": "missing_vehicle_fields",
                "message": _user_message(permit_type, "missing_vehicle_fields"),
                "missing_fields": missing,
            }

        # Load active CarrierPermitConfig
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config:
            logger.warning(
                "permit_document_browser_config_not_found",
                carrier_id=carrier_id,
                permit_type=permit_type,
            )
            return {
                "success": False,
                "error": "no_config",
                "message": f"No active permit config for '{permit_type}'",
            }

        # Load credential
        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            logger.warning(
                "permit_document_browser_credential_not_found",
                carrier_id=carrier_id,
                config_id=config.id,
            )
            return {
                "success": False,
                "error": "no_credential",
                "message": (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
            }

        # Load the carrier so we can fall back to its base state for the
        # vehicle's registered state when the vehicle record is missing one
        # (KY KYU enrollment requires a RegisteredState).
        from fleetmule_core.models.carrier import Carrier as Client

        carrier = await db.get(Client, carrier_id)

        # Resolve the registered (plate) state.  KY KYU's AddOutOfStateVehicle
        # form requires this field; an empty value triggers a
        # "State Registered is required" validation error.  Prefer the
        # vehicle's own plate state, then the carrier's base state.
        registered_state = (vehicle.license_plate_state or "").strip() or (
            getattr(carrier, "state", "") or ""
        ).strip()

        # Build common vehicle data dict for enrollment.
        # NOTE: Country must be "USA" (not "US") — the KY KYU form's
        # Country dropdown accepts only USA / Canada / Mexico.
        vehicle_data = {
            "VIN": vehicle.vin,
            "UnitNumber": vehicle.unit_number or "",
            "PlateNumber": vehicle.license_plate or "",
            "RegisteredState": registered_state,
            # Use the vehicle's GVWR (Gross Vehicle Weight Rating) when
            # available, then to a typical Class-8 combined gross weight.
            "CombinedGrossWeight": str(_parse_gvwr(vehicle.gvwr) or 80000),
            "Country": "USA",
            "ModelYear": str(vehicle.year or ""),
            "Make": vehicle.make or "",
            "BodyClass": vehicle.body_class or "",
            "EngineType": vehicle.engine_type or "",
            "OdometerMiles": str(vehicle.odometer_miles or ""),
        }

        # Capture plain values from ORM objects so we don't need the session
        # alive during browser work.
        vehicle_vin = vehicle.vin
        vehicle_license_plate = vehicle.license_plate or ""
        vehicle_license_plate_state = vehicle.license_plate_state or ""
        vehicle_unit_number = vehicle.unit_number or ""
        vehicle_year = vehicle.year
        vehicle_make = vehicle.make or ""
        vehicle_model = vehicle.model or ""
        vehicle_number_of_axles = vehicle.number_of_axles
        vehicle_is_owned = vehicle.is_owned
        vehicle_fuel_type = vehicle.fuel_type or "Diesel"
        vehicle_unloaded_weight_lbs = vehicle.unloaded_weight_lbs
        vehicle_gvwr = vehicle.gvwr

        cred_username = credential.username
        cred_password = credential.password
        cred_totp_secret = credential.totp_secret
        cred_notes = credential.notes or ""
        # NY OSCAR's NYS Tax ID lives on the dedicated secondary_identifier
        # column; fall back to the legacy notes convention for older rows.
        cred_nys_tax_id = credential.secondary_identifier or cred_notes
        config_data = config.config_data or {}

        carrier_state = getattr(carrier, "state", "") or ""
        carrier_address = getattr(carrier, "address", "") or ""
        carrier_city = getattr(carrier, "city", "") or ""
        carrier_zip_code = getattr(carrier, "zip_code", "") or ""

        # Pre-load payment cards for portals that need them (NY, NM, CA CTC).
        # Capture decrypted values immediately — the model properties may
        # require the session; capture before it closes.
        _payment_cards_raw: list[dict] = []
        if permit_type in ("new_york", "new_mexico", "california_ctc"):
            cards = await _load_carrier_permit_cards(db, carrier_id)
            for c in cards:
                _payment_cards_raw.append(
                    {
                        "card_number": c.card_number_decrypted,
                        "card_expiry": c.card_expiry_decrypted,
                        "card_cvv": c.card_cvv_decrypted,
                        "card_holder_name": c.card_holder_name,
                        "billing_address": c.billing_address,
                        "billing_city": c.billing_city,
                        "billing_state": c.billing_state,
                        "billing_zip": c.billing_zip,
                        "billing_email": c.billing_email or "",
                        "billing_phone": c.billing_phone or "",
                        "is_default_backup": c.is_default_backup,
                    }
                )
    # --- session is now CLOSED; no DB connection held from here on ---

    # ------------------------------------------------------------------
    # Phase 2: All browser + portal work — no DB session open.
    # ------------------------------------------------------------------

    # Track whether we had to enroll
    action = "fetched"
    pdf_bytes: bytes | None = None
    # Proof-of-enrollment artifact captured from the portal when a
    # structured certificate/permit cannot be retrieved.  Per product
    # requirement, the Get Permit flow must never come back empty-handed
    # after a successful enrollment — we attach this proof as a fallback.
    # NY yields a PNG confirmation screenshot; OR yields a rendered PDF of
    # the vehicle-inventory page.
    proof_bytes: bytes | None = None
    proof_content_type: str = "image/png"
    proof_ext: str = "png"

    # Failure info captured during portal work; written to DB in phase 3.
    # Tuple: (error_code, message, screenshot_bytes, content_type) or None.
    _failure_info: tuple[str, str, bytes | None, str] | None = None
    # Structured, user-facing failure summary (from the portal client) paired
    # with _failure_info so the frontend can show a specific failure modal.
    _failure_summary: dict | None = None

    # Kentucky and Oregon use BaseHTTPPermitClient subclasses with a
    # different constructor than the BasePermitAutomation classes.
    if permit_type == "kentucky":
        from fleetmule_core.integrations.permits.kentucky import KentuckyKYUClient

        from src.settings import get_settings

        settings = get_settings()
        capsolver_key = settings.CAPSOLVER_API_KEY.get_secret_value()
        ky_config_data = {**config_data}
        if capsolver_key:
            ky_config_data["capsolver_api_key"] = capsolver_key
        portal_client = KentuckyKYUClient(
            username=cred_username,
            password=cred_password,
            config_data=ky_config_data,
        )
        cache = await _get_cookie_cache()
        try:
            await portal_client.ensure_session(
                cookie_cache=cache,
                carrier_id=carrier_id,
                portal_name=permit_type,
            )
        except Exception as login_exc:
            logger.warning(
                "permit_document_browser_login_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(login_exc),
            )
            ky_login_shot = getattr(portal_client, "_last_login_screenshot", None)
            # The KY client raises PermitLoginError carrying a structured
            # summary (specific stage that failed + suggested action) — surface
            # it so the user gets a precise failure modal.
            _login_summary = getattr(login_exc, "summary", None)
            if _login_summary is not None:
                _failure_summary = _login_summary.to_dict()
                _ky_err = _login_summary.category
                _ky_msg = _login_summary.detail
            else:
                _ky_err = (
                    "kyid_setup_required"
                    if "KENTUCKY_KYID_SETUP_REQUIRED" in str(login_exc)
                    else "login_failed"
                )
                _ky_msg = _user_message(permit_type, _ky_err)
            _failure_info = (
                _ky_err,
                _ky_msg,
                ky_login_shot,
                "image/png",
            )
        finally:
            if cache and hasattr(cache, "_redis"):
                await cache._redis.aclose()

        if _failure_info is None:
            pdf_bytes = await portal_client.get_permit_document(vehicle_vin)

            # Auto-enroll if vehicle not found on portal
            if not pdf_bytes:
                logger.info(
                    "permit_document_browser_auto_enroll_starting",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    vin=vehicle_vin,
                )
                try:
                    op_result = await portal_client.add_vehicle(vehicle_data)
                except Exception as enroll_exc:
                    op_result = _enrollment_exception_result(
                        enroll_exc, portal_client, permit_type
                    )
                if op_result.success:
                    logger.info(
                        "permit_document_browser_auto_enroll_succeeded",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                    )
                    action = "enrolled_and_fetched"
                    pdf_bytes = await portal_client.get_permit_document(vehicle_vin)
                else:
                    # If the portal says "already registered", the vehicle IS on
                    # the portal — retry fetching the PDF instead of failing.
                    # KY's add_vehicle reports an existing VIN as "duplicate_vin";
                    # accept both that and the generic "duplicate_enrollment".
                    if op_result.error in ("duplicate_enrollment", "duplicate_vin"):
                        logger.info(
                            "permit_document_browser_ky_duplicate_retrying_pdf",
                            carrier_id=carrier_id,
                            vin=vehicle_vin,
                        )
                        for retry_i, wait_s in enumerate([10, 20, 30], start=1):
                            await asyncio.sleep(wait_s)
                            pdf_bytes = await _poll_permit_document(
                                portal_client, vehicle_vin
                            )
                            if pdf_bytes:
                                logger.info(
                                    "permit_document_browser_ky_duplicate_pdf_found",
                                    carrier_id=carrier_id,
                                    vin=vehicle_vin,
                                    retry=retry_i,
                                )
                                action = "enrolled_and_fetched"
                                break
                        if not pdf_bytes:
                            return {
                                "success": False,
                                "error": "enrolled_but_no_pdf",
                                "message": "Vehicle is already registered on KY KYU but the permit PDF could not be downloaded. Try again in a few minutes.",
                            }
                    else:
                        logger.warning(
                            "permit_document_browser_auto_enroll_failed",
                            carrier_id=carrier_id,
                            vin=vehicle_vin,
                            error=op_result.error or op_result.message,
                        )
                        # Carry the portal's specific failure summary (e.g. the
                        # exact validation messages) so the user sees a precise
                        # modal rather than the generic enrollment_failed text.
                        _op_failure = getattr(op_result, "failure", None)
                        if _op_failure is not None:
                            _failure_summary = _op_failure.to_dict()
                        _failure_info = _enrollment_failure_info(op_result, permit_type)

    elif permit_type == "oregon":
        from fleetmule_core.integrations.permits.oregon_wmt import OregonWMTClient

        portal_client = OregonWMTClient(
            username=cred_username,
            password=cred_password,
            config_data=config_data,
        )
        # Use the known unit number for ALL PDF lookups — the VIN search
        # on the vehicle list page is unreliable (DataTables filter can
        # miss recently-enrolled vehicles), so passing unit_number
        # bypasses that lookup and goes straight to Reprint Documents.
        known_unit = vehicle_data.get("UnitNumber", "")
        try:
            pdf_bytes = await portal_client.get_permit_document(
                vehicle_vin, unit_number=known_unit or None
            )
        except Exception as login_exc:
            logger.warning(
                "permit_document_browser_login_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(login_exc),
            )
            # The Oregon client raises PermitLoginError / PermitOperationError
            # carrying a structured summary (which stage failed + suggested
            # action) — surface it so the user gets a precise failure modal
            # instead of the generic "login_failed" text.
            _login_summary = getattr(login_exc, "summary", None)
            if _login_summary is not None:
                _failure_summary = _login_summary.to_dict()
                _or_err = _login_summary.category
                _or_msg = _login_summary.detail
            else:
                # Nothing classified it, so classify it here rather than
                # falling back to "login_failed" — telling the operator to
                # check their password when the portal actually timed out
                # sends them after the wrong thing.
                from fleetmule_core.integrations.permits.http_base import (
                    classify_portal_exception,
                )

                _or_summary = classify_portal_exception(
                    login_exc,
                    portal_label=portal_display_name("oregon"),
                    operation_label="permit document download",
                )
                _failure_summary = _or_summary.to_dict()
                _or_err = _or_summary.category
                _or_msg = _or_summary.detail
            _failure_info = (
                _or_err,
                _or_msg,
                getattr(portal_client, "_last_failure_screenshot", None)
                or getattr(portal_client, "_last_login_screenshot", None),
                "image/png",
            )

        # Auto-enroll if vehicle not found on portal
        if _failure_info is None and not pdf_bytes:
            # Use the vehicle's actual plate data for enrollment.
            # The Oregon WMT code in fleetmule-core selects enrollment
            # type O (proper WMT) when plate + state are present, and
            # falls back to type T (temporary) when they are absent.
            # Previously, this code cleared PlateNumber/RegisteredState
            # to force Type-T, but that caused "enrolled_but_no_pdf"
            # failures because temporary documents don't appear in
            # Vehicle Inquiry.
            known_unit = vehicle_data.get("UnitNumber", "")
            logger.info(
                "permit_document_browser_auto_enroll_starting",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vin=vehicle_vin,
            )
            try:
                op_result = await portal_client.add_vehicle(vehicle_data)
            except Exception as enroll_exc:
                op_result = _enrollment_exception_result(
                    enroll_exc, portal_client, permit_type
                )
            if op_result.success:
                logger.info(
                    "permit_document_browser_auto_enroll_succeeded",
                    carrier_id=carrier_id,
                    vin=vehicle_vin,
                    enroll_message=op_result.message,
                )
                action = "enrolled_and_fetched"
                # Fast path: add_vehicle now captures the permit document
                # straight off the post-checkout "Transaction Result(s)"
                # receipt, which links it immediately. When present, use it
                # directly and skip the slow propagation-wait retry loop.
                receipt_pdf = getattr(op_result, "document_bytes", None)
                if receipt_pdf:
                    logger.info(
                        "permit_document_browser_pdf_from_receipt",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                        size=len(receipt_pdf),
                    )
                    pdf_bytes = receipt_pdf
                # Otherwise wait for the portal to propagate the enrollment
                # before fetching the PDF.  Oregon TOL has a lag between cart
                # checkout and document availability — in production this
                # can take 10+ minutes.
                #
                # Total sleep budget: 60+90+120+120+120+120+120+120 = 870 s (~14.5 min).
                # The DB session was closed before entering this block so
                # RDS idle-connection timeout cannot kill us mid-wait.
                for attempt in range(8):
                    if pdf_bytes:
                        break
                    wait_secs = min(60 + 30 * attempt, 120)
                    logger.info(
                        "permit_document_browser_pdf_retry_wait",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                        attempt=attempt + 1,
                        wait_secs=wait_secs,
                    )
                    await asyncio.sleep(wait_secs)
                    pdf_bytes = await _poll_permit_document(
                        portal_client,
                        vehicle_vin,
                        unit_number=known_unit or None,
                    )
                    if pdf_bytes:
                        logger.info(
                            "permit_document_browser_pdf_found_after_retry",
                            carrier_id=carrier_id,
                            vin=vehicle_vin,
                            attempt=attempt + 1,
                        )
                        break
                # Temporary Enrollment doc not propagated yet — capture a
                # proof-of-enrollment PDF of the vehicle inventory so the
                # Get Permit flow always attaches an artifact.
                if not pdf_bytes:
                    proof_pdf = await _poll_inventory_proof(
                        portal_client, vehicle_vin, unit_number=known_unit or None
                    )
                    if proof_pdf:
                        proof_bytes = proof_pdf
                        proof_content_type = "application/pdf"
                        proof_ext = "pdf"
            elif op_result.error == "duplicate_enrollment":
                # Vehicle IS on the portal — the initial VIN search
                # failed but the enrollment form detected a duplicate.
                # Retry PDF fetch with the known unit number to bypass
                # the broken VIN search.  When the portal client resolved the
                # vehicle's actual Unit Number (e.g. via the VIN-conflict
                # lookup), prefer it over the local UnitNumber.
                resolved_unit = (op_result.data or {}).get("unit_number")
                dup_unit = resolved_unit or known_unit
                logger.info(
                    "permit_document_browser_duplicate_retry",
                    carrier_id=carrier_id,
                    vin=vehicle_vin,
                    unit_number=dup_unit,
                    message=op_result.message,
                )
                action = "already_enrolled_fetched"
                for attempt in range(8):
                    wait_secs = min(60 + 30 * attempt, 120)
                    logger.info(
                        "permit_document_browser_pdf_retry_wait",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                        attempt=attempt + 1,
                        wait_secs=wait_secs,
                    )
                    await asyncio.sleep(wait_secs)
                    pdf_bytes = await _poll_permit_document(
                        portal_client,
                        vehicle_vin,
                        unit_number=dup_unit or None,
                    )
                    if pdf_bytes:
                        logger.info(
                            "permit_document_browser_pdf_found_after_retry",
                            carrier_id=carrier_id,
                            vin=vehicle_vin,
                            attempt=attempt + 1,
                        )
                        break
                # Capture an inventory proof PDF if the formal document is
                # still unavailable on an already-enrolled vehicle.
                if not pdf_bytes:
                    proof_pdf = await _poll_inventory_proof(
                        portal_client, vehicle_vin, unit_number=dup_unit or None
                    )
                    if proof_pdf:
                        proof_bytes = proof_pdf
                        proof_content_type = "application/pdf"
                        proof_ext = "pdf"
            elif op_result.error in (
                "cart_empty_after_enroll",
                "cart_checkout_unavailable",
                "cart_checkout_failed",
                "step2_validation_failed",
            ):
                # Enrollment wizard didn't complete — return a
                # specific error so the frontend can show a useful
                # message.
                logger.warning(
                    "permit_document_browser_auto_enroll_incomplete",
                    carrier_id=carrier_id,
                    vin=vehicle_vin,
                    error=op_result.error,
                    message=op_result.message,
                )
                _code = (
                    op_result.error
                    if op_result.error in _CLEAN_MESSAGES
                    else "enrollment_failed"
                )
                _flash = (
                    op_result.message if _is_clean_message(op_result.message) else None
                )
                _failure_info = (
                    op_result.error,
                    _user_message(permit_type, _code, portal_flash=_flash),
                    getattr(op_result, "screenshot_bytes", None),
                    "image/png",
                )
                # Carry the portal's specific failure summary so the user sees
                # a precise modal rather than the generic enrollment text.
                _op_failure = getattr(op_result, "failure", None)
                if _op_failure is not None:
                    _failure_summary = _op_failure.to_dict()
            else:
                logger.warning(
                    "permit_document_browser_auto_enroll_failed",
                    carrier_id=carrier_id,
                    vin=vehicle_vin,
                    error=op_result.error or op_result.message,
                )
                _op_failure = getattr(op_result, "failure", None)
                if _op_failure is not None:
                    _failure_summary = _op_failure.to_dict()
                _failure_info = _enrollment_failure_info(op_result, permit_type)

    elif permit_type == "california_ctc":
        # CA CTC get-document mirrors the list-vehicle flow: log in, open the
        # fleet grid, find the row by VIN, and act on its "Compliance Status".
        #   - Compliant      → download the Compliance Certificate PDF.
        #   - Non-Compliant  → read the reasons from the details modal and
        #                      return them to the user (no document); a
        #                      "Past Due Fee" reason is payable online.
        #   - Not on portal  → register the vehicle (acquisition automation).
        from fleetmule_core.integrations.permits.california_ctc_http import (
            CaliforniaCTCClient,
        )

        ctc_client = CaliforniaCTCClient(
            username=cred_username,
            password=cred_password,
            config_data=config_data,
            totp_secret=cred_totp_secret,
        )

        doc_result = None
        try:
            doc_result = await ctc_client.get_compliance_document(vehicle_vin)
        except Exception as portal_exc:
            # Any browser-side failure here — a login RuntimeError (the Okta flow
            # never reached the dashboard), a Playwright navigation TimeoutError
            # (portal down/slow), or an unexpected selector error — must degrade
            # to a structured failure modal rather than crashing the task with
            # raw exception text.
            logger.warning(
                "permit_document_browser_ctc_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(portal_exc),
            )
            # Classify the failure into a structured summary so the user sees a
            # precise modal (with a "California DMV CTC portal has some issues
            # now" banner for a sign-in/portal problem) instead of a generic
            # toast.  Prefer any summary the exception already carries.
            from fleetmule_core.integrations.permits.california_ctc_failures import (
                ca_ctc_failure_summary,
            )

            _ctc_summary = getattr(
                portal_exc, "summary", None
            ) or ca_ctc_failure_summary("login_or_session_error", str(portal_exc))
            _failure_summary = _ctc_summary.to_dict()
            _failure_info = (
                _ctc_summary.category,
                _ctc_summary.detail,
                None,
                "image/png",
            )

        if _failure_info is None and doc_result is not None:
            if doc_result.status == "compliant":
                pdf_bytes = doc_result.document_bytes
                action = "fetched"
                if not pdf_bytes:
                    # Compliant on the portal, but the certificate download
                    # itself failed — surface a retryable error.
                    _failure_info = (
                        "enrolled_but_no_pdf",
                        (
                            "This vehicle is compliant on California CTC but "
                            "the certificate could not be downloaded. Please "
                            "try again in a few minutes."
                        ),
                        None,
                        "image/png",
                    )
            elif doc_result.status == "non_compliant":
                # Surface the portal's reasons so the frontend can show the
                # "Compliance Status Details" to the user.  When a past-due fee
                # is among them, ``can_proceed_payment`` lets the UI offer a
                # "Proceed payment" button.
                #
                # The "Proceed payment" action dispatches the
                # ``pay_ctc_past_due_fee`` task (see below) — it is NOT auto-run
                # here, because get-document is a read operation and paying
                # charges the carrier's card.  The user must confirm first.
                reasons = doc_result.reasons
                logger.info(
                    "permit_document_browser_ctc_non_compliant",
                    carrier_id=carrier_id,
                    vehicle_id=vehicle_id,
                    vin=vehicle_vin,
                    reasons=reasons,
                    can_proceed_payment=doc_result.can_proceed_payment,
                )
                reasons_text = "; ".join(reasons) if reasons else "Non-compliant"
                return {
                    "success": False,
                    "error": "non_compliant",
                    "message": (
                        "This vehicle is non-compliant on California CTC: "
                        f"{reasons_text}."
                    ),
                    "reasons": reasons,
                    "can_proceed_payment": doc_result.can_proceed_payment,
                    # Carried as a failure summary too, so the result modal can
                    # show the portal's reasons wherever the operator happens
                    # to be — this is a finding about their vehicle, not a
                    # broken automation, so no portal-issue banner and no
                    # retry offer: waiting 30 minutes fixes nothing.
                    "failure": {
                        "title": ("This vehicle is not compliant with California CTC"),
                        "detail": (
                            "The California CTC portal lists this vehicle as "
                            "non-compliant, so it will not issue a compliance "
                            "certificate until the reasons below are cleared."
                        ),
                        "category": "non_compliant",
                        "suggested_action": (
                            "Clear the reasons listed below on the California "
                            "CTC portal, then fetch the certificate again."
                        ),
                        "portal_issue": None,
                        "portal_name": portal_display_name("california_ctc"),
                        "retry_eligible": False,
                        "evidence": {
                            "reasons": reasons,
                            "can_proceed_payment": doc_result.can_proceed_payment,
                        },
                    },
                }
            elif doc_result.status == "not_found":
                # Vehicle is not on the CTC portal — register it.  Acquisition
                # fees are variable (read from the portal payment page), so a
                # payment card is required.
                logger.info(
                    "permit_document_browser_auto_enroll_starting",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    vin=vehicle_vin,
                )
                if not _payment_cards_raw:
                    logger.warning(
                        "permit_document_browser_no_payment_card",
                        carrier_id=carrier_id,
                        permit_type=permit_type,
                    )
                    return {
                        "success": False,
                        "error": "no_payment_card",
                        "message": _user_message(permit_type, "no_payment_card"),
                    }

                # Register the vehicle on the CTC fleet via the proven wizard
                # flow (CaliforniaCTCClient.add_vehicle) — the same client we
                # already used for get_compliance_document.  The legacy
                # CaliforniaCTCPermitAutomation selectors are placeholders that
                # don't match the real portal (it hangs after login), so we
                # drive the actual fleet-information / Kendo-grid wizard instead.
                add_vehicle_data = {
                    "VIN": vehicle_vin,
                    "UnitNumber": vehicle_unit_number,
                    "PlateNumber": vehicle_license_plate,
                    "RegisteredState": vehicle_license_plate_state,
                    # Use the vehicle's GVWR (Gross Vehicle Weight Rating) when
                    # available, falling back to Class-8 combined gross weight.
                    "CombinedGrossWeight": str(_parse_gvwr(vehicle_gvwr) or 80000),
                    "Country": "US",
                    "ModelYear": str(vehicle_year or ""),
                    "Make": vehicle_make,
                }
                add_result = await ctc_client.add_vehicle(add_vehicle_data)
                if not add_result.success:
                    logger.warning(
                        "permit_document_browser_auto_enroll_failed",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                        error=add_result.error,
                    )
                    _ctc_code = (
                        add_result.error
                        if add_result.error in _CLEAN_MESSAGES
                        else "enrollment_failed"
                    )
                    _ctc_flash = (
                        add_result.message
                        if _is_clean_message(add_result.message)
                        else None
                    )
                    _failure_info = (
                        _ctc_code,
                        _user_message(permit_type, _ctc_code, portal_flash=_ctc_flash),
                        add_result.screenshot_bytes,
                        "image/png",
                    )
                    # Carry the portal's specific failure summary so the user
                    # sees a precise modal (portal-issue banner vs. a data fix)
                    # rather than the generic enrollment text.
                    _ctc_failure = getattr(add_result, "failure", None)
                    if _ctc_failure is not None:
                        _failure_summary = _ctc_failure.to_dict()
                else:
                    # Vehicle registered.  A newly-added vehicle is non-compliant
                    # until its compliance fee is paid, so chain the pay task —
                    # it pays the fee with the configured card and then
                    # re-fetches the now-available certificate (behavior #1:
                    # register → pay → get document).
                    logger.info(
                        "permit_document_browser_auto_enroll_succeeded",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                    )
                    # Delay the fee payment so the CTC portal has time to
                    # finish registering the just-added vehicle — the past-due
                    # fee isn't payable until the vehicle is fully propagated.
                    app.send_task(
                        "src.workers.tasks.permit_automation.pay_ctc_past_due_fee",
                        args=[carrier_id, vehicle_id, user_id],
                        queue="permits",
                        countdown=30,
                    )
                    return {
                        "success": True,
                        "message": (
                            "Vehicle registered on California CTC. Paying the "
                            "compliance fee with the configured card and fetching "
                            "the certificate now — it will appear on the vehicle "
                            "shortly."
                        ),
                        "error": None,
                    }

    else:
        # All other browser portals use BasePermitAutomation subclasses
        automation_class = _get_automation_class(permit_type)
        if automation_class is None:
            return {
                "success": False,
                "error": "no_automation_class",
                "message": f"No browser automation class for permit type '{permit_type}'",
            }

        if permit_type == "new_york":
            # NY OSCAR login: USDOT (cred_username), NYS Tax ID
            # (cred_nys_tax_id), and Password (cred_password).
            automation = automation_class(
                portal_url="",
                username=cred_username,
                password=cred_password,
                carrier_info={
                    "usdot": cred_username,
                    "usdot_number": cred_username,
                    "nys_tax_id": cred_nys_tax_id,
                },
                # NY OSCAR runs headed for now.
                headless=False,
            )
        else:
            automation = automation_class(
                portal_url="",
                username=cred_username,
                password=cred_password,
                totp_secret=cred_totp_secret,
            )

        # Run browser automation to fetch the permit document PDF
        try:
            pdf_bytes = await automation.get_permit_document(vehicle_vin)
        except Exception as exc:
            logger.warning(
                "permit_document_browser_get_document_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vin=vehicle_vin,
                error=str(exc),
            )
            pdf_bytes = None

        if not pdf_bytes and permit_type == "new_york":
            logger.info(
                "permit_document_browser_auto_enroll_starting",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vin=vehicle_vin,
            )
            if not _payment_cards_raw:
                logger.warning(
                    "permit_document_browser_no_payment_card",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                )
                return {
                    "success": False,
                    "error": "no_payment_card",
                    "message": "Vehicle not found on NY OSCAR. A payment card is required to purchase a HUT credential ($1.50/truck). Add one in Permits settings.",
                }

            # Resolve registration/title state.  OSCAR's Title State and
            # Plate Jurisdiction selects are required and keyed by 2-letter
            # code, so normalize ("New York"/"new york"/"N.Y." → "NY"); fall
            # back to the carrier base state when the vehicle has no plate state.
            from fleetmule_core.integrations.permits.us_states import (
                normalize_permit_state,
            )

            ny_reg_state = normalize_permit_state(
                vehicle_license_plate_state.strip() or carrier_state.strip()
            )

            payment_card = {
                "card_number": _payment_cards_raw[0]["card_number"],
                "card_expiry": _payment_cards_raw[0]["card_expiry"],
                "card_cvv": _payment_cards_raw[0]["card_cvv"],
                "card_holder_name": _payment_cards_raw[0]["card_holder_name"],
                **_billing_address_fields(
                    card_address=_payment_cards_raw[0]["billing_address"],
                    card_city=_payment_cards_raw[0]["billing_city"],
                    card_state=_payment_cards_raw[0]["billing_state"],
                    card_zip=_payment_cards_raw[0]["billing_zip"],
                    carrier_address=carrier_address,
                    carrier_city=carrier_city,
                    carrier_state=carrier_state,
                    carrier_zip=carrier_zip_code,
                ),
            }

            # Build vehicle_info for the NY purchase wizard.
            # Vehicle type "TT" = Tractor (OSCAR code).  "TK" (Truck) would
            # require a mandatory sub-type dropdown on the portal.
            ny_vehicle_info = {
                "vin": vehicle_vin,
                "license_plate": vehicle_license_plate,
                "registration_state": ny_reg_state,
                "year": str(vehicle_year) if vehicle_year else "",
                "vehicle_type": "TT",
                "num_axles": str(vehicle_number_of_axles or 5),
                "gross_weight": "80000",
                "interstate": True,
                "for_hire": False,
                "owned": vehicle_is_owned if vehicle_is_owned is not None else True,
                # Vehicle Details page fields (discovered 2026-05-17)
                "make": vehicle_make,
                "fuel_type": vehicle_fuel_type,
                # OSCAR's Vehicle Details page REQUIRES Unloaded Weight; an
                # empty value stalls enrollment ("Enter Unloaded Weight").
                # Fall back to a typical Class-8 tractor unloaded weight
                # when the vehicle record doesn't have one.
                "unloaded_weight": (
                    str(vehicle_unloaded_weight_lbs)
                    if vehicle_unloaded_weight_lbs
                    else "18000"
                ),
            }

            purchase_automation = automation_class(
                portal_url="",
                username=cred_username,
                password=cred_password,
                vehicle_info=ny_vehicle_info,
                carrier_info={
                    "usdot": cred_username,
                    "usdot_number": cred_username,
                    "nys_tax_id": cred_nys_tax_id,
                },
                payment_card=payment_card,
                # NY OSCAR runs headed for now.
                headless=False,
            )
            purchase_result = await purchase_automation.run()
            if purchase_result.success:
                logger.info(
                    "permit_document_browser_auto_enroll_succeeded",
                    carrier_id=carrier_id,
                    vin=vehicle_vin,
                    permit_number=purchase_result.permit_number,
                    cost_cents=purchase_result.cost_cents,
                )
                action = "enrolled_and_fetched"
                # Use the document bytes from the purchase flow directly
                pdf_bytes = purchase_result.document_bytes
                # Keep the confirmation screenshot (PNG) as a proof
                # fallback in case the certificate PDF cannot be downloaded.
                if purchase_result.screenshot_bytes:
                    proof_bytes = purchase_result.screenshot_bytes
                    proof_content_type = "image/png"
                    proof_ext = "png"
                if not pdf_bytes:
                    # Fallback: re-fetch from View/Print page
                    pdf_bytes = await automation.get_permit_document(vehicle_vin)
            else:
                # If OSCAR says "already exists" (duplicate_enrollment), the
                # vehicle IS enrolled — retry fetching the PDF from the
                # View/Print page instead of declaring failure.
                if purchase_result.error == "duplicate_enrollment":
                    logger.info(
                        "permit_document_browser_ny_duplicate_retrying_pdf",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                    )
                    for retry_i, wait_s in enumerate([10, 20, 30], start=1):
                        await asyncio.sleep(wait_s)
                        pdf_bytes = await automation.get_permit_document(vehicle_vin)
                        if pdf_bytes:
                            logger.info(
                                "permit_document_browser_ny_duplicate_pdf_found",
                                carrier_id=carrier_id,
                                vin=vehicle_vin,
                                retry=retry_i,
                            )
                            action = "enrolled_and_fetched"
                            break
                    if not pdf_bytes:
                        return {
                            "success": False,
                            "error": "enrolled_but_no_pdf",
                            "message": "Vehicle is enrolled on NY OSCAR but the credential PDF could not be downloaded. Try again in a few minutes.",
                            # Attach a structured failure so the frontend opens
                            # the Get Permit result modal (with a portal-issue
                            # banner) instead of a bare toast — the vehicle IS
                            # enrolled; only the PDF is held up on OSCAR's side.
                            "failure": {
                                "title": "Vehicle is enrolled on New York OSCAR, but the credential PDF isn't ready yet",
                                "detail": "The vehicle is enrolled on NY OSCAR (the HUT certificate exists), but the OSCAR portal has not made the certificate PDF available for download yet. This is timing on the portal side, not a problem with the vehicle's data.",
                                "category": "document_not_ready",
                                "suggested_action": "Wait a few minutes and try Get Permit again — the certificate usually becomes available shortly after enrollment.",
                                "portal_issue": "New York OSCAR portal has some issues now",
                                "evidence": {"error_code": "enrolled_but_no_pdf"},
                            },
                        }
                else:
                    logger.warning(
                        "permit_document_browser_auto_enroll_failed",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                        error=purchase_result.error,
                    )
                    _ny_code = (
                        purchase_result.error
                        if purchase_result.error in _CLEAN_MESSAGES
                        else "enrollment_failed"
                    )
                    _ny_flash = (
                        purchase_result.message
                        if _is_clean_message(purchase_result.message)
                        else None
                    )
                    _failure_info = (
                        _ny_code,
                        _user_message(permit_type, _ny_code, portal_flash=_ny_flash),
                        purchase_result.screenshot_bytes,
                        "image/png",
                    )
                    # Structured, user-facing failure summary (mirrors New
                    # Mexico/Oregon): lets the Get Permit modal distinguish a
                    # New York OSCAR portal-side problem (portal_issue banner)
                    # from a credential/data/validation issue the operator can
                    # fix.
                    if purchase_result.failure is not None:
                        _failure_summary = purchase_result.failure.to_dict()

        elif not pdf_bytes and permit_type == "new_mexico":
            # NM auto-enrollment: $10/yr per vehicle — use Playwright automation
            logger.info(
                "permit_document_browser_auto_enroll_starting",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vin=vehicle_vin,
            )
            if not _payment_cards_raw:
                logger.warning(
                    "permit_document_browser_no_payment_card",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                )
                return {
                    "success": False,
                    "error": "no_payment_card",
                    "message": _user_message(permit_type, "no_payment_card"),
                }

            nm_payment_card = {
                "card_number": _payment_cards_raw[0]["card_number"],
                "expiry": _payment_cards_raw[0]["card_expiry"],
                "cvv": _payment_cards_raw[0]["card_cvv"],
                "card_holder_name": _payment_cards_raw[0].get("card_holder_name", ""),
                **_billing_address_fields(
                    card_address=_payment_cards_raw[0]["billing_address"],
                    card_city=_payment_cards_raw[0]["billing_city"],
                    card_state=_payment_cards_raw[0]["billing_state"],
                    card_zip=_payment_cards_raw[0]["billing_zip"],
                    carrier_address=carrier_address,
                    carrier_city=carrier_city,
                    carrier_state=carrier_state,
                    carrier_zip=carrier_zip_code,
                ),
                "billing_email": _payment_cards_raw[0].get("billing_email") or "",
                "billing_phone": _payment_cards_raw[0].get("billing_phone") or "",
            }

            # Add CAPSolver key for Cloudflare Turnstile solving on GovHub payment
            from src.settings import get_settings as _get_settings

            _nm_capsolver_key = _get_settings().CAPSOLVER_API_KEY.get_secret_value()
            if _nm_capsolver_key:
                nm_payment_card["capsolver_api_key"] = _nm_capsolver_key

            from fleetmule_core.integrations.permits.us_states import (
                normalize_permit_state,
            )

            nm_reg_state = normalize_permit_state(
                vehicle_license_plate_state.strip() or carrier_state.strip()
            )
            nm_vehicle_info = {
                "vin": vehicle_vin,
                "unit_number": vehicle_unit_number,
                "registration_state": nm_reg_state,
                "license_plate": vehicle_license_plate,
                "make": vehicle_make,
                "model": vehicle_model,
                "year": str(vehicle_year or ""),
                "gross_weight": "80000",
            }

            enroll_automation = automation_class(
                portal_url="",
                username=cred_username,
                password=cred_password,
                totp_secret=cred_totp_secret,
                vehicle_info=nm_vehicle_info,
                payment_card=nm_payment_card,
            )
            enroll_result = await enroll_automation.run()
            if enroll_result.success:
                logger.info(
                    "permit_document_browser_auto_enroll_succeeded",
                    carrier_id=carrier_id,
                    vin=vehicle_vin,
                    permit_number=enroll_result.permit_number,
                    cost_cents=enroll_result.cost_cents,
                )
                action = "enrolled_and_fetched"
                # Use the document bytes from the enrollment flow directly
                pdf_bytes = enroll_result.document_bytes
                # Keep the confirmation screenshot (PNG) as a proof
                # fallback in case the certificate PDF cannot be downloaded.
                if enroll_result.screenshot_bytes:
                    proof_bytes = enroll_result.screenshot_bytes
                    proof_content_type = "image/png"
                    proof_ext = "png"
                if not pdf_bytes:
                    # Fallback: re-fetch from View/Update Permits page
                    pdf_bytes = await automation.get_permit_document(vehicle_vin)
            else:
                # If NM TAP says the vehicle is already registered
                # (duplicate_enrollment), retry fetching the PDF.
                if enroll_result.error == "duplicate_enrollment":
                    logger.info(
                        "permit_document_browser_nm_duplicate_retrying_pdf",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                    )
                    for retry_i, wait_s in enumerate([10, 20, 30], start=1):
                        await asyncio.sleep(wait_s)
                        pdf_bytes = await automation.get_permit_document(vehicle_vin)
                        if pdf_bytes:
                            logger.info(
                                "permit_document_browser_nm_duplicate_pdf_found",
                                carrier_id=carrier_id,
                                vin=vehicle_vin,
                                retry=retry_i,
                            )
                            action = "enrolled_and_fetched"
                            break
                    if not pdf_bytes:
                        return {
                            "success": False,
                            "error": "enrolled_but_no_pdf",
                            "message": "Vehicle is already registered on New Mexico TAP but the permit PDF could not be downloaded. Try again in a few minutes.",
                            "failure": {
                                "title": "Vehicle is enrolled on New Mexico TAP, but the permit PDF isn't ready yet",
                                "detail": "The vehicle already has an active New Mexico permit, but the NM TAP portal has not made the certificate PDF available for download yet. This is timing on the portal side, not a problem with the vehicle's data.",
                                "category": "document_not_ready",
                                "suggested_action": "Wait a few minutes and try Get Permit again — the certificate usually becomes available shortly after enrollment.",
                                "portal_issue": "New Mexico TAP portal has some issues now",
                                "evidence": {"error_code": "enrolled_but_no_pdf"},
                            },
                        }
                else:
                    logger.warning(
                        "permit_document_browser_auto_enroll_failed",
                        carrier_id=carrier_id,
                        vin=vehicle_vin,
                        error=enroll_result.error,
                    )
                    _nm_code = (
                        enroll_result.error
                        if enroll_result.error in _CLEAN_MESSAGES
                        else "enrollment_failed"
                    )
                    _nm_flash = (
                        enroll_result.message
                        if _is_clean_message(enroll_result.message)
                        else None
                    )
                    _failure_info = (
                        _nm_code,
                        _user_message(permit_type, _nm_code, portal_flash=_nm_flash),
                        enroll_result.screenshot_bytes,
                        "image/png",
                    )
                    # Structured, user-facing failure summary (mirrors Oregon):
                    # lets the Get Permit modal distinguish a New Mexico
                    # portal-side problem (portal_issue banner) from a
                    # credential/data/validation issue the operator can fix.
                    if enroll_result.failure is not None:
                        _failure_summary = enroll_result.failure.to_dict()

    # ------------------------------------------------------------------
    # Phase 3: Persist results — open a fresh DB session.
    # The long browser/sleep work is done; the connection will be idle
    # for only the few milliseconds needed to write records.
    # ------------------------------------------------------------------

    # If portal work produced a failure, delegate to _save_failure_proof
    # which opens its own fresh session internally.
    if _failure_info is not None:
        f_error, f_message, f_screenshot, f_content_type = _failure_info
        portal_display = portal_display_name(permit_type)
        return await _save_failure_proof(
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            user_id=user_id,
            permit_type=permit_type,
            portal_name=portal_display,
            error=f_error,
            message=f_message,
            proof_bytes=f_screenshot,
            content_type=f_content_type,
            failure=_failure_summary,
            task_id=task_id,
            auto_retry=auto_retry,
        )

    # Decide what to attach.  Prefer the structured PDF/certificate; if
    # the portal did not yield one but we DID enroll, fall back to a
    # proof-of-enrollment screenshot so the Get Permit flow always
    # produces something the user can see on the vehicle's documents.
    if pdf_bytes:
        doc_bytes = pdf_bytes
        file_ext = "pdf"
        content_type = "application/pdf"
        is_proof_only = False
    elif proof_bytes and action != "fetched":
        logger.info(
            "permit_document_browser_using_proof_artifact",
            carrier_id=carrier_id,
            permit_type=permit_type,
            vehicle_id=vehicle_id,
            vin=vehicle_vin,
            proof_content_type=proof_content_type,
        )
        doc_bytes = proof_bytes
        file_ext = proof_ext
        content_type = proof_content_type
        is_proof_only = True
    else:
        logger.warning(
            "permit_document_browser_no_pdf",
            carrier_id=carrier_id,
            permit_type=permit_type,
            vehicle_id=vehicle_id,
            vin=vehicle_vin,
        )
        if action == "enrolled_and_fetched":
            _portal_display = portal_display_name(permit_type)
            return {
                "success": False,
                "error": "enrolled_but_no_pdf",
                "message": f"Vehicle was enrolled on {_portal_display} but the permit PDF is not available yet. Try again in a few minutes.",
                # Structured failure → frontend opens the result modal with a
                # portal-issue banner rather than a bare toast. The vehicle IS
                # enrolled; only the document is held up on the portal side.
                "failure": {
                    "title": f"Vehicle is enrolled on {_portal_display}, but the permit PDF isn't ready yet",
                    "detail": f"The vehicle was enrolled on {_portal_display}, but the portal has not made the permit document available for download yet. This is timing on the portal side, not a problem with the vehicle's data.",
                    "category": "document_not_ready",
                    "suggested_action": "Wait a few minutes and try Get Permit again — the document usually becomes available shortly after enrollment.",
                    "portal_issue": f"{_portal_display} portal has some issues now",
                    "evidence": {"error_code": "enrolled_but_no_pdf"},
                },
            }
        return {
            "success": False,
            "error": "not_found_on_portal",
            "message": "Vehicle not found on portal and could not be enrolled automatically.",
        }

    filename = f"{permit_type}_permit_{date.today().isoformat()}.{file_ext}"

    # Determine portal display name for doc metadata
    try:
        from fleetmule_core.integrations.permits.registry import get_portal
        from fleetmule_core.models.permit import PermitType as PT

        portal_info = get_portal(PT(permit_type))
        portal_name = portal_info.name
    except Exception:
        portal_name = permit_type.replace("_", " ").title()

    # Map permit_type to the exact canonical document_type (see
    # src/services/permit_document_types.py — single source of truth, also
    # used by permit_document_service.attach_permit_document and
    # vehicles.py) so that the saved document is matched to the vehicle's
    # compliance checklist in the "Main" documents tab.
    doc_type = canonical_permit_document_type(permit_type)

    # Build doc notes before opening the DB session
    if is_proof_only:
        doc_notes = (
            f"Vehicle auto-enrolled on {portal_name} portal. Certificate PDF "
            "was not available, so a screenshot of the portal confirmation "
            "was saved as proof of enrollment."
        )
    elif action == "fetched":
        doc_notes = f"Fetched from {portal_name} portal via browser automation"
    else:
        doc_notes = (
            f"Vehicle auto-enrolled on {portal_name} portal and permit document fetched"
        )

    # The name is only unique per day, so a second run that day would overwrite
    # the PDF an earlier document still points at; the segment keeps one object
    # per write (B7-02).
    s3_key = (
        f"clients/{carrier_id}/vehicle/{vehicle_id}/Permit/{uuid4().hex}/{filename}"
    )

    # Open a fresh session for the write path — short-lived, no sleeps.
    try:
        async with get_async_db() as db:
            # Same-day dedup: if an EntityDocument for this vehicle + doc_type
            # was already created today (a Celery retry re-entering this block,
            # or a re-run), return it. Checked before the upload: every write
            # takes a fresh key, so uploading first would leave an object no
            # row points at. Superseded objects are never deleted — legacy rows
            # written before the per-write key may still share them.
            today_start = datetime(*date.today().timetuple()[:3], tzinfo=UTC)
            existing_stmt = select(EntityDocument).where(
                EntityDocument.client_id == carrier_id,
                EntityDocument.entity_type == EntityType.vehicle,
                EntityDocument.entity_id == vehicle_id,
                EntityDocument.document_type == doc_type,
                EntityDocument.created_at >= today_start,
            )
            existing_result = await db.execute(existing_stmt)
            existing_doc = existing_result.scalars().first()
            if existing_doc:
                logger.info(
                    "permit_document_browser_dedup_skipped",
                    carrier_id=carrier_id,
                    vehicle_id=vehicle_id,
                    document_type=doc_type,
                    existing_document_id=existing_doc.id,
                )
                return {
                    "success": True,
                    "action": action,
                    "document_id": existing_doc.id,
                    "filename": filename,
                    "dedup": True,
                }

            # Upload to S3
            s3_service = get_s3_service()
            upload_ok = s3_service.upload_file(
                file_content=doc_bytes,
                object_name=s3_key,
                content_type=content_type,
            )
            if not upload_ok:
                logger.error(
                    "permit_document_browser_s3_upload_failed",
                    carrier_id=carrier_id,
                    s3_key=s3_key,
                )
                return {
                    "success": False,
                    "error": "s3_upload_failed",
                    "message": "Failed to upload permit document to storage",
                }

            # Cross-run dedup: mark any earlier permit document(s) of this
            # type on this vehicle (canonical or legacy doc_type form) as
            # superseded before creating the new one, so re-running "Get
            # Permit" on a later day no longer accumulates duplicate
            # pending_review rows for the same portal (see
            # supersede_existing_permit_documents docstring for the status
            # choice rationale).
            await supersede_existing_permit_documents(
                db,
                client_id=carrier_id,
                vehicle_id=vehicle_id,
                permit_type=permit_type,
            )

            # Create EntityDocument record
            document = EntityDocument(
                client_id=carrier_id,
                entity_type=EntityType.vehicle,
                entity_id=vehicle_id,
                document_type=doc_type,
                notes=doc_notes,
            )
            await document.save(db)

            # Create EntityDocumentFile record
            file_record = EntityDocumentFile(
                document_id=document.id,
                s3_key=s3_key,
                filename=filename,
                mime_type=content_type,
                size_bytes=len(doc_bytes),
                uploaded_by_id=str(user_id),
            )
            await file_record.save(db)

            logger.info(
                "permit_document_browser_succeeded",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vehicle_id=vehicle_id,
                vin=vehicle_vin,
                document_id=document.id,
                action=action,
            )
            return {
                "success": True,
                "action": action,
                "document_id": document.id,
                "filename": filename,
                "proof_only": is_proof_only,
            }
    except Exception as db_exc:
        # Defensive: the permit was retrieved, and unless the dedup read is
        # what failed, the S3 upload succeeded.  Log the DB failure with the
        # key so the object can be found; callers can retry the DB write.
        logger.error(
            "permit_document_browser_db_write_failed",
            carrier_id=carrier_id,
            permit_type=permit_type,
            vehicle_id=vehicle_id,
            s3_key=s3_key,
            error=str(db_exc),
            exc_info=True,
        )
        # Re-raise so the task surface shows the real error rather than
        # silently swallowing it.
        raise


@app.task(
    name="src.workers.tasks.permit_automation.pay_ctc_past_due_fee",
    bind=True,
    # max_retries=0: NEVER auto-retry.  This task charges the carrier's payment
    # card on the SnapPay hosted checkout; a Celery retry after a transient
    # failure (e.g. the RDS idle-connection drop during the captcha wait) could
    # double-charge.  The user can safely re-trigger from the UI — the portal's
    # cart is emptied at the start of each run so a re-run never stacks fees.
    max_retries=0,
    soft_time_limit=540,
    time_limit=600,
    queue="permits",
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def pay_ctc_past_due_fee(
    self,
    carrier_id: int,
    vehicle_id: int,
    user_id: int,
) -> dict:
    """Pay a vehicle's past-due California CTC compliance fee, then re-fetch.

    Dispatched by the "Proceed payment" action when a CTC get-document returns
    ``non_compliant`` with ``can_proceed_payment=True``.
    """
    with capture_permit_run():
        try:
            return run_async(_pay_ctc_past_due_fee(carrier_id, vehicle_id, user_id))
        except Exception as exc:
            logger.error(
                "permit_pay_ctc_fee_task_failed",
                carrier_id=carrier_id,
                vehicle_id=vehicle_id,
                error=str(exc),
                exc_info=True,
            )
            raise


async def _pay_ctc_past_due_fee(
    carrier_id: int,
    vehicle_id: int,
    user_id: int,
) -> dict:
    """Read DB data, pay the CTC past-due fee via browser, then re-fetch the cert.

    Mirrors the two-phase session discipline of ``_get_document_browser``: load
    everything needed as plain values and CLOSE the DB session before any
    browser/captcha work (which can exceed the RDS idle-connection timeout).
    On a successful payment, dispatches ``get_permit_document_browser`` so the
    now-available Compliance Certificate is fetched and filed automatically.
    """
    permit_type = "california_ctc"

    from fleetmule_core.integrations.permits.california_ctc_http import (
        CaliforniaCTCClient,
    )
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.driver import Vehicle
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential

    # ------------------------------------------------------------------
    # Phase 1: read all DB data, then close the session.
    # ------------------------------------------------------------------
    async with get_async_db() as db:
        vehicle = await db.get(Vehicle, vehicle_id)
        if not vehicle or vehicle.client_id != carrier_id:
            return {
                "success": False,
                "error": "vehicle_not_found",
                "message": "Vehicle not found",
            }
        if not vehicle.vin:
            return {
                "success": False,
                "error": "no_vin",
                "message": "Vehicle does not have a VIN",
            }
        vehicle_vin = vehicle.vin

        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        config = (await db.execute(stmt)).scalars().first()
        if not config:
            return {
                "success": False,
                "error": "no_config",
                "message": "No active California CTC permit config",
            }

        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return {
                "success": False,
                "error": "no_credential",
                "message": (
                    "No California CTC portal login found. Add it under "
                    "Settings → Credentials and select this portal on it."
                ),
            }
        cred_username = credential.username
        cred_password = credential.password
        cred_totp_secret = credential.totp_secret
        config_data = config.config_data or {}

        carrier = await db.get(Client, carrier_id)
        carrier_address = getattr(carrier, "address", "") or ""
        carrier_city = getattr(carrier, "city", "") or ""
        carrier_state = getattr(carrier, "state", "") or ""
        carrier_zip_code = getattr(carrier, "zip_code", "") or ""

        # The carrier's assigned permit card, matching the get-document
        # auto-enroll card selection.
        cards = await _load_carrier_permit_cards(db, carrier_id)
        if not cards:
            return {
                "success": False,
                "error": "no_payment_card",
                "message": _user_message(permit_type, "no_payment_card"),
            }
        card = cards[0]
        payment_card = {
            "card_number": card.card_number_decrypted,
            "expiry": card.card_expiry_decrypted,
            "cvv": card.card_cvv_decrypted,
            "card_holder_name": card.card_holder_name or "",
            **_billing_address_fields(
                card_address=card.billing_address,
                card_city=card.billing_city,
                card_state=card.billing_state,
                card_zip=card.billing_zip,
                carrier_address=carrier_address,
                carrier_city=carrier_city,
                carrier_state=carrier_state,
                carrier_zip=carrier_zip_code,
            ),
            "billing_country": "US",
            "billing_email": cred_username,
        }
    # --- session is now CLOSED; no DB connection held during browser work ---

    # ------------------------------------------------------------------
    # Phase 2: browser payment (no DB session open).
    # ------------------------------------------------------------------
    # CaptchaSonic key for the SnapPay hCaptcha on the payment form.  Sourced from
    # APP_CAPTCHASONIC_API_KEY (settings.CAPTCHASONIC_API_KEY) and passed via
    # config_data — the CTC client reads it as config_data["captchasonic_api_key"].
    # Without it, the captcha falls back to a plain checkbox click that cannot
    # clear an interactive image challenge.
    from src.settings import get_settings

    captchasonic_key = get_settings().CAPTCHASONIC_API_KEY.get_secret_value()
    pay_config_data = {**config_data}
    if captchasonic_key:
        pay_config_data["captchasonic_api_key"] = captchasonic_key
    # CaptchaSonic solving mode for the SnapPay hCaptcha Enterprise widget:
    # "token" offloads the solve to CaptchaSonic (binding the captured Enterprise
    # rqdata) and applies the returned token, which sidesteps our session's
    # behavioural risk score; "image" drives the live challenge in the browser.
    # Default to token mode; override per carrier via config_data.
    pay_config_data.setdefault("captchasonic_mode", "token")

    ctc_client = CaliforniaCTCClient(
        username=cred_username,
        password=cred_password,
        config_data=pay_config_data,
        totp_secret=cred_totp_secret,
    )
    pay_result = await ctc_client.pay_past_due_fee(
        vehicle_vin,
        payment_card,
        billing_email=cred_username,
    )

    logger.info(
        "permit_pay_ctc_fee_result",
        carrier_id=carrier_id,
        vehicle_id=vehicle_id,
        vin=vehicle_vin,
        success=pay_result.success,
        error=pay_result.error,
    )

    if not pay_result.success:
        _code = pay_result.error or "payment_failed"
        _flash = pay_result.message if _is_clean_message(pay_result.message) else None
        # Carry the structured failure summary so a declined card vs. a
        # portal-side payment problem render as distinct, precise modals.
        _pay_failure = getattr(pay_result, "failure", None)
        return await _save_failure_proof(
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            user_id=user_id,
            permit_type=permit_type,
            portal_name="California CTC",
            error=_code,
            message=_user_message(permit_type, _code, portal_flash=_flash),
            proof_bytes=pay_result.screenshot_bytes,
            content_type=pay_result.screenshot_content_type,
            failure=_pay_failure.to_dict() if _pay_failure is not None else None,
            operation="Pay past-due CTC fee",
            # A scheduled retry re-runs the document fetch, not the payment —
            # offering one here would promise the wrong thing.
            retry_offer=False,
        )

    # Payment accepted — fetch the now-available Compliance Certificate.  Run it
    # as its own task (not inline) so its long PDF-poll has a fresh session and
    # this payment task returns promptly.
    app.send_task(
        "src.workers.tasks.permit_automation.get_permit_document_browser",
        args=[carrier_id, permit_type, vehicle_id, user_id],
        queue="permits",
    )
    logger.info(
        "permit_pay_ctc_fee_succeeded_refetch_dispatched",
        carrier_id=carrier_id,
        vehicle_id=vehicle_id,
        vin=vehicle_vin,
    )
    return {
        "success": True,
        "message": (
            "California CTC past-due fee paid. Fetching the updated compliance "
            "certificate now — it will appear on the vehicle shortly."
        ),
        "error": None,
    }


def _captured_proof(default_content_type: str) -> tuple[bytes | None, str, bool]:
    """The screenshot core's capture scope holds for this run, if any.

    Returns ``(None, default_content_type, True)`` outside a scope, or when
    nothing visual was captured — a pure-HTTP failure with no browser page
    open, for instance, which legitimately has no picture to show.

    The third element says whether the image is a *failure* capture. The scope
    keeps the last page it was given and only marks it ``at_failure`` when a
    failure path took it, so what comes back here may be a mid-run
    confirmation page — the last thing photographed before the run ended, not
    the thing that broke. The caller has to carry that answer through, because
    the ticket captions the image on it and a mid-run page captioned
    "Screenshot at point of failure" sends a triager looking for a bug on a
    page that was working.
    """
    try:
        from fleetmule_core.integrations.permits.failure_capture import current_run

        run = current_run()
    except Exception as exc:  # noqa: BLE001 — evidence must not break the failure path
        logger.warning("permit_failure_capture_unavailable", error=str(exc))
        return None, default_content_type, True
    if run is None or not run.screenshot:
        return None, default_content_type, True
    logger.info(
        "permit_failure_proof_recovered_from_capture",
        page_url=run.page_url,
        at_failure=run.screenshot_at_failure,
    )
    return (
        run.screenshot,
        run.screenshot_content_type or default_content_type,
        run.screenshot_at_failure,
    )


async def _save_failure_proof(
    *,
    carrier_id: int,
    vehicle_id: int,
    user_id: int,
    permit_type: str,
    portal_name: str,
    error: str,
    message: str,
    proof_bytes: bytes | None,
    content_type: str = "image/png",
    failure: dict | None = None,
    operation: str = "Get permit document",
    task_id: str | None = None,
    auto_retry: bool = False,
    retry_offer: bool = True,
) -> dict:
    """Attach a last-page screenshot/PDF to the vehicle when a permit attempt
    fails, then return the failure dict.

    Per product requirement, a failed "Get Permit" must still leave the user
    something to look at (a screenshot of where the portal stopped).  The
    artifact is filed under a distinct ``"<Portal> permit attempt"`` document
    type so it is visible on the vehicle but does NOT masquerade as a valid
    permit in the compliance checklist.

    This is also the single funnel every user-triggered permit failure passes
    through, so it is where two cross-cutting decisions are made:

    * whether the operator may be offered an automatic retry — only when the
      portal (not their data) was at fault, and only when this run was not
      itself a retry, so a portal that is genuinely down cannot put the
      request into an endless self-rescheduling loop;
    * filing the engineering ticket with the technical half of the failure.

    Args:
        retry_offer: Pass False for an operation the retry scheduler cannot
            reproduce. The scheduler only knows how to re-run a document
            fetch, so offering "we'll try again in 30 minutes" after a failed
            *payment* would quietly run something else entirely.

    This function opens its own fresh DB session so it can be called after
    the long browser poll loop without relying on a session that may have
    timed out on the RDS side.
    """
    base = {"success": False, "error": error, "message": message}
    # True for a caller-threaded image: the branches that pass `proof_bytes`
    # took the shot on the failure itself. Only the capture-scope fallback
    # below can hand back something older, and it says so.
    proof_at_failure = True
    if proof_bytes is None:
        # Most failure branches never thread `screenshot_bytes` back out —
        # they return a classified summary and drop the image on the floor,
        # which is how tickets ended up saying "no screenshot was captured"
        # for runs that had captured several. The capture scope opened by the
        # task still holds the last page the portal client saw, so take it
        # from there rather than making every branch remember.
        proof_bytes, content_type, proof_at_failure = _captured_proof(content_type)
    if failure is None:
        # Every failure reaching the operator gets a structured summary, even
        # when the portal client did not build one: the modal must never fall
        # back to rendering a raw error code or an exception string.
        failure = _fallback_failure_summary(permit_type, error, message)
    # Name the portal and settle retry eligibility here — the portal client
    # cannot know whether it is running the operator's first attempt or the
    # scheduled retry of one.
    failure.setdefault("portal_name", portal_name)
    failure["retry_eligible"] = (
        retry_offer and bool(failure.get("portal_issue")) and not auto_retry
    )
    # Structured, user-facing failure summary so the frontend can render a
    # specific failure modal instead of an opaque toast.
    base["failure"] = failure
    # Whether we have a real captured artifact (portal screenshot / PDF / HTML)
    # rather than the synthesized plain-text fallback below. Only real artifacts
    # are worth linking into the failure modal for the operator to look at.
    has_visual_proof = proof_bytes is not None
    if not proof_bytes:
        # Create a plain-text fallback so the vehicle always gets a failure record
        proof_bytes = (
            f"Permit attempt failed.\n\nError: {error}\n\nMessage: {message}"
        ).encode()
        content_type = "text/plain"
    # Populated below when a real artifact was captured and uploaded; carried
    # out of the try/except so the engineering ticket links the same image the
    # operator sees, whatever happened to the document record afterwards.
    screenshot_url: str | None = None
    result = base
    try:
        from datetime import date

        from fleetmule_core.integrations.s3 import get_s3_service
        from fleetmule_core.models.document import (
            EntityDocument,
            EntityDocumentFile,
            EntityType,
        )

        ext = (
            "png"
            if "png" in content_type
            else (
                "pdf"
                if "pdf" in content_type
                else (
                    "html"
                    if "html" in content_type
                    else ("txt" if "plain" in content_type else "bin")
                )
            )
        )
        filename = f"{permit_type}_permit_attempt_{date.today().isoformat()}.{ext}"
        # Per-write segment: a second failed attempt the same day must not
        # overwrite the first attempt's proof (B7-02).
        s3_key = (
            f"clients/{carrier_id}/vehicle/{vehicle_id}/Permit/{uuid4().hex}/{filename}"
        )
        s3_service = get_s3_service()
        upload_ok = s3_service.upload_file(
            file_content=proof_bytes,
            object_name=s3_key,
            content_type=content_type,
        )
        if not upload_ok:
            logger.warning("permit_failure_proof_upload_failed", s3_key=s3_key)
            raise RuntimeError("permit failure proof upload failed")

        # Surface a direct, viewable link to the failure screenshot inside the
        # structured failure summary so the result modal can show the operator
        # exactly what the portal was showing when it failed — instead of making
        # them hunt through the vehicle's documents. Inline disposition so the
        # browser renders the image rather than downloading it. Skipped for the
        # plain-text fallback (nothing visual to look at).
        if has_visual_proof:
            screenshot_url = s3_service.get_presigned_download_url(
                s3_key,
                expiration=86400,
                filename=filename,
                content_type=content_type,
                disposition="inline",
            )
            if screenshot_url:
                evidence = failure.setdefault("evidence", {})
                if isinstance(evidence, dict):
                    evidence["screenshot_url"] = screenshot_url

        async with get_async_db() as db:
            document = EntityDocument(
                client_id=carrier_id,
                entity_type=EntityType.vehicle,
                entity_id=vehicle_id,
                document_type=f"{portal_name} permit attempt",
                notes=(
                    f"Permit attempt did not complete (error: {error}). A screenshot "
                    f"of the last portal page is attached for reference. {message}"
                ),
            )
            await document.save(db)
            file_record = EntityDocumentFile(
                document_id=document.id,
                s3_key=s3_key,
                filename=filename,
                mime_type=content_type,
                size_bytes=len(proof_bytes),
                uploaded_by_id=str(user_id),
            )
            await file_record.save(db)
        logger.info(
            "permit_failure_proof_attached",
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            permit_type=permit_type,
            error=error,
            document_id=document.id,
        )
        result = {**base, "proof_document_id": document.id}
    except Exception as exc:
        logger.warning("permit_failure_proof_save_failed", error=str(exc))

    # File the engineering ticket (and ping developers) last, with whatever
    # evidence survived. Never let it change the outcome the operator gets —
    # `report_permit_failure` swallows its own errors, and this guard covers
    # an import-time failure on top.
    try:
        from src.services.permit_dev_alert_service import report_permit_failure

        evidence = failure.setdefault("evidence", {})
        if isinstance(evidence, dict) and screenshot_url:
            evidence.setdefault("screenshot_url", screenshot_url)
            # Travels with the URL, because the reporter cannot tell from the
            # URL alone whether it is looking at the page that broke or the
            # last page this run happened to photograph.
            evidence.setdefault("screenshot_at_failure", proof_at_failure)

        # `db=None`: this function does not otherwise touch the database, so
        # opening a session here would exist solely to satisfy an unused
        # parameter — see `report_permit_failure`'s docstring.
        await report_permit_failure(
            None,
            source="automation",
            portal=permit_type,
            carrier_id=carrier_id,
            error_message=message,
            summary=failure,
            vehicle_id=vehicle_id,
            operation=operation,
            task_id=task_id,
            user_id=user_id,
            auto_retry=auto_retry,
        )
        # `report_permit_failure` writes `evidence["linear_issue"]` /
        # `["linear_issue_url"]` in place on `failure` — that also marks this
        # failure as "already attempted" for the `_finalize_permit_result`
        # backstop below, so it does not file a second issue for the same
        # event.
    except Exception as exc:  # noqa: BLE001 — reporting must not mask the failure
        logger.warning("permit_failure_linear_report_skipped", error=str(exc))

    return result


def _get_automation_class(permit_type: str):
    """Return the automation class for a given permit type, or None."""
    try:
        # Lazy imports — only loaded on the permits worker
        from fleetmule_core.integrations.permits import _HAS_DEPS

        if not _HAS_DEPS:
            logger.warning("permit_automation_deps_not_installed")
            return None

        from fleetmule_core.integrations.permits.california_ctc import (
            CaliforniaCTCPermitAutomation,
        )
        from fleetmule_core.integrations.permits.lease_agreement import (
            LeaseAgreementAutomation,
        )
        from fleetmule_core.integrations.permits.new_mexico import (
            NewMexicoPermitAutomation,
        )
        from fleetmule_core.integrations.permits.new_york import (
            NewYorkPermitAutomation,
        )
        from fleetmule_core.integrations.permits.oregon import OregonPermitAutomation

        # Kentucky uses HTTP-first client via permit_portal.py sync path.
        # Oregon WMT uses OregonWMTClient directly in _get_document_browser().
        _REGISTRY = {
            "oregon": OregonPermitAutomation,
            "new_york": NewYorkPermitAutomation,
            "new_mexico": NewMexicoPermitAutomation,
            "california_ctc": CaliforniaCTCPermitAutomation,
            "lease_agreement": LeaseAgreementAutomation,
        }
    except ImportError:
        return None

    return _REGISTRY.get(permit_type)


async def _get_cookie_cache():
    """Create a PortalCookieCache backed by the configured Redis instance.

    Returns None when REDIS_URL is not configured so callers gracefully fall
    back to a fresh browser login.
    """
    from src.settings.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        return None

    from fleetmule_core.integrations.permits.cookie_cache import PortalCookieCache
    from redis.asyncio import Redis

    redis_client = Redis.from_url(settings.REDIS_URL)
    return PortalCookieCache(redis_client)
