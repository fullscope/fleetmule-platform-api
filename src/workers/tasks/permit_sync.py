"""Celery tasks for portal inventory sync operations.

Handles full inventory sync, add-vehicle, remove-vehicle, and credential
verification against permit portals.  All tasks are async-bridged via
``run_async`` so they can use the same SQLModel async sessions as the rest
of the codebase.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from datetime import UTC, datetime

import structlog
from fleetmule_core.integrations.permits.failure_capture import capture_permit_run
from fleetmule_core.integrations.permits.http_base import (
    PermitFailureSummary,
    PermitOperationError,
    failure_summary_from_exception,
    looks_like_technical_text,
)

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


def _sync_preserves_status(status) -> bool:
    """Whether an inventory sync must leave this permit's status alone.

    An inventory listing answers "is this vehicle registered with the portal",
    which is not the same question as "what is this permit's status". The two
    only look equivalent while every status is something the portal decides.
    ``cancelled`` is not: it records a carrier's own irreversible instruction,
    and several states keep listing a cancelled vehicle until its term runs
    out, so the listing goes on saying "present" long after the answer stopped
    meaning "active".

    Without this the sync and ``_mark_permits_cancelled`` become two writers
    of one field that disagree — the cancel flips ``synced`` to ``cancelled``,
    the next sync flips it back, and each side is reachable from the other's
    output, so the row alternates for as long as the portal lists the vehicle.
    The permit reads as live again on the vehicle's permit tab and to the
    renewal sweep, which is how a deliberately cancelled permit gets re-ordered.

    A status is listed here when the portal's inventory cannot speak to it.
    ``expired`` is the next candidate — nothing writes it today, so adding it
    now would be an untested guard for a state that cannot occur.
    """
    from fleetmule_core.models.permit import PermitStatus  # noqa: PLC0415

    return status in {PermitStatus.cancelled}


def _failure_result(exc: PermitOperationError) -> dict:
    """Convert a structured PermitOperationError into a task result dict.

    Returns a dict the frontend (and the AI agent) can render in a failure
    modal: ``failure`` is the PUBLIC view (see ``_summary_result``'s
    docstring), while ``error``/``message`` stay populated for the existing
    toast/branching fallbacks.
    """
    return _summary_result(exc.summary)


def _summary_result(summary: PermitFailureSummary) -> dict:
    """Task result dict carrying a structured failure summary.

    Both ``failure`` and the top-level ``message`` are sanitized before this
    function returns — PERM-LEAK-02. ``failure`` is built from
    :func:`public_failure_view`, never ``summary.to_dict()`` directly, and
    ``message`` (``summary.headline()``/``summary.detail``, both free text a
    portal client wrote) is passed through :func:`scrub_message`. Every call
    site in this module calls this only after ``report(summary)`` (the
    dev-alert/Linear reporter) has already run and mutated ``summary.evidence``
    in place with a presigned S3 screenshot URL and a Linear issue reference;
    those channels already have the full object by the time this function
    builds the Celery result, so none of ``evidence``, the raw ``detail``, or
    unscrubbed free text may be carried into it. This dict is what is stored
    in the Celery/Redis result backend and read verbatim by
    ``get_permit_task_status`` — sanitizing here, not just on the way out of
    the API, means none of it is ever written to the result backend at all.
    """
    from src.services.permit_failure_public import public_failure_view, scrub_message

    # A portal-side outage leads with "the portal is having issues, try
    # later" — its step-level detail only reads like a fault of ours.
    # Anything else keeps the specifics, which is what the operator acts on.
    message = summary.headline() if summary.portal_issue else summary.detail
    return {
        "success": False,
        "error": summary.category,
        "message": scrub_message(message, category=summary.category),
        "failure": public_failure_view(summary.to_dict()),
    }


def _op_result_payload(op_result) -> dict:
    """Task result dict for a completed portal operation, success or not.

    ``failure`` is the PUBLIC view and ``message`` is passed through
    :func:`scrub_message` — see ``_summary_result``'s docstring for why this
    is safe to build after the caller's ``report(op_result.failure, ...)``
    has already run (every call site in this module reports before building
    this payload).
    """
    from src.services.permit_failure_public import public_failure_view, scrub_message

    error_code = op_result.error if isinstance(op_result.error, str) else None
    return {
        "success": op_result.success,
        "message": scrub_message(op_result.message, category=error_code),
        "error": op_result.error,
        "failure": (
            public_failure_view(op_result.failure.to_dict())
            if op_result.failure
            else None
        ),
    }


def _failure_reporter(
    *,
    source: str,
    operation: str,
    permit_type: str,
    carrier_id: int,
    vehicle_id: int | None = None,
    vin: str | None = None,
    user_id: int | None = None,
):
    """Bind one action's context, and return a coroutine to call on failure.

    The per-vehicle portal actions — add, remove, list, sync — each have three
    or four places a portal failure can leave the function, and every one of
    them needs the same six arguments passed to the same reporter. Binding
    them once at the top of the action means a new failure branch is one
    ``await report(summary)`` rather than six arguments a future edit can get
    subtly wrong (the carrier id of the wrong carrier, an operation label that
    silently merges this action's tickets with another's).

    ``operation`` is part of the Linear de-duplication fingerprint, so giving
    each action its own label is what keeps a failed *removal* from being
    recorded as another occurrence of a failed *get permit* on the same
    vehicle — two genuinely different bugs that would otherwise share a
    ticket.

    Setup problems (no config, no credential, no client for this portal) do
    **not** go through here. They are the carrier's own configuration to fix,
    and paging engineering for them is the noise this reporting exists to
    avoid — the same policy ``_looks_like_operator_error`` applies to wrong
    passwords.
    """

    async def report(summary, message: str = "") -> None:
        try:
            from src.services.permit_dev_alert_service import report_permit_failure

            detail = message or (getattr(summary, "detail", None) if summary else "")
            await report_permit_failure(
                None,
                source=source,
                operation=operation,
                portal=permit_type,
                carrier_id=carrier_id,
                vehicle_id=vehicle_id,
                vin=vin,
                user_id=user_id,
                error_message=detail or "",
                summary=summary,
            )
        except Exception as exc:  # noqa: BLE001 — reporting must not mask the failure
            logger.warning("permit_failure_dev_alert_skipped", error=str(exc))

    return report


# ── Inventory-fetch failure summaries ─────────────────────────────────────────
# Every way an inventory fetch can end badly is expressed as a structured
# ``PermitFailureSummary`` and stored on the job row, so the settings UI renders
# the same precise failure modal it shows for a failed "get permit document".
# Raw exception text (Playwright dumps, "TOTP code rejected on attempt 3", …)
# never reaches this copy — ``failure_summary_from_exception`` keeps it as
# evidence for support instead.


def _safe_detail(message: str | None, fallback: str) -> str:
    """Return *message* when it reads as user-facing copy, else *fallback*.

    Guards the one path where the body text comes from outside this module (the
    portal automation's own ``message``), so a raw portal/exception string can
    never end up in the failure modal.
    """
    text = (message or "").strip()
    if not text or len(text) > 300 or looks_like_technical_text(text):
        return fallback
    return text


def _no_config_failure(portal_label: str) -> PermitFailureSummary:
    return PermitFailureSummary(
        title=f"{portal_label} portal is not set up",
        detail=(
            "This carrier has no active configuration for the portal, so there "
            "is no inventory to fetch."
        ),
        category="not_configured",
        suggested_action=(
            "Set the portal up under Settings → Integrations → Permits, then "
            "run Fetch Inventory again."
        ),
    )


def _no_credential_failure(portal_label: str) -> PermitFailureSummary:
    return PermitFailureSummary(
        title=f"No {portal_label} portal login found",
        detail="Fetching the inventory needs this carrier's portal login.",
        category="missing_credentials",
        suggested_action=(
            "Add the login under Settings → Credentials, select this portal on "
            "it, then run Fetch Inventory again."
        ),
    )


def _unsupported_failure(portal_label: str) -> PermitFailureSummary:
    return PermitFailureSummary(
        title=f"Inventory fetch is not available for {portal_label}",
        detail="This portal does not support pulling a full vehicle inventory.",
        category="unsupported_operation",
    )


def _login_failure(exc: BaseException, portal_label: str) -> PermitFailureSummary:
    """Summarize a sign-in that never completed.

    ``portal_issue`` is deliberately left unset: an unexpected login error can
    be a wrong/expired login just as easily as a portal-side problem, and the
    modal's banner must not blame the portal for something the operator can fix.
    """
    return failure_summary_from_exception(
        exc,
        title=f"Could not sign in to the {portal_label} portal",
        category="login_failed",
        suggested_action=(
            "Check the portal login under Settings → Credentials and try again. "
            "If the login is correct, the portal may be temporarily unavailable "
            "— retry in a few minutes."
        ),
    )


def _list_failure(exc: BaseException, portal_label: str) -> PermitFailureSummary:
    """Summarize a failure to read the portal's vehicle list (post sign-in)."""
    return failure_summary_from_exception(
        exc,
        title=f"Could not read the {portal_label} inventory",
        category="portal_error",
        portal_issue=(f"The {portal_label} portal did not return the vehicle list."),
        suggested_action=(
            "Run Fetch Inventory again in a few minutes. If it keeps failing, "
            "the portal is likely down or under maintenance."
        ),
    )


# ── sync_permit_inventory ──────────────────────────────────────────────────────


@app.task(
    name="src.workers.tasks.permit_sync.sync_permit_inventory",
    bind=True,
    queue="permits",
    max_retries=3,
    retry_backoff=True,
    soft_time_limit=420,
    time_limit=480,
)
def sync_permit_inventory(
    self,
    carrier_id: int,
    permit_type: str,
    user_id: int | None = None,
) -> dict:
    """Sync portal inventory with local DB.

    Loads the active CarrierPermitConfig + credential, instantiates the portal
    client, lists vehicles, then upserts VehiclePermit records for any vehicle
    that already exists locally (matched by VIN).
    """
    # Opened in the synchronous task body so every `run_async` call below
    # shares one evidence object — see `capture_permit_run`.
    with capture_permit_run():
        try:
            return run_async(_sync_inventory(carrier_id, permit_type, user_id))
        except Exception as exc:
            logger.error(
                "permit_sync_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(exc),
                exc_info=True,
            )
            try:
                self.retry(exc=exc)
            except self.MaxRetriesExceededError:
                run_async(
                    _update_config_sync_status(
                        carrier_id, permit_type, "failed", str(exc)
                    )
                )
                raise


async def _sync_inventory(
    carrier_id: int,
    permit_type: str,
    user_id: int | None,
) -> dict:
    """Load config + credentials, instantiate client, list vehicles, upsert records."""
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.driver import Vehicle, VehicleStatus
    from fleetmule_core.models.permit import PermitStatus, VehiclePermit
    from sqlalchemy import func
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential

    async with get_async_db() as db:
        # 1. Load CarrierPermitConfig
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config:
            logger.warning(
                "permit_sync_no_config",
                carrier_id=carrier_id,
                permit_type=permit_type,
            )
            return {
                "success": False,
                "error": "No active permit config for this portal",
            }

        # 2. Load credential
        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return {
                "success": False,
                "error": (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
            }

        # 3. Instantiate client
        portal_client = _get_portal_client(permit_type, credential, config)
        if not portal_client:
            return {"success": False, "error": f"No client for {permit_type}"}

        report = _failure_reporter(
            source="sync_inventory",
            operation="Sync permit inventory",
            permit_type=permit_type,
            carrier_id=carrier_id,
        )

        # 4. Establish session (use Redis cookie cache when available)
        cache = await _get_cookie_cache()
        await _release_db(db)
        try:
            await portal_client.ensure_session(
                cookie_cache=cache,
                carrier_id=carrier_id,
                portal_name=permit_type,
            )
        except PermitOperationError as exc:
            logger.warning(
                "permit_sync_login_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                category=exc.summary.category,
            )
            await _update_config_sync_status(
                carrier_id, permit_type, "failed", exc.summary.headline()
            )
            await report(exc.summary)
            return _failure_result(exc)
        finally:
            if cache:
                await cache._redis.aclose()

        # 5. List vehicles from portal
        await _release_db(db)
        try:
            portal_vehicles = await portal_client.list_vehicles()
        except PermitOperationError as exc:
            logger.warning(
                "permit_sync_list_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                category=exc.summary.category,
            )
            await _update_config_sync_status(
                carrier_id, permit_type, "failed", exc.summary.headline()
            )
            await report(exc.summary)
            return _failure_result(exc)

        # 6. Batch-load local vehicles and existing permits (avoids N+1 queries)
        #
        # Matched on the normalized VIN on both sides, the way
        # _persist_portal_inventory already does: nothing validates
        # ``vehicles.vin`` on write, so an exact match drops a vehicle stored
        # with padding or in lower case and the sync then treats it as one we
        # do not have — no permit row, and nothing for a later cancellation to
        # mark cancelled.
        portal_vins = [(pv.get("VIN") or "").strip().upper() for pv in portal_vehicles]
        portal_vins = [v for v in portal_vins if v]  # strip empty

        # Batch: all in-service carrier vehicles whose VIN is in the portal
        # list. "In service" is ``_persist_portal_inventory``'s scope and
        # ``permit_enrollment_service._in_service_tractor_scope`` minus that
        # helper's ``type == tractor`` clause — an archived or inactive unit is
        # not one the carrier runs, so a portal row naming it is a leftover
        # enrollment, not a permit we should keep refreshing, but a portal that
        # lists trailers is listing units we really do hold permits for.
        # Dropping the type clause cannot reopen the disagreement described in
        # ``_persist_portal_inventory``: a trailer never appears in the
        # tractor-only fleet dict the reverse count is built from.
        v_stmt = select(Vehicle).where(
            Vehicle.client_id == carrier_id,
            Vehicle.archived_at.is_(None),
            Vehicle.status == VehicleStatus.active,
            func.upper(func.trim(Vehicle.vin)).in_(portal_vins),
        )
        v_result = await db.execute(v_stmt)
        local_vehicles = {
            v.vin.strip().upper(): v
            for v in v_result.scalars().all()
            if v.vin and v.vin.strip()
        }

        # Batch: all existing permits for this carrier + permit_type
        p_stmt = select(VehiclePermit).where(
            VehiclePermit.client_id == carrier_id,
            VehiclePermit.permit_type == permit_type,
        )
        p_result = await db.execute(p_stmt)
        existing_permits = {p.vehicle_id: p for p in p_result.scalars().all()}

        # 7. Match portal vehicles → local vehicles → upsert permits
        synced_count = 0
        now = datetime.now(UTC)
        for pv in portal_vehicles:
            vin = (pv.get("VIN") or "").strip().upper()
            if not vin:
                continue

            vehicle = local_vehicles.get(vin)
            if not vehicle:
                continue  # Portal vehicle not yet in our system — skip

            permit = existing_permits.get(vehicle.id)
            if permit:
                # The observational fields still refresh: the portal really
                # did list this vehicle, and that is worth recording even on
                # a permit whose status the listing has no say over.
                if not _sync_preserves_status(permit.status):
                    permit.status = PermitStatus.synced
                permit.portal_vehicle_guid = pv.get("Guid")
                permit.last_synced_at = now
                permit.portal_data = pv
            else:
                permit = VehiclePermit(
                    client_id=carrier_id,
                    vehicle_id=vehicle.id,
                    permit_type=permit_type,
                    status=PermitStatus.synced,
                    portal_vehicle_guid=pv.get("Guid"),
                    last_synced_at=now,
                    portal_data=pv,
                )
            await permit.save(db)
            synced_count += 1

        # 8. Update config sync status
        config.last_sync_at = datetime.now(UTC)
        config.last_sync_status = "success"
        config.last_sync_error = None
        await config.save(db)

        logger.info(
            "permit_sync_completed",
            carrier_id=carrier_id,
            permit_type=permit_type,
            synced=synced_count,
            total_portal=len(portal_vehicles),
        )
        return {
            "success": True,
            "synced": synced_count,
            "total_portal": len(portal_vehicles),
        }


# ── fetch_full_inventory ───────────────────────────────────────────────────────


@app.task(
    name="src.workers.tasks.permit_sync.fetch_full_inventory",
    bind=True,
    queue="permits",
    max_retries=0,
    # Full-inventory fetch downloads a permit PDF per matched unit — for large
    # fleets on browser portals (each doc = one Playwright session) this can run
    # for many minutes, so the limits are far higher than the other tasks.
    soft_time_limit=3300,
    time_limit=3600,
)
def fetch_full_inventory(
    self,
    fetch_id: int,
    carrier_id: int,
    permit_type: str,
    user_id: int | None = None,
) -> dict:
    """Fetch the full portal inventory (all units + permit documents) into the DB.

    Drives an existing ``PermitInventoryFetch`` job row (created by the API
    endpoint): lists every unit on the portal, persists a
    ``PermitPortalVehicle`` snapshot row for each (matched *and* unmatched),
    upserts ``VehiclePermit`` + downloads the permit PDF for matched units, and
    updates the job's status/progress. Cancellation is cooperative — the loop
    polls ``PermitInventoryFetch.cancel_requested`` between units.
    """
    # Opened in the synchronous task body so both `run_async` calls below share
    # one evidence object — the failure is reported from the second, and the
    # screenshot/log that explain it were collected in the first. See
    # `capture_permit_run`.
    with capture_permit_run():
        try:
            return run_async(
                _fetch_full_inventory(fetch_id, carrier_id, permit_type, user_id)
            )
        except Exception as exc:
            logger.error(
                "permit_fetch_full_inventory_failed",
                fetch_id=fetch_id,
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(exc),
                exc_info=True,
            )
            # No retries: mark the job failed so the UI stops showing
            # "in progress".
            run_async(_mark_fetch_failed(fetch_id, carrier_id, permit_type, exc))
            raise


async def _fetch_full_inventory(
    fetch_id: int,
    carrier_id: int,
    permit_type: str,
    user_id: int | None,
) -> dict:
    """List all portal units, snapshot them, and download matched permit docs."""
    from fleetmule_core.integrations.permits.http_base import BaseHTTPPermitClient
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.permit import (
        PermitFetchStatus,
        PermitInventoryFetch,
    )
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential
    from src.services.permit_fetch_service import CLOSED_FETCH_STATUSES

    portal_label = _portal_label(permit_type)

    async with get_async_db() as db:
        fetch = await db.get(PermitInventoryFetch, fetch_id)
        if not fetch or fetch.client_id != carrier_id:
            logger.warning("permit_fetch_no_job_row", fetch_id=fetch_id)
            return {"success": False, "error": "Fetch record not found"}

        # The run was already closed while this task sat in the queue — the user
        # cancelled it, or the sweeper wrote it off after nothing picked the task
        # up. Reopening it would run a second fetch against a portal whose row
        # has since been replaced, so leave it alone.
        if fetch.status in CLOSED_FETCH_STATUSES:
            logger.info(
                "permit_fetch_skipped_closed_row",
                fetch_id=fetch_id,
                status=str(fetch.status),
            )
            return {"success": False, "status": str(fetch.status)}

        # A cancel that landed while the task sat in the queue wins outright:
        # don't resurrect the row to ``in_progress`` only to cancel it a few
        # steps later.
        if fetch.cancel_requested:
            return await _finalize_cancelled(db, fetch, portal_label)

        fetch.status = PermitFetchStatus.in_progress
        fetch.started_at = datetime.now(UTC)
        fetch.error_message = None
        fetch.failure_summary = None
        await _save_fetch(db, fetch)

        # 1. Load config + credential
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config:
            return await _finalize_failed(
                db, fetch, _no_config_failure(portal_label), portal_label
            )

        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return await _finalize_failed(
                db, fetch, _no_credential_failure(portal_label), portal_label
            )

        # 2. Instantiate the portal client. New Mexico runs on its browser
        #    automation (it implements list_vehicles + get_permit_document and
        #    self-manages its browser session, like New York OSCAR); every other
        #    portal prefers the HTTP client and falls back to browser automation.
        portal_client = _get_new_mexico_automation(permit_type, credential, config) or (
            _get_portal_client(permit_type, credential, config)
            or _get_browser_automation(permit_type, credential, config)
        )
        if portal_client is None or not hasattr(portal_client, "list_vehicles"):
            return await _finalize_failed(
                db, fetch, _unsupported_failure(portal_label), portal_label
            )

        # Honor a cancel that arrived while the task sat in the queue, before
        # we pay for a (slow) portal login.
        if await _check_fetch_cancelled(fetch_id):
            return await _finalize_cancelled(db, fetch, portal_label)

        # 3. Establish a session for HTTP-first clients (browser clients such as
        #    Oregon self-manage a session per data operation). The login is
        #    cancellable so a mid-login abort stops promptly and closes any
        #    browser the login opened — uniform across every portal type.
        if isinstance(portal_client, BaseHTTPPermitClient):
            cache = await _get_cookie_cache()
            await _release_db(db)
            try:
                await _await_or_cancel(
                    portal_client.ensure_session(
                        cookie_cache=cache,
                        carrier_id=carrier_id,
                        portal_name=permit_type,
                    ),
                    fetch_id,
                )
            except _FetchCancelled:
                return await _finalize_cancelled(db, fetch, portal_label)
            except Exception as exc:
                # A PermitOperationError already carries the portal's own
                # explanation; anything else is automation noise the operator
                # can't act on, so it is summarized generically.
                return await _finalize_failed(
                    db, fetch, _login_failure(exc, portal_label), portal_label
                )
            finally:
                if cache and hasattr(cache, "_redis"):
                    await cache._redis.aclose()

        # Cancel may have arrived during the (slow) login — bail before the
        # equally slow list_vehicles call so the job closes promptly.
        if await _check_fetch_cancelled(fetch_id):
            return await _finalize_cancelled(db, fetch, portal_label)

        # 4. List all units on the portal. Wrap the (long, browser-backed) call
        #    in a cancel race so an in-flight fetch can be aborted mid-op:
        #    cancelling it unwinds Playwright's cleanup and closes the browser.
        await _release_db(db)
        try:
            raw_vehicles = await _await_or_cancel(
                portal_client.list_vehicles(), fetch_id
            )
        except _FetchCancelled:
            return await _finalize_cancelled(db, fetch, portal_label)
        except Exception as exc:
            return await _finalize_failed(
                db, fetch, _list_failure(exc, portal_label), portal_label
            )

        # De-duplicate the portal units, then persist the snapshot + download
        # each matched unit's permit PDF. The dedupe/clear/match/download/
        # finalize logic is shared with the NY HUT CSV ingestion path
        # (:func:`_ingest_hut_vehicle_list`).
        raw_vehicles = _dedupe_portal_vehicles(raw_vehicles)
        return await _persist_portal_inventory(
            db,
            fetch,
            carrier_id,
            permit_type,
            raw_vehicles,
            portal_client,
            portal_label,
        )


async def _persist_portal_inventory(
    db,
    fetch,
    carrier_id: int,
    permit_type: str,
    raw_vehicles: list[dict],
    portal_client,
    portal_label: str,
) -> dict:
    """Snapshot ``raw_vehicles`` for a fetch run and download matched docs.

    Clears the previous snapshot for the (carrier, permit_type), writes one
    ``PermitPortalVehicle`` per unit (matched *and* unmatched), upserts a
    ``VehiclePermit`` + downloads the permit PDF for matched units, and
    finalizes the ``PermitInventoryFetch`` (status/progress + config sync
    status + notification). Cancellation is cooperative — the loop polls
    ``cancel_requested`` between units. ``raw_vehicles`` is expected to be
    de-duplicated already.

    Shared by the synchronous ``list_vehicles()`` fetch and the asynchronous NY
    HUT CSV ingestion, which differ only in where ``raw_vehicles`` comes from.
    """
    from fleetmule_core.models.driver import Vehicle, VehicleStatus
    from fleetmule_core.models.permit import (
        PermitFetchStatus,
        PermitPortalVehicle,
        PermitStatus,
        VehiclePermit,
    )
    from sqlalchemy import delete
    from sqlmodel import select

    from src.services.permit_document_service import attach_permit_document

    fetch_id = fetch.id

    # Cancel arriving before we persist: close now and DON'T wipe the previous
    # snapshot (the delete below is destructive and irreversible).
    if await _check_fetch_cancelled(fetch_id):
        return await _finalize_cancelled(db, fetch, portal_label)

    # 5. Clear the previous snapshot for this (carrier, permit_type)
    await db.execute(
        delete(PermitPortalVehicle).where(
            PermitPortalVehicle.client_id == carrier_id,
            PermitPortalVehicle.permit_type == permit_type,
        )
    )
    await db.commit()

    total = len(raw_vehicles)
    fetch.total_count = total
    await _save_fetch(db, fetch)

    # 6. Build local-vehicle lookups (VIN first, unit number as fallback)
    #
    # Only in-service units are matchable: the archived/status half of
    # ``permit_enrollment_service._in_service_tractor_scope``, without that
    # helper's ``type == tractor`` clause, so a portal that lists trailers
    # still matches them. Matching an archived or inactive vehicle made the two
    # halves of the permits screen disagree: the portal row was reported
    # "in fleet", while the reverse count (``fleet_tractors_missing``) had
    # already excluded that vehicle — and it minted a ``VehiclePermit`` for a
    # truck the carrier had retired. Keeping trailers matchable cannot
    # reintroduce that disagreement, since that count is built from tractors
    # alone and a trailer is never one of the units it looks for.
    v_result = await db.execute(
        select(Vehicle).where(
            Vehicle.client_id == carrier_id,
            Vehicle.archived_at.is_(None),
            Vehicle.status == VehicleStatus.active,
        )
    )
    local_vehicles = v_result.scalars().all()
    by_vin = {
        v.vin.strip().upper(): v for v in local_vehicles if v.vin and v.vin.strip()
    }
    units: dict[str, list] = {}
    for v in local_vehicles:
        if v.unit_number and v.unit_number.strip():
            units.setdefault(v.unit_number.strip().upper(), []).append(v)
    by_unit = {unit: _pick_unit_match(candidates) for unit, candidates in units.items()}
    by_unit = {unit: v for unit, v in by_unit.items() if v is not None}

    # Vehicles some portal row names by VIN. The unit-number fallback must not
    # hand one of these to a second row: that reported two portal units "in
    # fleet" for one truck, so the screen's "in fleet" count ran ahead of the
    # tractors the reverse count (``fleet_tractors_missing``) saw as enrolled.
    vin_claimed = {
        by_vin[norm["vin"].strip().upper()].id
        for norm in map(_normalize_portal_vehicle, raw_vehicles)
        if norm["vin"] and norm["vin"].strip().upper() in by_vin
    }
    unit_claimed: set[int] = set()

    p_result = await db.execute(
        select(VehiclePermit).where(
            VehiclePermit.client_id == carrier_id,
            VehiclePermit.permit_type == permit_type,
        )
    )
    existing_permits = {p.vehicle_id: p for p in p_result.scalars().all()}

    matched_count = 0
    document_count = 0
    processed = 0
    cancelled = False

    for raw in raw_vehicles:
        # Cooperative cancel — a fresh read sees the endpoint's committed flag.
        if await _check_fetch_cancelled(fetch_id):
            cancelled = True
            break

        norm = _normalize_portal_vehicle(raw)
        vin = norm["vin"]
        unit = norm["unit_number"]
        vehicle = None
        if vin:
            vehicle = by_vin.get(vin.strip().upper())
        if vehicle is None and unit:
            candidate = by_unit.get(unit.strip().upper())
            # Unit numbers are the carrier's own labels and repeat across
            # carriers' portals and fleets; a VIN is not. When both sides carry
            # a VIN and they differ, these are two different trucks that happen
            # to share a number — the direction of a false match is "we believe
            # a truck is permitted when it is not".
            if (
                candidate is not None
                and candidate.id not in vin_claimed
                and candidate.id not in unit_claimed
                and not (vin and candidate.vin and candidate.vin.strip())
            ):
                vehicle = candidate
                unit_claimed.add(candidate.id)

        ppv = PermitPortalVehicle(
            fetch_id=fetch_id,
            client_id=carrier_id,
            permit_type=permit_type,
            vin=vin,
            unit_number=unit,
            plate_number=norm["plate_number"],
            registered_state=norm["registered_state"],
            model_year=norm["model_year"],
            make=norm["make"],
            portal_guid=norm["portal_guid"],
            portal_data=raw,
            matched_vehicle_id=vehicle.id if vehicle else None,
            is_matched=vehicle is not None,
        )

        if vehicle is not None:
            matched_count += 1
            now = datetime.now(UTC)
            permit = existing_permits.get(vehicle.id)
            if permit:
                if not _sync_preserves_status(permit.status):
                    permit.status = PermitStatus.synced
                permit.portal_vehicle_guid = norm["portal_guid"]
                permit.last_synced_at = now
                permit.portal_data = raw
            else:
                permit = VehiclePermit(
                    client_id=carrier_id,
                    vehicle_id=vehicle.id,
                    permit_type=permit_type,
                    status=PermitStatus.synced,
                    portal_vehicle_guid=norm["portal_guid"],
                    last_synced_at=now,
                    portal_data=raw,
                )
            await permit.save(db)
            existing_permits[vehicle.id] = permit

            # Download and store the permit PDF for this unit. Cancellable so a
            # mid-download abort closes the browser and stops promptly, and the
            # DB connection is released first — a browser portal opens a whole
            # Playwright session per document.
            await _release_db(db)
            try:
                pdf_bytes = await _await_or_cancel(
                    _download_permit_doc(portal_client, vin, unit), fetch_id
                )
            except _FetchCancelled:
                cancelled = True
                break
            if pdf_bytes:
                try:
                    filename = _permit_doc_filename(permit_type, unit, vin, permit.id)
                    # A fetch re-reads the permit the vehicle already has, so
                    # the freshly downloaded PDF refreshes that document rather
                    # than adding another copy of it — re-running the fetch used
                    # to leave one more (superseded, but still listed) document
                    # per vehicle per run (ENG-756).
                    doc = await attach_permit_document(
                        db, permit, pdf_bytes, filename=filename, refresh_current=True
                    )
                    ppv.document_id = doc.id
                    document_count += 1
                except Exception as doc_exc:
                    logger.warning(
                        "permit_fetch_doc_attach_failed",
                        carrier_id=carrier_id,
                        permit_type=permit_type,
                        vin=vin,
                        error=str(doc_exc)[:200],
                    )

        await ppv.save(db)
        processed += 1

        # Persist progress periodically so the UI can show a live count.
        if processed % 5 == 0:
            fetch.processed_count = processed
            fetch.matched_count = matched_count
            fetch.document_count = document_count
            await _save_fetch(db, fetch)

    # 7. Finalize the job
    fetch.processed_count = processed
    fetch.matched_count = matched_count
    fetch.document_count = document_count
    fetch.completed_at = datetime.now(UTC)
    fetch.status = (
        PermitFetchStatus.cancelled if cancelled else PermitFetchStatus.completed
    )
    await _save_fetch(db, fetch)

    # Mirrored onto the config through the same fresh-session helper the failure
    # path uses, so a connection dropped during the run can't lose it either.
    await _update_config_sync_status(
        carrier_id, permit_type, "cancelled" if cancelled else "success", None
    )

    await _maybe_notify(fetch, portal_label)

    # The fleet-vs-portal comparison, for sweep-initiated runs only (the flag is
    # on the row, so New York's two-phase CSV ingestion reaches here too). A
    # cancelled run holds a partial snapshot: auditing it would report units as
    # missing that were simply never reached — and, with auto-enrollment on,
    # enrol them.
    if getattr(fetch, "audit_on_complete", False) and not cancelled:
        await _maybe_audit(fetch, portal_label)

    logger.info(
        "permit_fetch_persist_completed",
        carrier_id=carrier_id,
        permit_type=permit_type,
        total=total,
        matched=matched_count,
        documents=document_count,
        cancelled=cancelled,
    )
    return {
        "success": not cancelled,
        "status": fetch.status.value,
        "total": total,
        "matched": matched_count,
        "documents": document_count,
    }


# ── New York HUT "Request Vehicle List" (two-phase, async via email) ───────────


@app.task(
    name="src.workers.tasks.permit_sync.request_hut_vehicle_list",
    bind=True,
    queue="permits",
    max_retries=0,
    soft_time_limit=420,
    time_limit=480,
)
def request_hut_vehicle_list(
    self,
    fetch_id: int,
    carrier_id: int,
    user_id: int | None = None,
) -> dict:
    """Phase 1 of the NY fetch: submit OSCAR's "Request Vehicle List (HUT)" form.

    OSCAR emails the ``HUTVehicleList.CSV`` to the carrier's tagged address; this
    task leaves the fetch ``in_progress`` and returns. Phase 2
    (:func:`ingest_hut_vehicle_list`) completes the job when the CSV arrives, or
    the beat sweeper fails it after the timeout.
    """
    # Opened in the synchronous task body so every `run_async` call below
    # shares one evidence object — see `capture_permit_run`.
    with capture_permit_run():
        try:
            return run_async(_request_hut_vehicle_list(fetch_id, carrier_id))
        except Exception as exc:
            logger.error(
                "permit_hut_request_failed",
                fetch_id=fetch_id,
                carrier_id=carrier_id,
                error=str(exc),
                exc_info=True,
            )
            run_async(_mark_fetch_failed(fetch_id, carrier_id, "new_york", exc))
            raise


async def _request_hut_vehicle_list(fetch_id: int, carrier_id: int) -> dict:
    """Log into OSCAR and submit the HUT request; leave the fetch in_progress."""
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.permit import PermitFetchStatus, PermitInventoryFetch
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential
    from src.services.permit_fetch_service import CLOSED_FETCH_STATUSES
    from src.services.permit_hut_service import hut_reply_address

    permit_type = "new_york"
    portal_label = _portal_label(permit_type)

    async with get_async_db() as db:
        fetch = await db.get(PermitInventoryFetch, fetch_id)
        if not fetch or fetch.client_id != carrier_id:
            logger.warning("permit_hut_request_no_job_row", fetch_id=fetch_id)
            return {"success": False, "error": "Fetch record not found"}

        # Closed while the task sat in the queue (cancelled, or swept) — don't
        # reopen it as ``in_progress`` and fire a second OSCAR request.
        if fetch.status in CLOSED_FETCH_STATUSES:
            logger.info(
                "permit_hut_request_skipped_closed_row",
                fetch_id=fetch_id,
                status=str(fetch.status),
            )
            return {"success": False, "status": str(fetch.status)}
        if fetch.cancel_requested:
            return await _finalize_cancelled(db, fetch, portal_label)

        fetch.status = PermitFetchStatus.in_progress
        fetch.started_at = datetime.now(UTC)
        fetch.error_message = None
        fetch.failure_summary = None
        await _save_fetch(db, fetch)

        # Load config + credential.
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        config = (await db.execute(stmt)).scalars().first()
        if not config:
            return await _finalize_failed(
                db, fetch, _no_config_failure(portal_label), portal_label
            )
        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return await _finalize_failed(
                db, fetch, _no_credential_failure(portal_label), portal_label
            )

        # Honor a cancel that arrived while the task sat in the queue.
        if await _check_fetch_cancelled(fetch_id):
            return await _finalize_cancelled(db, fetch, portal_label)

        automation = _get_browser_automation(permit_type, credential, config)
        if automation is None or not hasattr(automation, "request_vehicle_list"):
            return await _finalize_failed(
                db, fetch, _unsupported_failure(portal_label), portal_label
            )

        # Routed back by carrier id (the fetch is one-per-carrier), not fetch id.
        reply_email = hut_reply_address(carrier_id)
        await _release_db(db)
        try:
            result = await _await_or_cancel(
                automation.request_vehicle_list(reply_email), fetch_id
            )
        except _FetchCancelled:
            return await _finalize_cancelled(db, fetch, portal_label)
        except Exception as exc:
            return await _finalize_failed(
                db,
                fetch,
                failure_summary_from_exception(
                    exc,
                    title=f"Could not request the {portal_label} vehicle list",
                    category="portal_error",
                    portal_issue=(
                        f"The {portal_label} portal did not accept the "
                        "vehicle-list request."
                    ),
                    suggested_action=(
                        "Run Fetch Inventory again in a few minutes. If it keeps "
                        "failing, the portal is likely down or under maintenance."
                    ),
                ),
                portal_label,
            )

        if not result or not result.get("success"):
            return await _finalize_failed(
                db,
                fetch,
                PermitFailureSummary(
                    title=f"{portal_label} rejected the vehicle-list request",
                    # The automation's own message when it reads as copy for a
                    # person; never a raw portal/exception string.
                    detail=_safe_detail(
                        (result or {}).get("message"),
                        "The portal did not accept the vehicle-list request.",
                    ),
                    category="portal_rejected",
                    portal_issue=(
                        f"The {portal_label} portal turned down the request."
                    ),
                    suggested_action="Run Fetch Inventory again in a few minutes.",
                ),
                portal_label,
            )

        # If the user cancelled while the OSCAR request was completing, honor it
        # rather than resurrecting the job to ``in_progress`` (the request
        # finishing first is a race with the cooperative cancel poll).
        if await _check_fetch_cancelled(fetch_id):
            return await _finalize_cancelled(db, fetch, portal_label)

        # Leave the fetch ``in_progress`` — the CSV arrives by email (phase 2
        # completes it, or the beat sweeper fails it after the timeout). Keep
        # ``started_at`` as the request time so the timeout is measured from it.
        fetch.status = PermitFetchStatus.in_progress
        await _save_fetch(db, fetch)
        # One last look for a cancel that landed between the check above and
        # this write: nothing polls a New York fetch once it is parked waiting
        # for the CSV, so a resurrected row would sit "in progress" until the
        # email-timeout sweeper eventually failed it hours later.
        if await _check_fetch_cancelled(fetch_id):
            return await _finalize_cancelled(db, fetch, portal_label)
        logger.info(
            "permit_hut_request_submitted",
            fetch_id=fetch_id,
            carrier_id=carrier_id,
            series=result.get("series"),
        )
        return {"success": True, "status": fetch.status.value}


@app.task(
    name="src.workers.tasks.permit_sync.ingest_hut_vehicle_list",
    bind=True,
    queue="permits",
    max_retries=0,
    soft_time_limit=900,
    time_limit=960,
)
def ingest_hut_vehicle_list(
    self,
    carrier_id: int,
    resend_email_id: str,
    attachment_id: str,
) -> dict:
    """Phase 2 of the NY fetch: parse the emailed HUT CSV into the snapshot.

    Triggered by the inbound-email router when OSCAR's ``HUTVehicleList.CSV``
    lands at the carrier's tagged address. Resolves the carrier's single NY
    fetch record, downloads the CSV, parses it, and reuses
    :func:`_persist_portal_inventory` to snapshot the units, upsert matched
    ``VehiclePermit`` rows, and download their permit PDFs.
    """
    try:
        return run_async(
            _ingest_hut_vehicle_list(carrier_id, resend_email_id, attachment_id)
        )
    except Exception as exc:
        logger.error(
            "permit_hut_ingest_failed",
            carrier_id=carrier_id,
            error=str(exc),
            exc_info=True,
        )
        raise


async def _download_resend_attachment(
    resend_email_id: str, attachment_id: str
) -> bytes | None:
    """Resolve a Resend inbound attachment's presigned URL and download it."""
    import httpx

    from src.services.unifiedchat_service.providers import get_resend_email_service

    att = await asyncio.to_thread(
        get_resend_email_service().get_received_attachment,
        resend_email_id,
        attachment_id,
    )
    url = getattr(att, "download_url", "") or ""
    if not url:
        return None
    async with httpx.AsyncClient(timeout=30.0) as http:
        resp = await http.get(url)
        resp.raise_for_status()
        return resp.content


async def _ingest_hut_vehicle_list(
    carrier_id: int, resend_email_id: str, attachment_id: str
) -> dict:
    """Download + parse the HUT CSV and persist it as the NY inventory snapshot."""
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.permit import PermitFetchStatus, PermitInventoryFetch
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential
    from src.services.permit_hut_service import parse_hut_vehicle_list_csv

    permit_type = "new_york"
    portal_label = _portal_label(permit_type)

    async with get_async_db() as db:
        # The fetch is one-per-carrier; resolve the carrier's NY record.
        fetch = (
            (
                await db.execute(
                    select(PermitInventoryFetch)
                    .where(
                        PermitInventoryFetch.client_id == carrier_id,
                        PermitInventoryFetch.permit_type == permit_type,
                    )
                    .order_by(PermitInventoryFetch.id.desc())
                    .limit(1)
                )
            )
            .scalars()
            .first()
        )
        if not fetch:
            logger.warning("permit_hut_ingest_no_fetch", carrier_id=carrier_id)
            return {"success": False, "error": "Fetch not found"}
        # Idempotency: only a fetch still waiting for its CSV (in_progress)
        # accepts one. A resend/retry arriving after completion (or for a
        # cancelled/failed/timed-out fetch) is dropped so we never re-run the
        # download or clobber a finished snapshot.
        if fetch.status != PermitFetchStatus.in_progress:
            logger.info(
                "permit_hut_ingest_skip_not_in_progress",
                carrier_id=carrier_id,
                fetch_id=fetch.id,
                status=str(fetch.status),
            )
            return {"success": True, "skipped": True, "status": fetch.status.value}

        # Download + parse the CSV.
        try:
            csv_bytes = await _download_resend_attachment(
                resend_email_id, attachment_id
            )
        except Exception as exc:
            return await _finalize_failed(
                db,
                fetch,
                failure_summary_from_exception(
                    exc,
                    title=f"Could not open the {portal_label} vehicle-list email",
                    category="attachment_unavailable",
                    suggested_action=(
                        "Run Fetch Inventory again to request a new vehicle list."
                    ),
                ),
                portal_label,
            )
        if not csv_bytes:
            return await _finalize_failed(
                db,
                fetch,
                PermitFailureSummary(
                    title=f"The {portal_label} vehicle-list email had no data",
                    detail=(
                        "The portal's email arrived but the attached vehicle "
                        "list was empty."
                    ),
                    category="attachment_empty",
                    portal_issue=(
                        f"The {portal_label} portal sent an empty vehicle list."
                    ),
                    suggested_action=(
                        "Run Fetch Inventory again to request a new vehicle list."
                    ),
                ),
                portal_label,
            )
        try:
            raw_vehicles = parse_hut_vehicle_list_csv(csv_bytes)
        except Exception as exc:
            return await _finalize_failed(
                db,
                fetch,
                failure_summary_from_exception(
                    exc,
                    title=f"Could not read the {portal_label} vehicle list",
                    category="attachment_unreadable",
                    portal_issue=(
                        f"The {portal_label} portal's vehicle list was not in "
                        "the expected format."
                    ),
                    suggested_action=(
                        "Run Fetch Inventory again to request a new vehicle list."
                    ),
                ),
                portal_label,
            )

        # Load config + credential (the NY automation downloads the permit PDFs).
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        config = (await db.execute(stmt)).scalars().first()
        if not config:
            return await _finalize_failed(
                db, fetch, _no_config_failure(portal_label), portal_label
            )
        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return await _finalize_failed(
                db, fetch, _no_credential_failure(portal_label), portal_label
            )

        # The fetch is already ``in_progress`` (it has been since phase 1); the
        # persist helper drives it through to ``completed``.
        portal_client = _get_browser_automation(permit_type, credential, config)
        raw_vehicles = _dedupe_portal_vehicles(raw_vehicles)
        logger.info(
            "permit_hut_ingest_persisting",
            carrier_id=carrier_id,
            fetch_id=fetch.id,
            units=len(raw_vehicles),
        )
        return await _persist_portal_inventory(
            db,
            fetch,
            carrier_id,
            permit_type,
            raw_vehicles,
            portal_client,
            portal_label,
        )


@app.task(
    name="src.workers.tasks.permit_sync.sweep_stale_hut_requests",
    soft_time_limit=120,
    time_limit=180,
)
def sweep_stale_hut_requests() -> dict:
    """Beat task: fail NY fetches waiting for a CSV email past the timeout."""
    return run_async(_sweep_stale_hut_requests())


async def _sweep_stale_hut_requests() -> dict:
    from datetime import timedelta

    from fleetmule_core.models.permit import (
        PermitFetchStatus,
        PermitInventoryFetch,
        PermitType,
    )
    from sqlmodel import select

    from src.settings.settings import get_settings

    timeout_hours = get_settings().permits.hut_email_timeout_hours
    cutoff = datetime.now(UTC) - timedelta(hours=timeout_hours)
    swept = 0

    async with get_async_db() as db:
        # NY parks its fetch in ``in_progress`` while it waits for OSCAR's CSV
        # email (no worker is polling). A NY fetch still ``in_progress`` past the
        # timeout means the email never arrived — fail it. Scoped to New York so
        # a genuinely-running fetch on another portal is never touched.
        result = await db.execute(
            select(PermitInventoryFetch).where(
                PermitInventoryFetch.permit_type == PermitType.new_york,
                PermitInventoryFetch.status == PermitFetchStatus.in_progress,
                PermitInventoryFetch.started_at.is_not(None),
                PermitInventoryFetch.started_at < cutoff,
            )
        )
        stale = result.scalars().all()
        for fetch in stale:
            portal_label = _portal_label(str(fetch.permit_type))
            await _finalize_failed(
                db,
                fetch,
                PermitFailureSummary(
                    title=f"{portal_label} never sent the vehicle list",
                    detail=(
                        "The vehicle-list request was submitted, but the portal "
                        f"did not email the list within {timeout_hours} hours."
                    ),
                    category="portal_timeout",
                    portal_issue=(
                        f"The {portal_label} portal did not return the vehicle "
                        "list in time."
                    ),
                    suggested_action="Run Fetch Inventory again to re-request it.",
                ),
                portal_label,
            )
            swept += 1

    if swept:
        logger.info("permit_hut_sweep_failed_stale", count=swept)
    return {"swept": swept}


@app.task(
    name="src.workers.tasks.permit_sync.sweep_stale_inventory_fetches",
    soft_time_limit=120,
    time_limit=180,
)
def sweep_stale_inventory_fetches() -> dict:
    """Beat task: close inventory-fetch runs that no worker is executing.

    A run is only moved out of ``pending``/``in_progress`` by the task that owns
    it, so a task that never ran (revoked while queued, worker down, message
    lost on a restart) or that died mid-run leaves the row live forever — the
    UI shows "Queued…" indefinitely and every later fetch for that portal gets
    a 409. This is the backstop that closes them.
    """
    return run_async(_sweep_stale_inventory_fetches())


async def _sweep_stale_inventory_fetches() -> dict:
    from src.services.permit_fetch_service import sweep_stale_fetches

    swept: dict[str, int] = {}

    async with get_async_db() as db:
        # The closing itself is shared with the API's startup reconciliation;
        # telling the requester about it is this path's job.
        for fetch, reason in await sweep_stale_fetches(db):
            logger.info(
                "permit_fetch_sweep_closed_stale",
                fetch_id=fetch.id,
                carrier_id=fetch.client_id,
                permit_type=str(fetch.permit_type),
                status=str(fetch.status),
                reason=reason,
            )
            await _maybe_notify(fetch, _portal_label(str(fetch.permit_type)))
            swept[reason] = swept.get(reason, 0) + 1

    if swept:
        logger.info("permit_fetch_swept_stale", counts=swept)
    return {"swept": swept}


@app.task(
    name="src.workers.tasks.permit_sync.sweep_stale_permit_runs",
    soft_time_limit=120,
    time_limit=180,
)
def sweep_stale_permit_runs() -> dict:
    """Beat task: close permit-acquisition runs that no worker is executing.

    A run only leaves ``queued``/``running`` when the task that owns it writes
    the outcome, so a task that never ran (worker down, message lost on a
    restart) or that died mid-run leaves the row claiming to be live forever.

    Readers already apply the same freshness cutoff, so this is not what keeps
    the permit page honest or what stops an abandoned run blocking the next
    request — both hold without it. What it fixes is the record: without this,
    a run's stored status is a claim nobody ever retracts, and every later
    count of how permit requests turned out is wrong by however many workers
    have died.
    """
    return run_async(_sweep_stale_permit_runs())


async def _sweep_stale_permit_runs() -> dict:
    from src.services.permit_run_service import expire_stale_permit_runs

    async with get_async_db() as db:
        expired = await expire_stale_permit_runs(db)

    return {"expired": expired}


# ── list_vehicles_browser ─────────────────────────────────────────────────────


@app.task(
    name="src.workers.tasks.permit_sync.list_vehicles_browser",
    bind=True,
    queue="permits",
    max_retries=2,
    retry_backoff=True,
    soft_time_limit=420,
    time_limit=480,
)
def list_vehicles_browser(
    self,
    carrier_id: int,
    permit_type: str,
    user_id: int | None = None,
) -> dict:
    """List vehicles from a browser-based portal (OR/NM/NY).

    Runs in the browser-worker where Playwright + Chromium are installed.
    Returns ``{"success": True, "vehicles": [...]}`` on success.
    """
    # Opened in the synchronous task body so every `run_async` call below
    # shares one evidence object — see `capture_permit_run`.
    with capture_permit_run():
        try:
            return run_async(_list_vehicles_browser(carrier_id, permit_type, user_id))
        except Exception as exc:
            logger.error(
                "permit_list_vehicles_browser_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(exc),
                exc_info=True,
            )
            try:
                self.retry(exc=exc)
            except self.MaxRetriesExceededError:
                raise


async def _list_vehicles_browser(
    carrier_id: int,
    permit_type: str,
    user_id: int | None,
) -> dict:
    """Load credentials, launch browser, list vehicles from the portal."""
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential

    async with get_async_db() as db:
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config:
            return {
                "success": False,
                "error": "No active permit config for this portal",
            }

        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return {
                "success": False,
                "error": (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
            }

        portal_client = _get_portal_client(permit_type, credential, config)
        if not portal_client:
            return {"success": False, "error": f"No client for {permit_type}"}

        report = _failure_reporter(
            source="list_vehicles",
            operation="List portal vehicles",
            permit_type=permit_type,
            carrier_id=carrier_id,
            user_id=user_id,
        )

        # Kentucky (and any future HTTP-based portal) requires an explicit
        # session login before data operations — the httpx client reads
        # cookies from self._cookies which is empty until ensure_session()
        # populates it.  Oregon WMT is self-contained (each data method
        # opens its own Playwright browser session) so ensure_session is a
        # no-op for it, but calling it unconditionally is harmless.
        from fleetmule_core.integrations.permits.http_base import (
            BaseHTTPPermitClient,
        )

        if isinstance(portal_client, BaseHTTPPermitClient):
            cache = await _get_cookie_cache()
            await _release_db(db)
            try:
                await portal_client.ensure_session(
                    cookie_cache=cache,
                    carrier_id=carrier_id,
                    portal_name=permit_type,
                )
            except PermitOperationError as exc:
                logger.warning(
                    "permit_list_vehicles_browser_login_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    category=exc.summary.category,
                )
                await report(exc.summary)
                return _failure_result(exc)
            except Exception as login_exc:
                logger.warning(
                    "permit_list_vehicles_browser_login_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    error=str(login_exc),
                )
                # Unclassified, so `_looks_like_operator_error` cannot suppress
                # it — which is what we want: an unexpected login crash is
                # exactly the case engineering has to see.
                await report(None, f"Portal login failed: {str(login_exc)[:200]}")
                return {
                    "success": False,
                    "error": "login_failed",
                    "message": f"Portal login failed: {str(login_exc)[:200]}",
                }
            finally:
                if cache and hasattr(cache, "_redis"):
                    await cache._redis.aclose()

        await _release_db(db)
        try:
            raw_vehicles = await portal_client.list_vehicles()
        except PermitOperationError as exc:
            logger.warning(
                "permit_list_vehicles_browser_list_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                category=exc.summary.category,
            )
            await report(exc.summary)
            return _failure_result(exc)

        # Normalise to snake_case so the frontend PortalVehicleRead type
        # works regardless of which portal returned the data.  Raw dicts
        # from different portals use PascalCase (Oregon/KY) or mixed keys.
        vehicles = [
            {
                "vin": v.get("VIN"),
                "unit_number": v.get("UnitNumber"),
                "plate_number": v.get("PlateNumber"),
                "registered_state": v.get("RegisteredState"),
                "model_year": v.get("ModelYear"),
                "make": v.get("MakeDescription") or v.get("Make"),
                "body_style": v.get("BodyStyle") or v.get("BodyClass"),
                "fuel_type": v.get("FuelType") or v.get("EngineType"),
                "combined_gross_weight": v.get("CombinedGrossWeight"),
                "activity_date": v.get("ActivityDate"),
                "portal_guid": v.get("PortalGUID"),
            }
            for v in raw_vehicles
        ]

        logger.info(
            "permit_list_vehicles_browser_success",
            carrier_id=carrier_id,
            permit_type=permit_type,
            count=len(vehicles),
        )
        return {"success": True, "vehicles": vehicles}


# ── add_vehicle_to_portal ──────────────────────────────────────────────────────


@app.task(
    name="src.workers.tasks.permit_sync.add_vehicle_to_portal",
    bind=True,
    queue="permits",
    max_retries=3,
    retry_backoff=True,
    soft_time_limit=420,
    time_limit=480,
)
def add_vehicle_to_portal(
    self,
    carrier_id: int,
    permit_type: str,
    vehicle_id: int,
    user_id: int | None = None,
    overrides: dict | None = None,
) -> dict:
    """Add a vehicle to the portal inventory."""
    # Opened in the synchronous task body so every `run_async` call below
    # shares one evidence object — see `capture_permit_run`.
    with capture_permit_run():
        try:
            return run_async(
                _add_vehicle(
                    carrier_id, permit_type, vehicle_id, user_id, overrides or {}
                )
            )
        except Exception as exc:
            logger.error(
                "permit_add_vehicle_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vehicle_id=vehicle_id,
                error=str(exc),
                exc_info=True,
            )
            try:
                self.retry(exc=exc)
            except self.MaxRetriesExceededError:
                raise


async def _add_vehicle(
    carrier_id: int,
    permit_type: str,
    vehicle_id: int,
    user_id: int | None,
    overrides: dict,
) -> dict:
    """Load vehicle + credentials, build the portal payload, call add_vehicle."""
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.driver import Vehicle
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential

    async with get_async_db() as db:
        # Load vehicle
        vehicle = await db.get(Vehicle, vehicle_id)
        if not vehicle or vehicle.client_id != carrier_id:
            return {"success": False, "error": "Vehicle not found"}

        # Load config + credential
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config:
            return {
                "success": False,
                "error": "No active permit config for this portal",
            }

        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return {
                "success": False,
                "error": (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
            }

        portal_client = _get_portal_client(permit_type, credential, config)
        if not portal_client:
            return {"success": False, "error": f"No client for {permit_type}"}

        report = _failure_reporter(
            source="add_vehicle",
            operation="Add vehicle to portal",
            permit_type=permit_type,
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            vin=vehicle.vin,
            user_id=user_id,
        )

        cache = await _get_cookie_cache()
        await _release_db(db)
        try:
            await portal_client.ensure_session(
                cookie_cache=cache,
                carrier_id=carrier_id,
                portal_name=permit_type,
            )
        except PermitOperationError as exc:
            logger.warning(
                "permit_add_vehicle_login_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vehicle_id=vehicle_id,
                category=exc.summary.category,
            )
            await report(exc.summary)
            return _failure_result(exc)
        finally:
            if cache:
                await cache._redis.aclose()

        # Build vehicle data using overrides or vehicle model fields
        vehicle_data = {
            "VIN": vehicle.vin,
            "UnitNumber": overrides.get("unit_number") or vehicle.unit_number or "",
            "PlateNumber": overrides.get("plate_number") or "",
            "RegisteredState": overrides.get("registered_state")
            or vehicle.license_plate_state
            or "",
            "CombinedGrossWeight": str(overrides.get("combined_gross_weight") or 80000),
            "Country": "US",
            "ModelYear": str(getattr(vehicle, "year", "") or ""),
            "Make": getattr(vehicle, "make", "") or "",
            # Engine/fuel type drives portals' Fuel Type field (e.g. CA CTC).
            "EngineType": getattr(vehicle, "engine_type", "") or "",
            "FuelType": getattr(vehicle, "fuel_type", "") or "",
        }

        op_result = await portal_client.add_vehicle(vehicle_data)
        logger.info(
            "permit_add_vehicle_result",
            carrier_id=carrier_id,
            permit_type=permit_type,
            vehicle_id=vehicle_id,
            success=op_result.success,
            message=op_result.message,
        )
        if not op_result.success:
            await report(op_result.failure, op_result.message)
        return _op_result_payload(op_result)


# ── remove_vehicle_from_portal ─────────────────────────────────────────────────


def _unknown_cancellation_outcome(*, portal_call_attempted: bool) -> dict:
    """Result for a cancellation that died without classifying itself.

    Two different facts, and the difference is the whole point. A failure
    before anything was sent to the portal leaves the registration untouched,
    so saying "try again" is safe and true. A failure once the portal call was
    under way leaves the outcome genuinely unknown — the cancellation may have
    landed — and telling the operator to try again there is how a re-bought
    permit gets cancelled a second time.

    Both branches are read by the web UI and by Molly, and both act on what
    this says. So the ambiguous case asserts nothing it cannot back: it names
    the uncertainty and sends the reader to the portal, which is the only
    place that holds the answer.
    """
    if portal_call_attempted:
        return {
            "success": False,
            "error": "automation_error",
            "message": (
                "The cancellation stopped partway through and its outcome is "
                "unknown. Check the portal before trying again."
            ),
            "failure": {
                "title": "This cancellation did not finish",
                "detail": (
                    "The request reached the state portal but stopped before "
                    "confirming. The permit may or may not have been "
                    "cancelled, and our records were not updated either way."
                ),
                "category": "automation_error",
                "suggested_action": (
                    "Check the vehicle in the state portal before doing "
                    "anything else. Do not run the cancellation again until "
                    "you know whether the first one went through — a second "
                    "run can cancel a permit that was bought again."
                ),
                "portal_issue": None,
                "portal_name": None,
                "retry_eligible": False,
                "evidence": {},
            },
        }
    return {
        "success": False,
        "error": "automation_error",
        "message": (
            "The cancellation could not be started. Nothing was sent to the "
            "portal, so the permit is unchanged."
        ),
        "failure": {
            "title": "This cancellation could not be started",
            "detail": (
                "The request stopped before anything was sent to the state "
                "portal. The permit is untouched and nothing was cancelled."
            ),
            "category": "automation_error",
            "suggested_action": "Try again in a few minutes.",
            "portal_issue": None,
            "portal_name": None,
            "retry_eligible": False,
            "evidence": {},
        },
    }


@app.task(
    name="src.workers.tasks.permit_sync.remove_vehicle_from_portal",
    bind=True,
    queue="permits",
    # Deliberately no retries. Every other permit task can be re-run at worst
    # for the cost of a wasted portal session; this one ends a registration
    # with the state, irreversibly and with no refund on most portals. An
    # automatic retry cannot tell a failure that never reached the portal from
    # one that reached it and then lost the connection, so it would ask the
    # state to cancel a vehicle that may already be cancelled — or one the
    # carrier has since re-registered.
    #
    # Pricing the two misfires decides the direction: without retries a
    # transient blip before the portal call surfaces as a failure the operator
    # re-runs by hand — cheap, loud, and their choice. With them, the misfire
    # is a second real cancellation — expensive, silent, and irreversible.
    max_retries=0,
    soft_time_limit=420,
    time_limit=480,
)
def remove_vehicle_from_portal(
    self,
    carrier_id: int,
    permit_type: str,
    vin: str,
    portal_vehicle_guid: str,
    user_id: int | None = None,
) -> dict:
    """Remove a vehicle from the portal inventory."""
    # Opened in the synchronous task body so every `run_async` call below
    # shares one evidence object — see `capture_permit_run`.
    with capture_permit_run():
        # The one fact the handler below cannot recover on its own: an
        # exception can arrive at any point (a soft time limit is raised into
        # whatever frame is running), and what the operator must be told
        # depends entirely on whether the portal was reached before it did.
        progress = {"portal_call_attempted": False}
        try:
            return run_async(
                _remove_vehicle(
                    carrier_id,
                    permit_type,
                    vin,
                    portal_vehicle_guid,
                    user_id,
                    progress=progress,
                )
            )
        except Exception as exc:
            logger.error(
                "permit_remove_vehicle_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vin=vin,
                error=str(exc),
                exc_info=True,
            )
            # Returned rather than raised so the surface gets a result it can
            # read. A raised exception reaches the poller as an unclassified
            # death, and the only honest thing it can say then is "we do not
            # know" — which is a worse answer than the one available here,
            # where the coroutine has already recorded whether the portal was
            # reached.
            return _unknown_cancellation_outcome(
                portal_call_attempted=progress["portal_call_attempted"]
            )


async def _remove_vehicle(
    carrier_id: int,
    permit_type: str,
    vin: str,
    portal_vehicle_guid: str,
    user_id: int | None,
    *,
    progress: dict[str, bool] | None = None,
) -> dict:
    """Load credentials, call remove_vehicle on the portal client.

    *progress* is an out-channel, not an input: the flag is flipped the
    instant the portal call is entered, so a caller holding the dict can tell
    a failure that never reached the state from one that may already have
    cancelled. It only matters when this coroutine does not get to return —
    a soft time limit, a killed connection — which is exactly when the
    difference is worth the most. Callers that never see such a failure (the
    tests) can leave it off.
    """
    from fleetmule_core.integrations.permits.http_base import BaseHTTPPermitClient
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential

    async with get_async_db() as db:
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config:
            return {
                "success": False,
                "error": "No active permit config for this portal",
            }

        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return {
                "success": False,
                "error": (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
            }

        # New Mexico cancels through its browser automation (see
        # _get_new_mexico_automation), most portals through their HTTP client,
        # and New York through the browser automation that owns the OSCAR
        # cancel wizard — it has no HTTP client to fall back on.
        portal_client = (
            _get_new_mexico_automation(permit_type, credential, config)
            or _get_portal_client(permit_type, credential, config)
            or _get_browser_automation(permit_type, credential, config)
        )
        # Not every automation implements cancellation — the browser fallback
        # in particular serves credential verification for portals that have no
        # cancel flow. Checking here turns that into a clean failure instead of
        # an AttributeError the task would retry.
        if portal_client is None or not hasattr(portal_client, "remove_vehicle"):
            return {"success": False, "error": f"No client for {permit_type}"}

        report = _failure_reporter(
            source="remove_vehicle",
            operation="Remove vehicle from portal",
            permit_type=permit_type,
            carrier_id=carrier_id,
            vin=vin,
            user_id=user_id,
        )

        # Browser automations open and log into their own browser per operation
        # and have no cookie-backed session to establish.
        if isinstance(portal_client, BaseHTTPPermitClient):
            cache = await _get_cookie_cache()
            await _release_db(db)
            try:
                await portal_client.ensure_session(
                    cookie_cache=cache,
                    carrier_id=carrier_id,
                    portal_name=permit_type,
                )
            except PermitOperationError as exc:
                logger.warning(
                    "permit_remove_vehicle_login_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    vin=vin,
                    category=exc.summary.category,
                )
                await report(exc.summary)
                return _failure_result(exc)
            finally:
                if cache:
                    await cache._redis.aclose()

        # The snapshot row is deleted below, after a removal that runs a browser
        # for minutes on some portals — don't hold the connection through it.
        await _release_db(db)
        if progress is not None:
            # Set before the await, not after: everything past this line is
            # ambiguous, including the await never returning.
            progress["portal_call_attempted"] = True
        try:
            op_result = await portal_client.remove_vehicle(vin, portal_vehicle_guid)
        except PermitOperationError as exc:
            # A structured portal failure (e.g. the portal page never loaded).
            # Surface it for the failure modal instead of retrying blindly — a
            # removal is irreversible, so a blind retry is the wrong default.
            logger.warning(
                "permit_remove_vehicle_portal_error",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vin=vin,
                category=exc.summary.category,
            )
            await report(exc.summary)
            return _failure_result(exc)
        except Exception as exc:
            # Anything the automation did not classify — a browser timeout, a
            # dropped connection. Converted here rather than allowed to escape
            # because escaping makes it an unclassified task death, and the
            # only thing the poller can say about one of those is "we do not
            # know" for every task alike. Here the portal call is known to
            # have been under way, so the operator gets the specific warning.
            logger.error(
                "permit_remove_vehicle_unclassified_error",
                carrier_id=carrier_id,
                permit_type=permit_type,
                vin=vin,
                error=str(exc),
                exc_info=True,
            )
            return _unknown_cancellation_outcome(portal_call_attempted=True)

        logger.info(
            "permit_remove_vehicle_result",
            carrier_id=carrier_id,
            permit_type=permit_type,
            vin=vin,
            success=op_result.success,
            message=op_result.message,
        )

        # "Our records agree with the portal." True on the failure paths too:
        # nothing changed on either side, so there is nothing to reconcile.
        records_updated = True
        if op_result.success:
            # The unit is gone from the real portal — bring our own records in
            # line: drop it from the persisted snapshot so the settings UI's
            # "fetched results" table reflects the removal without a fresh full
            # fetch, and retire the permit so it stops reading as active.
            #
            # Both writes commit together, and any failure is swallowed on
            # purpose. The portal has already cancelled, irreversibly; letting
            # a database error escape would hand the task to Celery's retry,
            # which would ask the portal to cancel a second time. The caller is
            # told the cancellation succeeded — because it did — with
            # ``records_updated`` false so the surface can flag the stale row.
            from fleetmule_core.models.permit import PermitPortalVehicle
            from sqlalchemy import delete

            from src.services.permit_vin_match import vin_matches

            try:
                # Identify the row by the VIN that was actually removed. Only
                # Kentucky exposes a real per-vehicle GUID; VIN-keyed portals
                # (Oregon, New Mexico) send back a unit number, and rows
                # snapshotted before that was captured have no portal_guid at
                # all, so a GUID-only match would leave the unit in the table.
                await db.execute(
                    delete(PermitPortalVehicle).where(
                        PermitPortalVehicle.client_id == carrier_id,
                        PermitPortalVehicle.permit_type == permit_type,
                        (
                            vin_matches(PermitPortalVehicle.vin, vin)
                            if vin
                            else PermitPortalVehicle.portal_guid == portal_vehicle_guid
                        ),
                    )
                )
                await _mark_permits_cancelled(db, carrier_id, permit_type, vin)
                await db.commit()
            except Exception as exc:
                records_updated = False
                # The rollback is part of the swallowing, so it has to be
                # swallowed too. What sends us here is usually a connection
                # that did not survive the browser call, and rolling back a
                # dead connection raises again — out of this handler, past
                # the guard, into Celery's retry, which would ask the portal
                # to cancel a vehicle it has already irreversibly cancelled.
                # The bookkeeping is already lost at this point; a failed
                # rollback only decides whether that stays a bookkeeping
                # problem or becomes a second real-world cancellation.
                try:
                    await db.rollback()
                except Exception:
                    logger.warning(
                        "permit_cancel_rollback_failed",
                        carrier_id=carrier_id,
                        permit_type=permit_type,
                        exc_info=True,
                    )
                logger.error(
                    "permit_cancel_bookkeeping_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    vin=vin,
                    error=str(exc),
                    exc_info=True,
                )

        if not op_result.success:
            await report(op_result.failure, op_result.message)
        return {**_op_result_payload(op_result), "records_updated": records_updated}


async def _mark_permits_cancelled(
    db,
    carrier_id: int,
    permit_type: str,
    vin: str,
) -> None:
    """Flip the carrier's live permit records for *vin* to ``cancelled``.

    Without this the portal registration is gone but the permit still reads as
    active everywhere the user looks — the vehicle's permit tab, the carrier
    summary, and the renewal sweep, which would go on to re-order a permit the
    carrier deliberately cancelled.

    Only ``completed`` and ``synced`` rows are touched: those are the two that
    represent a permit the portal is actually holding. ``failed`` and
    ``expired`` are already terminal and rewriting them would erase why they
    ended, and an in-flight acquisition (``pending`` / ``triggered`` /
    ``in_progress``) is a different job whose own completion path owns its
    status — stamping it here would race that writer.

    Runs inside the caller's transaction so the permit status and the snapshot
    deletion commit together; a partial commit would leave exactly the
    inconsistency this fixes.
    """
    from fleetmule_core.models.driver import Vehicle
    from fleetmule_core.models.permit import PermitStatus, VehiclePermit
    from sqlalchemy import update
    from sqlmodel import select

    from src.services.permit_vin_match import vin_matches

    if not vin:
        return

    # The portals answer in VINs; permits are keyed by vehicle. Scope the
    # lookup to the carrier so a VIN shared across tenants cannot cross over.
    #
    # ``vehicles.vin`` carries no index, but ``client_id`` does and leads the
    # predicate, so this reads one carrier's vehicles and filters — bounded by
    # fleet size, not table size. A dedicated vin index would buy little here
    # and cost every vehicle write, and this path runs once per cancellation.
    vehicle_ids = (
        (
            await db.execute(
                select(Vehicle.id).where(
                    Vehicle.client_id == carrier_id,
                    vin_matches(Vehicle.vin, vin),
                )
            )
        )
        .scalars()
        .all()
    )
    if not vehicle_ids:
        logger.info(
            "permit_cancel_no_matching_vehicle",
            carrier_id=carrier_id,
            permit_type=permit_type,
            vin=vin,
        )
        return

    result = await db.execute(
        update(VehiclePermit)
        .where(
            VehiclePermit.client_id == carrier_id,
            VehiclePermit.permit_type == permit_type,
            VehiclePermit.vehicle_id.in_(vehicle_ids),
            VehiclePermit.status.in_([PermitStatus.completed, PermitStatus.synced]),
        )
        .values(status=PermitStatus.cancelled)
    )
    logger.info(
        "permit_records_marked_cancelled",
        carrier_id=carrier_id,
        permit_type=permit_type,
        vin=vin,
        updated=result.rowcount or 0,
    )


# ── verify_portal_credentials ──────────────────────────────────────────────────


@app.task(
    name="src.workers.tasks.permit_sync.verify_portal_credentials",
    bind=True,
    queue="permits",
    max_retries=1,
    soft_time_limit=420,
    time_limit=480,
)
def verify_portal_credentials(
    self,
    carrier_id: int,
    permit_type: str,
    user_id: int | None = None,
) -> dict:
    """Verify portal credentials by attempting a login session."""
    with capture_permit_run():
        try:
            return run_async(_verify_credentials(carrier_id, permit_type, user_id))
        except Exception as exc:
            logger.error(
                "permit_credential_verify_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(exc),
                exc_info=True,
            )
            try:
                self.retry(exc=exc)
            except self.MaxRetriesExceededError:
                raise


async def _alert_credential_verify_failure(
    db,
    carrier_id: int,
    permit_type: str,
    *,
    error_message: str,
    summary: PermitFailureSummary | None = None,
    suppress: bool = False,
) -> None:
    """File/bump a Linear issue and ping developers for a failed credential
    check, without ever letting an alerting problem surface to the operator
    verifying their login.

    ``suppress=True`` skips this entirely — used by the R2 health check
    (``permit_health.py``), which runs its own ``is_health_check=True`` alert
    under its own policy (2-consecutive-transient-failures, its own
    ``health:``-prefixed Linear fingerprint) immediately after this coroutine
    returns. Without this, a health-check login failure would *also* fire
    this ordinary, non-health-check alert — on a byte-identical fingerprint
    to a real operator's failed "Verify Credentials" click — which could
    dedupe onto (and bump) a real customer's open Linear issue, and would
    bypass the health check's own alert policy entirely (e.g. paging on
    every transient blip instead of only the 2nd consecutive one).
    """
    if suppress:
        return
    try:
        from src.services.permit_dev_alert_service import report_permit_failure

        await report_permit_failure(
            db,
            source="credential_verify",
            portal=permit_type,
            carrier_id=carrier_id,
            error_message=error_message,
            summary=summary,
        )
    except Exception as exc:  # noqa: BLE001 — reporting must not mask the failure
        logger.warning("permit_failure_dev_alert_skipped", error=str(exc))


async def _verify_credentials(
    carrier_id: int,
    permit_type: str,
    user_id: int | None,
    *,
    suppress_dev_alert: bool = False,
) -> dict:
    """Attempt to establish a portal session to verify credentials.

    ``suppress_dev_alert`` is threaded through to every
    ``_alert_credential_verify_failure`` call below — see that function's
    docstring for why the R2 health check (``permit_health.py``) needs it.
    """
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential

    logger.warning(
        "_verify_credentials", carrier_id=carrier_id, permit_type=permit_type
    )
    async with get_async_db() as db:
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config:
            return {
                "success": False,
                "error": "No active permit config for this portal",
            }

        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return {
                "success": False,
                "error": (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
            }

        async def _mark_verified() -> None:
            """Persist that this config's credential logged in successfully so
            the UI can hide the "Verify Credentials" button until the linked
            credential changes.

            Also adopts the credential that actually worked when the config had
            none linked (the carrier added the login and bound it to the portal
            without coming back here to select it)."""
            changed = False
            if config.credential_id != credential.id:
                config.credential_id = credential.id
                changed = True
            if not config.credential_verified:
                config.credential_verified = True
                changed = True
            if changed:
                await config.save(db)

        # Browser-acquisition portals (e.g. California CTC) have no HTTP client
        # or ensure_session() — verify via a login-only browser flow instead.
        browser_automation = _get_browser_automation(permit_type, credential, config)
        if browser_automation is not None:
            await _release_db(db)
            result = await browser_automation.verify_credentials()
            if result.success:
                await _mark_verified()
                logger.info(
                    "permit_credential_verify_success",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                )
                return {"success": True, "message": result.message}
            logger.warning(
                "permit_credential_verify_login_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=result.error,
            )
            error_message = result.error or result.message
            await _alert_credential_verify_failure(
                db,
                carrier_id,
                permit_type,
                error_message=error_message,
                suppress=suppress_dev_alert,
            )
            return {"success": False, "error": error_message}

        portal_client = _get_portal_client(permit_type, credential, config)
        if not portal_client:
            return {"success": False, "error": f"No client for {permit_type}"}

        # Oregon WMT: ensure_session() is a no-op (browser-only client).
        # Use login_via_browser() which actually tests credentials.
        if permit_type == "oregon":
            await _release_db(db)
            try:
                await portal_client.login_via_browser()
                await _mark_verified()
                logger.info(
                    "permit_credential_verify_success",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                )
                return {"success": True, "message": "Credentials verified successfully"}
            except PermitOperationError as exc:
                # Oregon's login_via_browser raises PermitLoginError carrying a
                # structured summary (which stage failed + suggested action) —
                # surface it so the user gets a precise failure modal.
                logger.warning(
                    "permit_credential_verify_login_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    category=exc.summary.category,
                )
                await _alert_credential_verify_failure(
                    db,
                    carrier_id,
                    permit_type,
                    error_message=exc.summary.headline(),
                    summary=exc.summary,
                    suppress=suppress_dev_alert,
                )
                return _failure_result(exc)
            except Exception as exc:
                logger.warning(
                    "permit_credential_verify_login_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    error=str(exc),
                )
                # Scrub through the same classifier every other unhandled
                # portal exception goes through before any of it can reach
                # Slack/Telegram/Linear — a raw Playwright dump must never
                # leave this process.
                alert_summary = failure_summary_from_exception(
                    exc,
                    title=f"{permit_type} credential verification failed",
                    category="unexpected_error",
                )
                await _alert_credential_verify_failure(
                    db,
                    carrier_id,
                    permit_type,
                    error_message=alert_summary.headline(),
                    summary=alert_summary,
                    suppress=suppress_dev_alert,
                )
                return {"success": False, "error": str(exc)}

        cache = await _get_cookie_cache()
        await _release_db(db)
        try:
            await portal_client.ensure_session(
                cookie_cache=cache,
                carrier_id=carrier_id,
                portal_name=permit_type,
            )
            await _mark_verified()
            logger.info(
                "permit_credential_verify_success",
                carrier_id=carrier_id,
                permit_type=permit_type,
            )
            return {"success": True, "message": "Credentials verified successfully"}
        except PermitOperationError as exc:
            logger.warning(
                "permit_credential_verify_login_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                category=exc.summary.category,
            )
            await _alert_credential_verify_failure(
                db,
                carrier_id,
                permit_type,
                error_message=exc.summary.headline(),
                summary=exc.summary,
                suppress=suppress_dev_alert,
            )
            return _failure_result(exc)
        except Exception as exc:
            logger.warning(
                "permit_credential_verify_login_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(exc),
            )
            alert_summary = failure_summary_from_exception(
                exc,
                title=f"{permit_type} credential verification failed",
                category="unexpected_error",
            )
            await _alert_credential_verify_failure(
                db,
                carrier_id,
                permit_type,
                error_message=alert_summary.headline(),
                summary=alert_summary,
                suppress=suppress_dev_alert,
            )
            return {"success": False, "error": str(exc)}
        finally:
            if cache:
                await cache._redis.aclose()


# ── Helpers ────────────────────────────────────────────────────────────────────


async def _release_db(db) -> None:
    """Hand the worker's DB connection back before a long portal call.

    Worker sessions run on a ``NullPool`` engine, so a session keeps one raw
    asyncpg connection checked out for as long as it holds a transaction — and
    ``CRUDMixin.save`` leaves a fresh transaction open behind its ``refresh()``.
    Portal work (a browser login, ``list_vehicles``, a per-unit PDF download)
    then runs for minutes with that connection sitting idle-in-transaction,
    which is long enough for Postgres or the network to drop it. The next write
    dies with ``InterfaceError: connection is closed`` — and that write is
    usually the one recording *why* the run failed, so the real portal error is
    lost and the operator sees a raw SQLAlchemy dump instead.

    Committing here ends the transaction and releases the connection; the next
    statement transparently checks out a new one, and ``expire_on_commit=False``
    keeps the already-loaded rows usable across the gap.
    """
    try:
        await db.commit()
    except Exception as exc:
        logger.warning("permit_db_release_failed", error=str(exc)[:200])
        with contextlib.suppress(Exception):
            await db.rollback()


async def _update_config_sync_status(
    carrier_id: int,
    permit_type: str,
    sync_status: str,
    error: str | None,
) -> None:
    """Update the last_sync_status and last_sync_error on a CarrierPermitConfig."""
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from sqlmodel import select

    async with get_async_db() as db:
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if config:
            config.last_sync_status = sync_status
            config.last_sync_error = error
            config.last_sync_at = datetime.now(UTC)
            await config.save(db)


# ── fetch_full_inventory helpers ────────────────────────────────────────────────


def _portal_label(permit_type: str) -> str:
    """Human-readable portal name from the registry (falls back to the enum)."""
    from src.services.permit_fetch_service import portal_label

    return portal_label(permit_type)


def _pick_unit_match(candidates: list):
    """The one in-service vehicle a shared unit number can safely mean, or None.

    Carriers reuse numbers across tractors and trailers ("1029" the truck and
    "1029" the trailer it pulls). The permit portals list power units, so a
    tie is broken in the tractor's favour; a number still shared after that is
    ambiguous, and guessing would match a portal unit to the wrong truck.
    """
    if len(candidates) == 1:
        return candidates[0]
    tractors = [v for v in candidates if v.type == "tractor"]
    return tractors[0] if len(tractors) == 1 else None


def _normalize_portal_vehicle(raw: dict) -> dict:
    """Map a raw portal vehicle dict (PascalCase) to our snapshot fields.

    Also tolerates already-normalised snake_case keys so the helper works
    regardless of which portal produced the row.
    """

    def _s(*candidates) -> str | None:
        for val in candidates:
            if val is None:
                continue
            text = str(val).strip()
            if text:
                return text
        return None

    def _year(text: str | None) -> str | None:
        # Scraped grids (New Mexico's) format the year like any other number,
        # so "2018" arrives as "2,018". Anything else is kept as sent.
        if text is None:
            return None
        plain = text.replace(",", "")
        return plain if len(plain) == 4 and plain.isdigit() else text

    return {
        "vin": _s(raw.get("VIN"), raw.get("vin")),
        "unit_number": _s(raw.get("UnitNumber"), raw.get("unit_number")),
        "plate_number": _s(raw.get("PlateNumber"), raw.get("plate_number")),
        "registered_state": _s(raw.get("RegisteredState"), raw.get("registered_state")),
        "model_year": _year(_s(raw.get("ModelYear"), raw.get("model_year"))),
        "make": _s(raw.get("MakeDescription"), raw.get("Make"), raw.get("make")),
        "portal_guid": _s(
            raw.get("Guid"), raw.get("PortalGUID"), raw.get("portal_guid")
        ),
    }


def _dedupe_portal_vehicles(raw_vehicles: list[dict]) -> list[dict]:
    """Drop duplicate portal units, keeping first occurrence.

    Identity key is VIN (upper-cased), then portal GUID, then unit number — so
    a vehicle returned twice by the portal is stored (and its document
    downloaded) only once. Units with no identifying key are always kept.
    """
    seen: set[str] = set()
    deduped: list[dict] = []
    for raw in raw_vehicles:
        norm = _normalize_portal_vehicle(raw)
        key = (
            (norm["vin"] or "").upper()
            or (norm["portal_guid"] or "")
            or (norm["unit_number"] or "").upper()
        )
        if key:
            if key in seen:
                continue
            seen.add(key)
        deduped.append(raw)
    return deduped


def _permit_doc_filename(
    permit_type: str, unit: str | None, vin: str | None, permit_id: int | None
) -> str:
    """Build a filesystem-safe permit PDF filename."""
    base = unit or vin or str(permit_id or "permit")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{permit_type}_{base}")
    return f"{safe}.pdf"


async def _download_permit_doc(portal_client, vin: str | None, unit_number: str | None):
    """Fetch a single unit's permit PDF, tolerating per-portal signatures.

    Returns the PDF bytes, or ``None`` when the unit has no VIN, the portal
    doesn't expose ``get_permit_document``, or the download fails (a single
    unit's failure must not abort the whole run).
    """
    if not vin:
        return None
    getter = getattr(portal_client, "get_permit_document", None)
    if getter is None:
        return None
    try:
        try:
            return await getter(vin, unit_number)
        except TypeError:
            # Portals whose get_permit_document takes only the VIN (e.g. Kentucky).
            return await getter(vin)
    except PermitOperationError as exc:
        logger.warning(
            "permit_fetch_doc_failed", vin=vin, category=exc.summary.category
        )
        return None
    except Exception as exc:
        logger.warning("permit_fetch_doc_error", vin=vin, error=str(exc)[:200])
        return None


async def _check_fetch_cancelled(fetch_id: int) -> bool:
    """Cooperative-cancel probe — a fresh session sees the endpoint's commit."""
    from fleetmule_core.models.permit import PermitInventoryFetch

    async with get_async_db() as cdb:
        row = await cdb.get(PermitInventoryFetch, fetch_id)
        return bool(row and row.cancel_requested)


async def _closed_fetch_status(fetch_id: int):
    """The run's terminal status as committed, or ``None`` while it is live.

    Read on a fresh session for the same reason as the cancel probe: the
    worker's own session is holding the stale ``in_progress`` copy of this row.
    """
    from fleetmule_core.models.permit import PermitInventoryFetch

    from src.services.permit_fetch_service import CLOSED_FETCH_STATUSES

    async with get_async_db() as cdb:
        row = await cdb.get(PermitInventoryFetch, fetch_id)
        if row is not None and row.status in CLOSED_FETCH_STATUSES:
            return row.status
    return None


class _FetchCancelled(Exception):
    """Internal signal: the user cancelled while a portal browser op was in flight."""


async def _watch_for_cancel(fetch_id: int, poll_interval: float) -> None:
    """Resolve once the fetch's ``cancel_requested`` flag is observed set.

    A failed poll must never end the watcher: :func:`_await_or_cancel` reads its
    completion as "the user cancelled", so a dropped database connection during
    a long browser call would abort the fetch — and report it as cancelled —
    when nobody cancelled anything. Keep polling instead.
    """
    while True:
        try:
            if await _check_fetch_cancelled(fetch_id):
                return
        except Exception as exc:
            logger.warning(
                "permit_fetch_cancel_poll_failed",
                fetch_id=fetch_id,
                error=str(exc)[:200],
            )
        await asyncio.sleep(poll_interval)


async def _await_or_cancel(coro, fetch_id: int, *, poll_interval: float = 2.0):
    """Await ``coro`` but abort it if the fetch's cancel flag flips mid-flight.

    Portal browser operations (login / list_vehicles / document download) block
    for a long time inside a single ``await`` and can't consult the cooperative
    cancel flag themselves — and Celery's ``revoke(terminate=False)`` can't stop
    a running task. We race the operation against a watcher that polls
    ``cancel_requested``; if the watcher wins, we ``cancel()`` the operation so
    ``CancelledError`` unwinds its Playwright ``finally`` blocks (closing the
    browser), then raise :class:`_FetchCancelled`.
    """
    op_task = asyncio.ensure_future(coro)
    watcher = asyncio.ensure_future(_watch_for_cancel(fetch_id, poll_interval))
    try:
        await asyncio.wait({op_task, watcher}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher

    # Operation finished first (returned or raised its own error) — surface it.
    if op_task.done() and not op_task.cancelled():
        return op_task.result()

    # Cancel won the race: tear the operation down so Playwright closes its
    # browser, then signal cancellation to the caller. Bound the teardown so a
    # wedged browser cleanup can't block the cancellation indefinitely.
    op_task.cancel()
    with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
        await asyncio.wait_for(op_task, timeout=30)
    raise _FetchCancelled()


# Job-progress columns copied onto a freshly loaded row when the worker's own
# connection dies mid-run (see :func:`_save_fetch`). ``cancel_requested`` is
# deliberately absent: it belongs to the cancel endpoint, and this in-memory row
# may predate a cancel that landed while the portal call was running.
_FETCH_STATE_COLUMNS = (
    "status",
    "error_message",
    "failure_summary",
    "started_at",
    "completed_at",
    "total_count",
    "processed_count",
    "matched_count",
    "document_count",
)


async def _save_fetch(db, fetch) -> None:
    """Persist the fetch row, retrying on a fresh session if the write fails.

    :func:`_release_db` keeps the worker from holding a connection across a
    portal call, but the connection can still be dropped from the other side
    (a database restart, a proxy timing out a long-running task). Losing *this*
    write is the expensive failure: the job is left stuck showing "in progress",
    or a precise portal failure gets replaced by the database error that
    happened while trying to record it. So retry once against a brand-new
    session and copy the job state onto the row it loads.

    Also the one choke point for a second rule: a run that has been closed stays
    closed. Cancelling returns the portal to "available" immediately, while this
    row still carries ``in_progress`` in memory until the worker's next poll —
    so a progress write landing in between would flip the UI back to "Fetching…"
    for a beat. It adopts the terminal status instead of overwriting it, and the
    cancel poll stops the run a moment later.
    """
    from fleetmule_core.models.permit import PermitFetchStatus

    from src.services.permit_fetch_service import ACTIVE_FETCH_STATUSES

    if fetch.status in ACTIVE_FETCH_STATUSES:
        # Best effort — a probe that cannot reach the database must not stop the
        # write it was guarding (that write is the one thing keeping the run from
        # looking stuck).
        closed_status = None
        with contextlib.suppress(Exception):
            closed_status = await _closed_fetch_status(fetch.id)
        if closed_status is not None:
            logger.info(
                "permit_fetch_progress_write_yielded_to_close",
                fetch_id=fetch.id,
                status=str(closed_status),
            )
            fetch.status = closed_status
            if closed_status == PermitFetchStatus.cancelled:
                # Whoever closed it already wrote the user-facing outcome.
                fetch.error_message = None
                fetch.failure_summary = None

    try:
        await fetch.save(db)
        return
    except Exception as exc:
        logger.warning(
            "permit_fetch_save_retrying_on_new_session",
            fetch_id=fetch.id,
            error=str(exc)[:200],
        )

    # The caller's session is deliberately left alone — rolling it back would
    # expire every row loaded on it, and re-reading one goes straight back to
    # the connection that just died. A failed save leaves ``fetch`` holding the
    # values we set, so they can simply be copied onto a row read fresh.
    from fleetmule_core.models.permit import PermitInventoryFetch

    async with get_async_db() as fresh_db:
        row = await fresh_db.get(PermitInventoryFetch, fetch.id)
        if row is None:
            logger.warning("permit_fetch_save_row_gone", fetch_id=fetch.id)
            return
        for column in _FETCH_STATE_COLUMNS:
            setattr(row, column, getattr(fetch, column))
        await row.save(fresh_db)


async def _maybe_notify(fetch, portal_label: str) -> None:
    """Raise the in-app "fetch done" alert when the requester asked for one.

    Runs on its own short-lived session: the alert is the last thing a run does,
    and the caller's session may be the one that just failed to write.
    """
    if not fetch.notify_on_complete or not fetch.requested_by:
        return
    from fleetmule_core.services.notification_service import (
        notify_permit_fetch_completed,
    )

    try:
        status_value = getattr(fetch.status, "value", None) or str(fetch.status)
        # Headline + specifics from the structured failure — both are curated,
        # user-facing copy (the raw error stays in ``evidence`` and the logs).
        # A portal-side outage is the exception: its headline already says all
        # the operator can act on, and the step-level detail ("the single
        # sign-on redirect never finished") only reads like our bug.
        summary = fetch.failure_summary or {}
        detail = summary.get("detail")
        error_message = fetch.error_message
        if error_message and detail and not summary.get("portal_issue"):
            error_message = f"{error_message} — {detail}"
        async with get_async_db() as db:
            await notify_permit_fetch_completed(
                db,
                user_id=fetch.requested_by,
                client_id=fetch.client_id,
                permit_type=str(fetch.permit_type),
                status=status_value,
                matched_count=fetch.matched_count,
                total_count=fetch.total_count,
                document_count=fetch.document_count,
                portal_label=portal_label,
                error_message=error_message,
            )
            await db.commit()
    except Exception as exc:
        logger.warning(
            "permit_fetch_notify_failed", fetch_id=fetch.id, error=str(exc)[:200]
        )


async def _maybe_audit(fetch, portal_label: str) -> None:
    """Run the fleet-vs-portal audit on a fresh session, never fatally.

    Own session for the same reason ``_maybe_notify`` has one: this is the last
    thing a run does, and the caller's session may be the one that just failed
    to write. Never fatal, because the fetch itself succeeded and its snapshot
    is saved — failing the task here would mark a good run failed and invite a
    re-fetch of a portal that has just been read.
    """
    from src.services.permit_inventory_audit import audit_after_fetch

    try:
        async with get_async_db() as db:
            await audit_after_fetch(db, fetch=fetch, portal_label=portal_label)
            await db.commit()
    except Exception as exc:
        logger.warning(
            "permit_fetch_audit_failed",
            fetch_id=fetch.id,
            client_id=fetch.client_id,
            permit_type=str(fetch.permit_type),
            error=str(exc)[:200],
            exc_info=True,
        )


async def _finalize_failed(
    db, fetch, failure: PermitFailureSummary, portal_label: str
) -> dict:
    """Mark the job failed, mirror status onto the config, and notify.

    Only the summary's user-facing copy is persisted: ``error_message`` gets the
    one-line headline (used by the banners and the notification) and
    ``failure_summary`` the whole structured summary the UI renders in its
    failure modal. Raw exception text stays in the summary's ``evidence`` and
    the worker logs — it is never shown to the operator.
    """
    from fleetmule_core.models.permit import PermitFetchStatus

    # A cancel that already closed this run outranks the failure it was about to
    # report: the operator stopped it on purpose, and a red banner appearing
    # seconds after the portal went back to "available" reads as a new problem.
    # Best effort — an unreachable database must not cost us the failure write.
    closed_status = None
    with contextlib.suppress(Exception):
        closed_status = await _closed_fetch_status(fetch.id)
    if closed_status == PermitFetchStatus.cancelled:
        return await _finalize_cancelled(db, fetch, portal_label)

    # Terminal status FIRST, alerting SECOND. `report_permit_failure` can run
    # up to ~25s of network I/O (Linear + Slack + Telegram), and this
    # function's caller holds a NullPool connection open the whole time it
    # runs. Doing the network call before the write risked: a dropped
    # connection during that wait leaving the fetch stuck showing "running"
    # forever (see `_release_db`'s docstring for the exact hazard this
    # module already guards against elsewhere); a user cancel landing in
    # that window being clobbered by this write when it finally lands; and
    # the operator's terminal status being delayed behind alerting that has
    # nothing to do with what they see.
    headline = failure.headline()
    fetch.status = PermitFetchStatus.failed
    fetch.error_message = headline[:2000]
    fetch.failure_summary = failure.to_dict()
    fetch.completed_at = datetime.now(UTC)
    await _save_fetch(db, fetch)
    await _update_config_sync_status(
        fetch.client_id, str(fetch.permit_type), "failed", headline
    )
    await _maybe_notify(fetch, portal_label)

    try:
        from src.services.permit_dev_alert_service import report_permit_failure

        await report_permit_failure(
            db,
            source="inventory_fetch",
            portal=str(fetch.permit_type),
            carrier_id=fetch.client_id,
            error_message=headline,
            summary=failure,
            fetch_id=fetch.id,
        )
        # `report_permit_failure` mutated `failure.evidence` in place with
        # the Linear issue id/url after the row above was already saved —
        # persist that follow-up so the failure modal can link straight to
        # the ticket. Best effort: the fetch is already terminal either way.
        fetch.failure_summary = failure.to_dict()
        await _save_fetch(db, fetch)
    except Exception as exc:  # noqa: BLE001 — reporting must not mask the failure
        logger.warning("permit_failure_dev_alert_skipped", error=str(exc))

    return _summary_result(failure)


async def _finalize_cancelled(db, fetch, portal_label: str) -> dict:
    """Close the job as cancelled when the user aborts before the unit loop.

    Mirrors the in-loop cancel path (status → cancelled, config sync status
    updated, requester notified) for cancels that land during the slower
    pre-loop stages (login / list_vehicles) where the per-unit poll can't run.
    """
    from fleetmule_core.models.permit import PermitFetchStatus

    fetch.status = PermitFetchStatus.cancelled
    # A cancel supersedes any error from an earlier run on this (reused) row —
    # don't leave a stale/misleading message behind.
    fetch.error_message = None
    fetch.failure_summary = None
    fetch.completed_at = datetime.now(UTC)
    await _save_fetch(db, fetch)
    await _update_config_sync_status(
        fetch.client_id, str(fetch.permit_type), "cancelled", None
    )
    await _maybe_notify(fetch, portal_label)
    logger.info("permit_fetch_full_inventory_cancelled", fetch_id=fetch.id)
    return {"success": False, "status": "cancelled"}


async def _mark_fetch_failed(
    fetch_id: int, carrier_id: int, permit_type: str, exc: BaseException
) -> None:
    """Fail-safe for an unexpected task crash (bubbled out of the async impl)."""
    from fleetmule_core.models.permit import PermitFetchStatus, PermitInventoryFetch

    portal_label = _portal_label(permit_type)
    failure = failure_summary_from_exception(
        exc,
        title=f"{portal_label} inventory fetch failed",
        category="unexpected_error",
        suggested_action=(
            "Run Fetch Inventory again. If it keeps failing, the portal is "
            "likely unavailable — the technical details have been logged."
        ),
    )

    async with get_async_db() as db:
        fetch = await db.get(PermitInventoryFetch, fetch_id)
        if not fetch or fetch.client_id != carrier_id:
            return
        # Don't clobber a terminal state the async impl may have already written.
        if fetch.status in (
            PermitFetchStatus.completed,
            PermitFetchStatus.cancelled,
            PermitFetchStatus.failed,
        ):
            return
        # Terminal status FIRST, alerting SECOND — see `_finalize_failed` for
        # why the ordering matters (dropped-connection / cancel-clobber
        # hazard while up to ~25s of network I/O runs on this same session).
        headline = failure.headline()
        fetch.status = PermitFetchStatus.failed
        fetch.error_message = headline[:2000]
        fetch.failure_summary = failure.to_dict()
        fetch.completed_at = datetime.now(UTC)
        await _save_fetch(db, fetch)
        await _maybe_notify(fetch, portal_label)

        try:
            from src.services.permit_dev_alert_service import report_permit_failure

            await report_permit_failure(
                db,
                source="inventory_fetch",
                portal=permit_type,
                carrier_id=carrier_id,
                error_message=headline,
                summary=failure,
                fetch_id=fetch_id,
            )
            # Best-effort follow-up write of the Linear issue id/url onto the
            # already-terminal row (see `_finalize_failed`).
            fetch.failure_summary = failure.to_dict()
            await _save_fetch(db, fetch)
        except Exception as alert_exc:  # noqa: BLE001 — must not mask the failure
            logger.warning("permit_failure_dev_alert_skipped", error=str(alert_exc))
    await _update_config_sync_status(
        carrier_id, permit_type, "failed", failure.headline()
    )


def _get_portal_client(permit_type: str, credential, config):
    """Instantiate the correct portal client for the permit type.

    Returns None when no client is implemented for the given permit type.
    """
    from fleetmule_core.integrations.permits.kentucky import KentuckyKYUClient

    if permit_type == "kentucky":
        from src.settings import get_settings

        settings = get_settings()
        capsolver_key = settings.CAPSOLVER_API_KEY.get_secret_value()
        ky_config_data = {**(config.config_data or {})}
        if capsolver_key:
            ky_config_data["capsolver_api_key"] = capsolver_key
        return KentuckyKYUClient(
            username=credential.username,
            password=credential.password,
            config_data=ky_config_data,
        )

    from fleetmule_core.integrations.permits.oregon_wmt import OregonWMTClient

    if permit_type == "oregon":
        return OregonWMTClient(
            username=credential.username,
            password=credential.password,
            config_data=config.config_data or {},
        )

    if permit_type == "california_ctc":
        from fleetmule_core.integrations.permits.california_ctc_http import (
            CaliforniaCTCClient,
        )

        return CaliforniaCTCClient(
            username=credential.username,
            password=credential.password,
            config_data=config.config_data or {},
            totp_secret=credential.totp_secret,
        )

    if permit_type == "new_mexico":
        from fleetmule_core.integrations.permits.new_mexico_http import (
            NewMexicoTAPClient,
        )

        # NM TAP login is browser-driven (Playwright) and requires TOTP 2FA;
        # login_via_browser() reads totp_secret from config_data, so inject it
        # the way Kentucky injects its capsolver key.
        nm_config_data = {**(config.config_data or {})}
        if credential.totp_secret:
            nm_config_data["totp_secret"] = credential.totp_secret
        return NewMexicoTAPClient(
            username=credential.username,
            password=credential.password,
            config_data=nm_config_data,
        )
    return None


def _get_new_mexico_automation(permit_type: str, credential, config):
    """Build the New Mexico browser automation, or None for other portals.

    New Mexico's inventory operations (full fetch, permit cancellation) run
    through Playwright rather than ``NewMexicoTAPClient``: the FAST-SPA VERLAST
    token chain over HTTP is too brittle for multi-step grid work, and the
    automation self-manages its own browser session per operation, so it needs
    no ``ensure_session`` call.
    """
    if permit_type != "new_mexico":
        return None

    from fleetmule_core.integrations.permits.new_mexico import (
        NewMexicoPermitAutomation,
    )

    return NewMexicoPermitAutomation(
        portal_url=(config.config_data or {}).get("portal_url") or None,
        username=credential.username,
        password=credential.password,
        totp_secret=credential.totp_secret,
    )


def _get_browser_automation(permit_type: str, credential, config):
    """Instantiate a browser ``BasePermitAutomation`` for credential verification.

    Browser-acquisition portals (e.g. California CTC) are verified with a
    login-only flow via ``verify_credentials()`` rather than the HTTP
    ``ensure_session()`` path used by ``_get_portal_client``.

    Returns None for permit types without a browser-automation verify path so
    the caller falls through to the HTTP client path.
    """
    if permit_type == "california_ctc":
        from fleetmule_core.integrations.permits.california_ctc import (
            CaliforniaCTCPermitAutomation,
        )

        # portal_url is configured per carrier in config_data; the automation
        # falls back to its built-in default when none is provided.
        return CaliforniaCTCPermitAutomation(
            portal_url=(config.config_data or {}).get("portal_url") or None,
            username=credential.username,
            password=credential.password,
            totp_secret=credential.totp_secret,
        )

    if permit_type == "new_york":
        from fleetmule_core.integrations.permits.new_york import (
            NewYorkPermitAutomation,
        )

        # NY OSCAR login: USDOT (username), NYS Tax ID (secondary_identifier,
        # falling back to legacy notes), and password — passed via carrier_info
        # the same way the acquisition flow builds it.
        #
        # Headed, matching the acquisition path. Chromium cannot start headed
        # without a display, and the browser-worker image ships none, so every
        # New York operation — verify, acquire, and now cancel — depends on
        # that being resolved before it runs outside a desktop session. Flip
        # all three together, or none: a mix would make New York behave
        # differently depending on which operation the user picked.
        return NewYorkPermitAutomation(
            portal_url="",
            username=credential.username,
            password=credential.password,
            carrier_info={
                "usdot": credential.username,
                "usdot_number": credential.username,
                "nys_tax_id": credential.secondary_identifier or credential.notes or "",
            },
            headless=False,
        )
    return None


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
