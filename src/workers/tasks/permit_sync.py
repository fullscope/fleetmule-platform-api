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
from fleetmule_core.integrations.permits.http_base import PermitOperationError

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


def _failure_result(exc: PermitOperationError) -> dict:
    """Convert a structured PermitOperationError into a task result dict.

    Returns a dict the frontend can render in a failure modal: ``failure`` is
    the full structured summary, while ``error``/``message`` stay populated for
    the existing toast/branching fallbacks.
    """
    summary = exc.summary
    return {
        "success": False,
        "error": summary.category,
        "message": summary.detail,
        "failure": summary.to_dict(),
    }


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
                _update_config_sync_status(carrier_id, permit_type, "failed", str(exc))
            )
            raise


async def _sync_inventory(
    carrier_id: int,
    permit_type: str,
    user_id: int | None,
) -> dict:
    """Load config + credentials, instantiate client, list vehicles, upsert records."""
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.driver import Vehicle
    from fleetmule_core.models.permit import PermitStatus, VehiclePermit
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

        # 4. Establish session (use Redis cookie cache when available)
        cache = await _get_cookie_cache()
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
                carrier_id, permit_type, "failed", exc.summary.detail
            )
            return _failure_result(exc)
        finally:
            if cache:
                await cache._redis.aclose()

        # 5. List vehicles from portal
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
                carrier_id, permit_type, "failed", exc.summary.detail
            )
            return _failure_result(exc)

        # 6. Batch-load local vehicles and existing permits (avoids N+1 queries)
        portal_vins = [pv.get("VIN", "") for pv in portal_vehicles]
        portal_vins = [v for v in portal_vins if v]  # strip empty

        # Batch: all carrier vehicles whose VIN is in the portal list
        v_stmt = select(Vehicle).where(
            Vehicle.client_id == carrier_id,
            Vehicle.vin.in_(portal_vins),
        )
        v_result = await db.execute(v_stmt)
        local_vehicles = {v.vin: v for v in v_result.scalars().all()}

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
            vin = pv.get("VIN", "")
            if not vin:
                continue

            vehicle = local_vehicles.get(vin)
            if not vehicle:
                continue  # Portal vehicle not yet in our system — skip

            permit = existing_permits.get(vehicle.id)
            if permit:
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
        # No retries: mark the job failed so the UI stops showing "in progress".
        run_async(_mark_fetch_failed(fetch_id, carrier_id, permit_type, str(exc)))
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

    portal_label = _portal_label(permit_type)

    async with get_async_db() as db:
        fetch = await db.get(PermitInventoryFetch, fetch_id)
        if not fetch or fetch.client_id != carrier_id:
            logger.warning("permit_fetch_no_job_row", fetch_id=fetch_id)
            return {"success": False, "error": "Fetch record not found"}

        fetch.status = PermitFetchStatus.in_progress
        fetch.started_at = datetime.now(UTC)
        fetch.error_message = None
        await fetch.save(db)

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
                db, fetch, "No active permit config for this portal", portal_label
            )

        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return await _finalize_failed(
                db,
                fetch,
                (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
                portal_label,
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
                db,
                fetch,
                f"Full inventory fetch is not supported for {portal_label} yet.",
                portal_label,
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
            except PermitOperationError as exc:
                return await _finalize_failed(
                    db, fetch, exc.summary.detail, portal_label
                )
            except Exception as exc:
                return await _finalize_failed(
                    db, fetch, f"Portal login failed: {str(exc)[:200]}", portal_label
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
        try:
            raw_vehicles = await _await_or_cancel(
                portal_client.list_vehicles(), fetch_id
            )
        except _FetchCancelled:
            return await _finalize_cancelled(db, fetch, portal_label)
        except PermitOperationError as exc:
            return await _finalize_failed(db, fetch, exc.summary.detail, portal_label)
        except Exception as exc:
            return await _finalize_failed(
                db,
                fetch,
                f"Failed to list portal inventory: {str(exc)[:200]}",
                portal_label,
            )

        # De-duplicate the portal units, then persist the snapshot + download
        # each matched unit's permit PDF. The dedupe/clear/match/download/
        # finalize logic is shared with the NY HUT CSV ingestion path
        # (:func:`_ingest_hut_vehicle_list`).
        raw_vehicles = _dedupe_portal_vehicles(raw_vehicles)
        return await _persist_portal_inventory(
            db,
            fetch,
            config,
            carrier_id,
            permit_type,
            raw_vehicles,
            portal_client,
            portal_label,
        )


async def _persist_portal_inventory(
    db,
    fetch,
    config,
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
    from fleetmule_core.models.driver import Vehicle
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
    await fetch.save(db)

    # 6. Build local-vehicle lookups (VIN first, unit number as fallback)
    v_result = await db.execute(select(Vehicle).where(Vehicle.client_id == carrier_id))
    local_vehicles = v_result.scalars().all()
    by_vin = {
        v.vin.strip().upper(): v for v in local_vehicles if v.vin and v.vin.strip()
    }
    by_unit = {
        v.unit_number.strip().upper(): v
        for v in local_vehicles
        if v.unit_number and v.unit_number.strip()
    }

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
            vehicle = by_unit.get(unit.strip().upper())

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
            # mid-download abort closes the browser and stops promptly.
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
                    doc = await attach_permit_document(
                        db, permit, pdf_bytes, filename=filename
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
            await fetch.save(db)

    # 7. Finalize the job
    fetch.processed_count = processed
    fetch.matched_count = matched_count
    fetch.document_count = document_count
    fetch.completed_at = datetime.now(UTC)
    fetch.status = (
        PermitFetchStatus.cancelled if cancelled else PermitFetchStatus.completed
    )
    await fetch.save(db)

    config.last_sync_at = datetime.now(UTC)
    config.last_sync_status = "cancelled" if cancelled else "success"
    config.last_sync_error = None
    await config.save(db)

    await _maybe_notify(db, fetch, portal_label)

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
        run_async(_mark_fetch_failed(fetch_id, carrier_id, "new_york", str(exc)))
        raise


async def _request_hut_vehicle_list(fetch_id: int, carrier_id: int) -> dict:
    """Log into OSCAR and submit the HUT request; leave the fetch in_progress."""
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.permit import PermitFetchStatus, PermitInventoryFetch
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential
    from src.services.permit_hut_service import hut_reply_address

    permit_type = "new_york"
    portal_label = _portal_label(permit_type)

    async with get_async_db() as db:
        fetch = await db.get(PermitInventoryFetch, fetch_id)
        if not fetch or fetch.client_id != carrier_id:
            logger.warning("permit_hut_request_no_job_row", fetch_id=fetch_id)
            return {"success": False, "error": "Fetch record not found"}

        fetch.status = PermitFetchStatus.in_progress
        fetch.started_at = datetime.now(UTC)
        fetch.error_message = None
        await fetch.save(db)

        # Load config + credential.
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        config = (await db.execute(stmt)).scalars().first()
        if not config:
            return await _finalize_failed(
                db, fetch, "No active permit config for this portal", portal_label
            )
        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return await _finalize_failed(
                db,
                fetch,
                (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
                portal_label,
            )

        # Honor a cancel that arrived while the task sat in the queue.
        if await _check_fetch_cancelled(fetch_id):
            return await _finalize_cancelled(db, fetch, portal_label)

        automation = _get_browser_automation(permit_type, credential, config)
        if automation is None or not hasattr(automation, "request_vehicle_list"):
            return await _finalize_failed(
                db,
                fetch,
                "HUT vehicle-list request is not supported for this portal.",
                portal_label,
            )

        # Routed back by carrier id (the fetch is one-per-carrier), not fetch id.
        reply_email = hut_reply_address(carrier_id)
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
                f"Failed to request HUT vehicle list: {str(exc)[:200]}",
                portal_label,
            )

        if not result or not result.get("success"):
            msg = (result or {}).get(
                "message"
            ) or "OSCAR rejected the vehicle-list request."
            return await _finalize_failed(db, fetch, msg, portal_label)

        # If the user cancelled while the OSCAR request was completing, honor it
        # rather than resurrecting the job to ``in_progress`` (the request
        # finishing first is a race with the cooperative cancel poll).
        if await _check_fetch_cancelled(fetch_id):
            return await _finalize_cancelled(db, fetch, portal_label)

        # Leave the fetch ``in_progress`` — the CSV arrives by email (phase 2
        # completes it, or the beat sweeper fails it after the timeout). Keep
        # ``started_at`` as the request time so the timeout is measured from it.
        fetch.status = PermitFetchStatus.in_progress
        await fetch.save(db)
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
                db, fetch, f"Failed to download HUT CSV: {str(exc)[:200]}", portal_label
            )
        if not csv_bytes:
            return await _finalize_failed(
                db, fetch, "HUT CSV attachment was empty or unavailable.", portal_label
            )
        try:
            raw_vehicles = parse_hut_vehicle_list_csv(csv_bytes)
        except Exception as exc:
            return await _finalize_failed(
                db, fetch, f"Failed to parse HUT CSV: {str(exc)[:200]}", portal_label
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
                db, fetch, "No active permit config for this portal", portal_label
            )
        credential = await resolve_permit_credential(db, carrier_id, permit_type)
        if not credential:
            return await _finalize_failed(
                db,
                fetch,
                (
                    "No portal login found. Add it under Settings → Credentials "
                    "and select this portal on it."
                ),
                portal_label,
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
            config,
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
            await _finalize_failed(
                db,
                fetch,
                (
                    f"OSCAR did not return the HUT vehicle list within "
                    f"{timeout_hours} hours. Please run Fetch Inventory again."
                ),
                _portal_label(str(fetch.permit_type)),
            )
            swept += 1

    if swept:
        logger.info("permit_hut_sweep_failed_stale", count=swept)
    return {"swept": swept}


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
                return _failure_result(exc)
            except Exception as login_exc:
                logger.warning(
                    "permit_list_vehicles_browser_login_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    error=str(login_exc),
                )
                return {
                    "success": False,
                    "error": "login_failed",
                    "message": f"Portal login failed: {str(login_exc)[:200]}",
                }
            finally:
                if cache and hasattr(cache, "_redis"):
                    await cache._redis.aclose()

        try:
            raw_vehicles = await portal_client.list_vehicles()
        except PermitOperationError as exc:
            logger.warning(
                "permit_list_vehicles_browser_list_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                category=exc.summary.category,
            )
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
    try:
        return run_async(
            _add_vehicle(carrier_id, permit_type, vehicle_id, user_id, overrides or {})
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

        cache = await _get_cookie_cache()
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
        return {
            "success": op_result.success,
            "message": op_result.message,
            "error": op_result.error,
            "failure": op_result.failure.to_dict() if op_result.failure else None,
        }


# ── remove_vehicle_from_portal ─────────────────────────────────────────────────


@app.task(
    name="src.workers.tasks.permit_sync.remove_vehicle_from_portal",
    bind=True,
    queue="permits",
    max_retries=3,
    retry_backoff=True,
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
    try:
        return run_async(
            _remove_vehicle(carrier_id, permit_type, vin, portal_vehicle_guid, user_id)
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
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise


async def _remove_vehicle(
    carrier_id: int,
    permit_type: str,
    vin: str,
    portal_vehicle_guid: str,
    user_id: int | None,
) -> dict:
    """Load credentials, call remove_vehicle on the portal client."""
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
        # _get_new_mexico_automation); every other portal uses its HTTP client.
        portal_client = _get_new_mexico_automation(
            permit_type, credential, config
        ) or _get_portal_client(permit_type, credential, config)
        if not portal_client:
            return {"success": False, "error": f"No client for {permit_type}"}

        # Browser automations open and log into their own browser per operation
        # and have no cookie-backed session to establish.
        if isinstance(portal_client, BaseHTTPPermitClient):
            cache = await _get_cookie_cache()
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
                return _failure_result(exc)
            finally:
                if cache:
                    await cache._redis.aclose()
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
            return _failure_result(exc)

        logger.info(
            "permit_remove_vehicle_result",
            carrier_id=carrier_id,
            permit_type=permit_type,
            vin=vin,
            success=op_result.success,
            message=op_result.message,
        )

        if op_result.success:
            # The unit is gone from the real portal — also drop it from the
            # persisted snapshot so the settings UI's "fetched results" table
            # reflects the removal without requiring a fresh full fetch.
            from fleetmule_core.models.permit import PermitPortalVehicle
            from sqlalchemy import delete

            # Identify the row by the VIN that was actually removed. Only
            # Kentucky exposes a real per-vehicle GUID; VIN-keyed portals
            # (Oregon, New Mexico) send back a unit number, and rows
            # snapshotted before that was captured have no portal_guid at all,
            # so a GUID-only match would leave the removed unit in the table.
            await db.execute(
                delete(PermitPortalVehicle).where(
                    PermitPortalVehicle.client_id == carrier_id,
                    PermitPortalVehicle.permit_type == permit_type,
                    (
                        PermitPortalVehicle.vin == vin
                        if vin
                        else PermitPortalVehicle.portal_guid == portal_vehicle_guid
                    ),
                )
            )
            await db.commit()

        return {
            "success": op_result.success,
            "message": op_result.message,
            "error": op_result.error,
            "failure": op_result.failure.to_dict() if op_result.failure else None,
        }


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


async def _verify_credentials(
    carrier_id: int,
    permit_type: str,
    user_id: int | None,
) -> dict:
    """Attempt to establish a portal session to verify credentials."""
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
            return {"success": False, "error": result.error or result.message}

        portal_client = _get_portal_client(permit_type, credential, config)
        if not portal_client:
            return {"success": False, "error": f"No client for {permit_type}"}

        # Oregon WMT: ensure_session() is a no-op (browser-only client).
        # Use login_via_browser() which actually tests credentials.
        if permit_type == "oregon":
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
                return _failure_result(exc)
            except Exception as exc:
                logger.warning(
                    "permit_credential_verify_login_failed",
                    carrier_id=carrier_id,
                    permit_type=permit_type,
                    error=str(exc),
                )
                return {"success": False, "error": str(exc)}

        cache = await _get_cookie_cache()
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
            return _failure_result(exc)
        except Exception as exc:
            logger.warning(
                "permit_credential_verify_login_failed",
                carrier_id=carrier_id,
                permit_type=permit_type,
                error=str(exc),
            )
            return {"success": False, "error": str(exc)}
        finally:
            if cache:
                await cache._redis.aclose()


# ── Helpers ────────────────────────────────────────────────────────────────────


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
    try:
        from fleetmule_core.integrations.permits.registry import get_portal

        return get_portal(permit_type).name
    except Exception:
        return permit_type.replace("_", " ").title()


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

    return {
        "vin": _s(raw.get("VIN"), raw.get("vin")),
        "unit_number": _s(raw.get("UnitNumber"), raw.get("unit_number")),
        "plate_number": _s(raw.get("PlateNumber"), raw.get("plate_number")),
        "registered_state": _s(raw.get("RegisteredState"), raw.get("registered_state")),
        "model_year": _s(raw.get("ModelYear"), raw.get("model_year")),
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


class _FetchCancelled(Exception):
    """Internal signal: the user cancelled while a portal browser op was in flight."""


async def _watch_for_cancel(fetch_id: int, poll_interval: float) -> None:
    """Resolve once the fetch's ``cancel_requested`` flag is observed set."""
    while True:
        if await _check_fetch_cancelled(fetch_id):
            return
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


async def _maybe_notify(db, fetch, portal_label: str) -> None:
    """Raise the in-app "fetch done" alert when the requester asked for one."""
    if not fetch.notify_on_complete or not fetch.requested_by:
        return
    from fleetmule_core.services.notification_service import (
        notify_permit_fetch_completed,
    )

    try:
        status_value = getattr(fetch.status, "value", None) or str(fetch.status)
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
            error_message=fetch.error_message,
        )
        await db.commit()
    except Exception as exc:
        logger.warning(
            "permit_fetch_notify_failed", fetch_id=fetch.id, error=str(exc)[:200]
        )


async def _finalize_failed(db, fetch, message: str, portal_label: str) -> dict:
    """Mark the job failed, mirror status onto the config, and notify."""
    from fleetmule_core.models.permit import PermitFetchStatus

    fetch.status = PermitFetchStatus.failed
    fetch.error_message = message[:2000]
    fetch.completed_at = datetime.now(UTC)
    await fetch.save(db)
    await _update_config_sync_status(
        fetch.client_id, str(fetch.permit_type), "failed", message
    )
    await _maybe_notify(db, fetch, portal_label)
    return {"success": False, "error": message}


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
    fetch.completed_at = datetime.now(UTC)
    await fetch.save(db)
    await _update_config_sync_status(
        fetch.client_id, str(fetch.permit_type), "cancelled", None
    )
    await _maybe_notify(db, fetch, portal_label)
    logger.info("permit_fetch_full_inventory_cancelled", fetch_id=fetch.id)
    return {"success": False, "status": "cancelled"}


async def _mark_fetch_failed(
    fetch_id: int, carrier_id: int, permit_type: str, message: str
) -> None:
    """Fail-safe for an unexpected task crash (bubbled out of the async impl)."""
    from fleetmule_core.models.permit import PermitFetchStatus, PermitInventoryFetch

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
        fetch.status = PermitFetchStatus.failed
        fetch.error_message = message[:2000]
        fetch.completed_at = datetime.now(UTC)
        await fetch.save(db)
        await _maybe_notify(db, fetch, _portal_label(permit_type))
    await _update_config_sync_status(carrier_id, permit_type, "failed", message)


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
        # the same way the acquisition flow builds it. Runs headed for now.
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
