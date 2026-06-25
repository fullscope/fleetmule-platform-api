"""Celery tasks for portal inventory sync operations.

Handles full inventory sync, add-vehicle, remove-vehicle, and credential
verification against permit portals.  All tasks are async-bridged via
``run_async`` so they can use the same SQLModel async sessions as the rest
of the codebase.
"""

from __future__ import annotations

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
    from fleetmule_core.models.credential import ClientCredential
    from fleetmule_core.models.driver import Vehicle
    from fleetmule_core.models.permit import PermitStatus, VehiclePermit
    from sqlmodel import select

    async with get_async_db() as db:
        # 1. Load CarrierPermitConfig
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config or not config.credential_id:
            logger.warning(
                "permit_sync_no_config",
                carrier_id=carrier_id,
                permit_type=permit_type,
            )
            return {"success": False, "error": "No active permit config or credentials"}

        # 2. Load credential
        credential = await db.get(ClientCredential, config.credential_id)
        if not credential:
            return {"success": False, "error": "Credential not found"}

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
    from fleetmule_core.models.credential import ClientCredential
    from sqlmodel import select

    async with get_async_db() as db:
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config or not config.credential_id:
            return {"success": False, "error": "No active permit config or credentials"}

        credential = await db.get(ClientCredential, config.credential_id)
        if not credential:
            return {"success": False, "error": "Credential not found"}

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
    from fleetmule_core.models.credential import ClientCredential
    from fleetmule_core.models.driver import Vehicle
    from sqlmodel import select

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
        if not config or not config.credential_id:
            return {"success": False, "error": "No active permit config or credentials"}

        credential = await db.get(ClientCredential, config.credential_id)
        if not credential:
            return {"success": False, "error": "Credential not found"}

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
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.credential import ClientCredential
    from sqlmodel import select

    async with get_async_db() as db:
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == carrier_id,
            CarrierPermitConfig.permit_type == permit_type,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        config = result.scalars().first()
        if not config or not config.credential_id:
            return {"success": False, "error": "No active permit config or credentials"}

        credential = await db.get(ClientCredential, config.credential_id)
        if not credential:
            return {"success": False, "error": "Credential not found"}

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
        op_result = await portal_client.remove_vehicle(vin, portal_vehicle_guid)

        logger.info(
            "permit_remove_vehicle_result",
            carrier_id=carrier_id,
            permit_type=permit_type,
            vin=vin,
            success=op_result.success,
            message=op_result.message,
        )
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
    from fleetmule_core.models.credential import ClientCredential
    from sqlmodel import select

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
        if not config or not config.credential_id:
            return {"success": False, "error": "No active permit config or credentials"}

        credential = await db.get(ClientCredential, config.credential_id)
        if not credential:
            return {"success": False, "error": "Credential not found"}

        # Browser-acquisition portals (e.g. California CTC) have no HTTP client
        # or ensure_session() — verify via a login-only browser flow instead.
        browser_automation = _get_browser_automation(permit_type, credential, config)
        if browser_automation is not None:
            result = await browser_automation.verify_credentials()
            if result.success:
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

        # NY OSCAR login: USDOT (username), NYS Tax ID (credential.notes), and
        # password — passed via carrier_info the same way the acquisition flow
        # builds it. Runs headed for now.
        return NewYorkPermitAutomation(
            portal_url="",
            username=credential.username,
            password=credential.password,
            carrier_info={
                "usdot": credential.username,
                "usdot_number": credential.username,
                "nys_tax_id": credential.notes or "",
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
