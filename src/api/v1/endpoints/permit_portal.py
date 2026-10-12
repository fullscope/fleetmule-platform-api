"""Portal interaction endpoints for permit management.

Handles portal metadata, carrier permit configs, and portal action dispatching.
Existing permit CRUD lives in permits.py — this file handles portal-specific
interactions only.
"""

from __future__ import annotations

from datetime import UTC, datetime
from math import ceil
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from sqlmodel.ext.asyncio.session import AsyncSession
from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.responses import JSONResponse
from fleetmule_core.integrations.permits.registry import (
    PORTAL_REGISTRY,
    PortalCapability,
    get_portal,
    has_capability,
)
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitPortalVehicle,
    PermitRetryJob,
    PermitType,
)
from fleetmule_core.services.permit_automation_service import (
    ensure_permit_inventory_fetch_task,
)
from fleetmule_core.services.permit_enrollment_service import (
    claim_enrollment,
    release_enrollment_claim,
)
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    RequestSource,
)
from src.deps.rbac import require_carrier_permission
from src.schemas.document import EntityDocumentRead
from src.schemas.permit import (
    AddVehicleToPortalRequest,
    AssignedPermitCardRead,
    CarrierPermitConfigCreate,
    CarrierPermitConfigRead,
    CarrierPermitConfigUpdate,
    GetPermitDocumentRequest,
    PermitDocumentDispatchRead,
    PermitInventoryFetchRead,
    PermitInventorySnapshotRead,
    PermitPortalVehicleRead,
    PermitRetryJobRead,
    PermitRunRead,
    PermitTaskStatusResponse,
    PortalInfoRead,
    PortalVehicleRead,
    RemoveVehicleFromPortalRequest,
    SchedulePermitRetryRequest,
    StartInventoryFetchRequest,
    SyncResultRead,
)
from src.services.permit_failure_public import (
    CANCELLATION_UNKNOWN_CATEGORY,
    public_failure_view,
    public_task_result,
    scrub_message,
)
from src.services.permit_fetch_service import (
    ACTIVE_FETCH_STATUSES,
    INVENTORY_FETCH_COOLDOWN,
    FetchBlocked,
    dispatch_inventory_fetch,
    prepare_inventory_fetch,
)
from src.services.permit_inventory_audit import missing_tractor_count

router = APIRouter()
logger = structlog.get_logger(__name__)


# Required vehicle fields per portal type (beyond VIN which is checked separately).
# Mirror of PORTAL_REQUIRED_FIELDS in fleetmule-web/src/lib/permit-validation.ts.
# When adding a new portal, update BOTH.
_PORTAL_REQUIRED_FIELDS: dict[str, list[str]] = {
    "oregon": ["year", "make"],
    "kentucky": ["year", "make", "license_plate", "license_plate_state"],
    "new_york": ["year", "make", "license_plate"],
    "new_mexico": ["year", "make", "model"],
}


# ── Portal metadata (no Celery, no DB) ────────────────────────────────────────


@router.get(
    "/portals",
    response_model=list[PortalInfoRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="list_portals",
    openapi_extra=agent_brief(
        "Lists every supported state permit portal with its capabilities, cost model (free/fixed/variable) and renewal term. Per-carrier setup is list_permit_configs."
    ),
    tags=["agent:fleet"],
)
async def list_portals(current_user: CurrentUser) -> Any:
    """List all portals with their capabilities from the registry."""
    return [
        PortalInfoRead(
            name=info.name,
            permit_type=info.permit_type,
            capabilities=[cap.value for cap in info.capabilities],
            access_mode=info.access_mode,
            cost_model=info.cost_model,
            renewal_days=info.renewal_days,
            investigated=info.investigated,
        )
        for info in PORTAL_REGISTRY.values()
    ]


@router.get(
    "/portals/{permit_type}/capabilities",
    response_model=PortalInfoRead,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_portal_capabilities",
    openapi_extra=agent_brief(
        "One portal's capabilities, access mode, cost model and renewal term. Check before ordering or cancelling to learn what it supports and whether it costs money.",
        params={
            "permit_type": "State portal: oregon, new_mexico, new_york, kentucky, california_ctc, lease_agreement or irp."
        },
    ),
    tags=["agent:fleet"],
)
async def get_portal_capabilities(
    permit_type: PermitType,
    current_user: CurrentUser,
) -> Any:
    """Get capabilities for a specific portal."""
    try:
        info = get_portal(permit_type)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No portal registered for permit type '{permit_type}'",
        ) from exc
    return PortalInfoRead(
        name=info.name,
        permit_type=info.permit_type,
        capabilities=[cap.value for cap in info.capabilities],
        access_mode=info.access_mode,
        cost_model=info.cost_model,
        renewal_days=info.renewal_days,
        investigated=info.investigated,
    )


# ── Carrier permit config CRUD ─────────────────────────────────────────────────


@router.get(
    "/config",
    response_model=list[CarrierPermitConfigRead],
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="list_permit_configs",
    openapi_extra=agent_brief(
        "Lists the carrier's saved state-portal setups: linked login id, active, verified, auto-sync and last sync result. Shows no passwords. Needs permits.credentials."
    ),
    tags=["agent:fleet"],
)
async def list_permit_configs(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List all permit configs for this carrier."""
    stmt = select(CarrierPermitConfig).where(CarrierPermitConfig.client_id == client.id)
    result = await db.execute(stmt)
    return list(result.scalars().all())


@router.get(
    "/assigned-card",
    response_model=AssignedPermitCardRead,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_assigned_permit_card",
    openapi_extra=agent_brief(
        "Shows which payment card (label and last four only) this carrier's permit fees are charged to, and whether it is the owner's fallback card."
    ),
    tags=["agent:fleet"],
)
async def get_assigned_permit_card(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> AssignedPermitCardRead:
    """The permit card this carrier will be charged with (masked summary).

    Resolves the carrier's explicit assignment, falling back to the owner's
    first permit card. The owner manages these under Settings → Permit Cards.
    """
    from fleetmule_core.services.billing import card_service  # noqa: PLC0415

    card = await card_service.assigned_permit_card_for_carrier(db, client.id)
    if card is None:
        return AssignedPermitCardRead()
    assignment = await card_service.get_assignment(db, client.id)
    is_explicit = bool(assignment and assignment.card_id == card.id)
    return AssignedPermitCardRead(
        card_id=card.id,
        card_label=card.card_label,
        card_last_four=card.card_last_four,
        is_fallback=not is_explicit,
    )


@router.post(
    "/config",
    response_model=CarrierPermitConfigRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="create_permit_config",
    openapi_extra=agent_action(
        "update_settings",
        brief="Connects the carrier to one state portal (login link, auto-sync). One per state, 409 if it exists. Costs and sends nothing; test with verify_portal_credentials.",
        params={
            "permit_type": "State portal to connect: kentucky, oregon, new_mexico, new_york or california_ctc. One config per state.",
            "credential_id": "Id of the saved portal login (Settings > Credentials) to use for this state. Null leaves it unlinked.",
            "config_data": "Portal-specific options as a JSON object. Leave {} unless the user gives portal options.",
            "is_active": "Whether the portal is in use; portal calls need an active config. Default true.",
            "auto_sync": "Whether inventory is synced from the portal on a schedule. Default false.",
            "sync_interval_minutes": "Minutes between automatic syncs when auto_sync is on. Default 60.",
        },
    ),
    tags=["agent:fleet"],
)
async def create_permit_config(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    config_in: CarrierPermitConfigCreate,
) -> Any:
    """Create a new carrier permit config.

    Enforces the unique constraint on (client_id, permit_type) and returns
    HTTP 409 on duplicate.
    """
    # Same check the update makes: a credential of another carrier would be
    # linked here, and a missing one would fail the foreign key as a 409.
    if config_in.credential_id is not None:
        from fleetmule_core.models.credential import ClientCredential

        cred = await db.get(ClientCredential, config_in.credential_id)
        if not cred or cred.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Credential not found or does not belong to this carrier.",
            )
    config = CarrierPermitConfig(
        client_id=client.id,
        **config_in.model_dump(),
    )
    try:
        await config.save(db)
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"A permit config for permit_type='{config_in.permit_type}' "
                "already exists for this carrier."
            ),
        ) from exc
    # First portal for this carrier means the nightly inventory sweep becomes
    # meaningful — provision it now rather than leaving a permanently no-op
    # automation on every carrier that never touches permits. Idempotent, and
    # ``require_portal=False`` because the config that makes it true was created
    # in this same, not-yet-committed transaction.
    # Serialise the saved config *now*, before anything below can roll the
    # session back. ``rollback()`` expires every in-session object regardless
    # of ``expire_on_commit=False``, and reading an expired attribute in an
    # async context raises MissingGreenlet (see
    # ``src/workers/tasks/automation_runner.py`` for the same trap). Held as a
    # plain schema rather than as locals + a re-fetch, because the response
    # body touches every column: the answer to "what did we just create" must
    # not depend on the session still being usable.
    created = CarrierPermitConfigRead.model_validate(config)
    # ``client`` and ``current_user`` are session-bound too, and the log lines
    # below run on both paths.
    client_id = client.id
    user_id = current_user.id
    try:
        await ensure_permit_inventory_fetch_task(db, client_id, require_portal=False)
        # ``ensure_`` only flushes — it follows the ``compliance_service``
        # convention where the caller owns the transaction. ``config.save()``
        # above already committed, so this flush sits in a *fresh* transaction
        # that request teardown closes without committing: without this commit
        # the row is silently rolled back and the carrier never gets a sweep.
        await db.commit()
    except Exception as exc:
        # A failed flush poisons the transaction, so the rollback is not
        # optional — without it the session stays unusable for the rest of the
        # request. The config is saved and is what the caller asked for; a
        # missing automation row is recoverable (``ensure_system_automations``
        # backfills it) and must not turn a successful create into a 500.
        await db.rollback()
        logger.warning(
            "permit_inventory_sweep_provision_failed",
            client_id=client_id,
            permit_type=str(created.permit_type),
            error=str(exc)[:200],
        )

    logger.info(
        "carrier_permit_config_created",
        config_id=created.id,
        client_id=client_id,
        permit_type=str(created.permit_type),
        user_id=user_id,
    )
    return created


@router.patch(
    "/config/{config_id}",
    response_model=CarrierPermitConfigRead,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="update_permit_config",
    openapi_extra=agent_action(
        "update_settings",
        brief="Edits a state-portal setup (login link, active, auto-sync, interval). Changing credential_id marks it unverified. Never touches the portal; no delete tool.",
        params={
            "config_id": "Id of the portal config; find it with list_permit_configs.",
            "credential_id": "Id of the saved portal login (Settings > Credentials) to use. Changing it resets verified to false; re-run verify_portal_credentials.",
            "config_data": "Portal-specific options as a JSON object; replaces the stored object.",
            "is_active": "Whether the portal is in use; portal calls need an active config.",
            "auto_sync": "Whether inventory is synced from the portal on a schedule.",
            "sync_interval_minutes": "Minutes between automatic syncs when auto_sync is on.",
        },
    ),
    tags=["agent:fleet"],
)
async def update_permit_config(
    config_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    config_in: CarrierPermitConfigUpdate,
) -> Any:
    """Partially update a carrier permit config."""
    config = await CarrierPermitConfig.find(db, config_id)
    if not config or config.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Permit config not found",
        )
    update_data = config_in.model_dump(exclude_unset=True)

    # Validate that the new credential_id belongs to this carrier
    if "credential_id" in update_data and update_data["credential_id"] is not None:
        from fleetmule_core.models.credential import ClientCredential

        cred = await db.get(ClientCredential, update_data["credential_id"])
        if not cred or cred.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Credential not found or does not belong to this carrier.",
            )

    # Changing the linked credential invalidates any prior verification — the
    # new (or removed) credential has not been proven against the portal yet.
    credential_reset = (
        "credential_id" in update_data
        and update_data["credential_id"] != config.credential_id
    )

    for field, value in update_data.items():
        setattr(config, field, value)
    if credential_reset:
        config.credential_verified = False
    await config.save(db)
    logger.info(
        "carrier_permit_config_updated",
        config_id=config.id,
        client_id=client.id,
        user_id=current_user.id,
        fields_updated=list(update_data.keys()),
        credential_verified_reset=credential_reset,
    )
    return config


# No agent:* tag, unlike its list/create/update siblings: deleting the config
# drops the portal login binding, and rebuilding it requires entering portal
# credentials — a write that is deliberately kept off the agent surface. An
# agent could therefore take this action but never undo it, so it stays manual.
@router.delete(
    "/config/{config_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="delete_permit_config",
)
async def delete_permit_config(
    config_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> None:
    """Remove a carrier's setup for one permit portal.

    Disconnects the portal from the carrier: the stored credential link and
    sync settings go away, and no further permits can be obtained for that
    state until it is set up again. Permits already issued are untouched —
    this does not cancel anything on the state portal, which is what
    ``remove_vehicle_from_portal`` does.

    Gated on ``permits.credentials`` to match its PATCH sibling, since both
    govern the portal login binding.
    """
    config = await CarrierPermitConfig.find(db, config_id)
    if not config or config.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Permit config not found",
        )

    permit_type = config.permit_type
    await config.delete(db)
    logger.info(
        "carrier_permit_config_deleted",
        config_id=config_id,
        client_id=client.id,
        permit_type=permit_type,
        user_id=current_user.id,
    )


# ── Portal action endpoints (Celery dispatch) ──────────────────────────────────


@router.post(
    "/portal/sync",
    response_model=SyncResultRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="trigger_sync",
    openapi_extra=agent_action(
        "other",
        brief="Starts a background reconcile of one state portal's vehicle list into our permit records. Free. 404 where unsupported; then use start_inventory_fetch.",
        params={
            "permit_type": "State portal to sync: kentucky or california_ctc (the only ones that support it). Defaults to kentucky when omitted, so always pass the state."
        },
    ),
    tags=["agent:fleet"],
)
async def trigger_sync(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Trigger a full inventory sync between the portal and local DB.

    Returns HTTP 202 immediately; the sync runs in the background.
    Returns HTTP 404 if the portal does not support SYNC_INVENTORY.
    """
    if not has_capability(permit_type, PortalCapability.SYNC_INVENTORY):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support inventory sync"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        elif has_capability(permit_type, PortalCapability.LIST_VEHICLES):
            # This message is read by callers that will repeat it to a user,
            # and on its own it says more than it means: an agent told only
            # that Oregon "does not support inventory sync" reported the whole
            # portal as unsupported and stopped, when the vehicles it had been
            # asked for were one call away. Name that call — a reconcile being
            # unavailable is not the same as a portal being unreadable.
            detail += (
                "; its vehicles can still be listed — start an inventory fetch instead"
            )
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    from src.workers.celery_app import app as celery_app

    task = celery_app.send_task(
        "src.workers.tasks.permit_sync.sync_permit_inventory",
        args=[client.id, permit_type.value, current_user.id],
        queue="permits",
    )
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_sync_dispatched",
        client_id=client.id,
        permit_type=permit_type,
        task_id=task_id,
        user_id=current_user.id,
    )
    return SyncResultRead(
        task_id=task_id,
        status="dispatched",
        message="Sync started",
    )


@router.get(
    "/portal/inventory",
    response_model=list[PortalVehicleRead],
    responses={202: {"model": SyncResultRead}},
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_portal_inventory",
    openapi_extra=agent_brief(
        "Reads the LIVE vehicle list from a state portal; browser portals answer 202 with a task_id for get_permit_task_status. Saved copy: get_inventory_snapshot.",
        params={
            "permit_type": "State portal: oregon, new_mexico, new_york, kentucky or california_ctc. Defaults to kentucky when omitted, so always pass the state the user means."
        },
    ),
    tags=["agent:fleet"],
)
async def get_portal_inventory(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Fetch the live vehicle list from the portal.

    For HTTP-only portals (e.g. Kentucky): runs synchronously, returns 200
    with the vehicle list.

    For portals that need extra processing time (e.g. Oregon, NM, NY): runs in
    the background and returns 202 immediately. Poll the task status via
    GET /portal/task/{task_id} — the result will contain the vehicle list.

    Returns HTTP 404 if the portal does not support LIST_VEHICLES.
    """
    if not has_capability(permit_type, PortalCapability.LIST_VEHICLES):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support vehicle listing"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    portal_info = get_portal(permit_type)

    if portal_info.access_mode in ("browser", "hybrid"):
        # Validate config + credential up-front so callers get a fast 422
        # rather than a 202 followed by an immediately-failing worker task.
        await _load_config_and_credential(db, client.id, permit_type)

        # Browser/hybrid portals: dispatch to Celery (needs Playwright + Chromium)
        from src.workers.celery_app import app as celery_app

        task = celery_app.send_task(
            "src.workers.tasks.permit_sync.list_vehicles_browser",
            args=[client.id, permit_type.value, current_user.id],
            queue="permits",
        )
        task_id = task.id if task is not None else "mock"
        logger.info(
            "permit_list_vehicles_dispatched",
            client_id=client.id,
            permit_type=permit_type,
            task_id=task_id,
            user_id=current_user.id,
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "task_id": task_id,
                "status": "dispatched",
                "message": f"Vehicle inventory fetch started for {portal_info.name}",
            },
        )

    # HTTP-only portals: run synchronously (fast, no browser needed)
    config, credential = await _load_config_and_credential(db, client.id, permit_type)
    portal_client = _instantiate_portal_client(permit_type, credential, config)

    cache = await _get_cookie_cache()
    await portal_client.ensure_session(
        cookie_cache=cache,
        carrier_id=client.id,
        portal_name=permit_type.value,
    )
    if cache:
        await cache._redis.aclose()
    raw_vehicles = await portal_client.list_vehicles()

    return [
        PortalVehicleRead(
            vin=v.get("VIN"),
            unit_number=v.get("UnitNumber"),
            plate_number=v.get("PlateNumber"),
            registered_state=v.get("RegisteredState"),
            model_year=v.get("ModelYear"),
            make=v.get("MakeDescription"),
            combined_gross_weight=v.get("CombinedGrossWeight"),
            activity_date=v.get("ActivityDate"),
            portal_guid=v.get("Guid"),
        )
        for v in raw_vehicles
    ]


# ── Inventory fetch (full portal pull + saved snapshot) ────────────────────────


@router.post(
    "/portal/inventory/fetch",
    response_model=PermitInventoryFetchRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="start_inventory_fetch",
    openapi_extra=agent_action(
        "other",
        brief="Starts a background pull of every vehicle and permit document from one state portal into the saved snapshot. Free. 409 if running; 429 within 10 min of last.",
        params={
            "permit_type": "State portal: oregon, new_mexico, new_york, kentucky or california_ctc. Defaults to kentucky when omitted, so always pass the state the user means.",
            "notify_on_complete": "Raise an in-app alert for the requester when the run finishes. Default false.",
        },
    ),
    tags=["agent:fleet"],
)
async def start_inventory_fetch(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    request_body: StartInventoryFetchRequest = StartInventoryFetchRequest(),
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Start a full portal inventory fetch (all units + permit documents).

    Creates a ``PermitInventoryFetch`` job row and starts the fetch in the
    background, returning HTTP 202 with the job so the UI can immediately show
    progress and survive a page reload.  404 if the portal cannot list
    vehicles; 409 if a fetch is already running for this portal.

    The body is optional because every field on it is — it carries only the
    "alert me when it finishes" flag, which defaults to off for a caller that
    did not ask for one, and the web confirm modal sends its value explicitly.
    Required, it made a bare ``POST`` a 422, which is what the agent surface
    sends: the tool schema generated from this route lists no required body
    field. No portal's inventory could be fetched from chat, including the two
    that can otherwise be reconciled. The default here is only read, never
    mutated.
    """
    if not has_capability(permit_type, PortalCapability.LIST_VEHICLES):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support inventory fetch"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    # Validate config + credential up front (fast 422 vs. a failing worker job).
    await _load_config_and_credential(db, client.id, permit_type)

    # The duplicate-run guard, the 10-minute cooldown, and New York's
    # reuse-one-row rule all live in ``permit_fetch_service`` so the daily
    # sweep applies exactly the same ones — the single-slot browser queue
    # cannot afford the two drifting.
    try:
        fetch = await prepare_inventory_fetch(
            db,
            client_id=client.id,
            permit_type=permit_type,
            requested_by=current_user.id,
            notify_on_complete=request_body.notify_on_complete,
        )
    except FetchBlocked as blocked:
        if blocked.reason == "already_running":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An inventory fetch is already in progress for this portal.",
            ) from blocked
        retry_after = blocked.retry_after or INVENTORY_FETCH_COOLDOWN
        minutes = max(1, ceil(retry_after.total_seconds() / 60))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                "Too many requests. Inventory can only be fetched once "
                f"every 10 minutes — please try again in about {minutes} "
                f"minute{'s' if minutes != 1 else ''}."
            ),
            headers={"Retry-After": str(int(retry_after.total_seconds()))},
        ) from blocked

    task_id = await dispatch_inventory_fetch(db, fetch)

    logger.info(
        "permit_inventory_fetch_started",
        client_id=client.id,
        permit_type=permit_type,
        fetch_id=fetch.id,
        task_id=task_id,
        notify=request_body.notify_on_complete,
    )
    return fetch


@router.get(
    "/portal/inventory/fetch/latest",
    response_model=PermitInventoryFetchRead | None,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_latest_inventory_fetch",
    openapi_extra=agent_brief(
        "Status and counts of the newest inventory fetch for a portal; null if never run. A specific run: get_inventory_fetch. Saved units: get_inventory_snapshot.",
        params={
            "permit_type": "State portal: oregon, new_mexico, new_york, kentucky or california_ctc. Defaults to kentucky when omitted, so always pass the state the user means."
        },
    ),
    tags=["agent:fleet"],
)
async def get_latest_inventory_fetch(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Return the most recent fetch run for this portal (for page-load status)."""
    result = await db.execute(
        select(PermitInventoryFetch)
        .where(
            PermitInventoryFetch.client_id == client.id,
            PermitInventoryFetch.permit_type == permit_type,
        )
        .order_by(PermitInventoryFetch.id.desc())
        .limit(1)
    )
    return result.scalars().first()


@router.get(
    "/portal/inventory/fetch/{fetch_id}",
    response_model=PermitInventoryFetchRead,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_inventory_fetch",
    openapi_extra=agent_brief(
        "Status, progress and counts of one inventory fetch run by id, to poll after start_inventory_fetch. Newest run without the id: get_latest_inventory_fetch.",
        params={
            "fetch_id": "Id of the fetch run, from start_inventory_fetch or get_latest_inventory_fetch."
        },
    ),
    tags=["agent:fleet"],
)
async def get_inventory_fetch(
    fetch_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Poll a specific fetch run's status/progress."""
    fetch = await db.get(PermitInventoryFetch, fetch_id)
    if not fetch or fetch.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Fetch not found"
        )
    return fetch


@router.post(
    "/portal/inventory/fetch/{fetch_id}/cancel",
    response_model=PermitInventoryFetchRead,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="cancel_inventory_fetch",
    openapi_extra=agent_action(
        "other",
        brief="Stops a queued or running inventory fetch at once (marked cancelled). Nothing is billed; start_inventory_fetch runs it again. No effect on a finished run.",
        params={
            "fetch_id": "Id of the fetch run to stop, from start_inventory_fetch or get_latest_inventory_fetch."
        },
    ),
    tags=["agent:fleet"],
)
async def cancel_inventory_fetch(
    fetch_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Cancel a fetch run and return the portal to normal immediately.

    The run is closed in this request — same for every portal, queued or
    running — so the operator gets the portal back at once rather than
    watching "Cancelling…" while the background run winds down. Stopping the
    work itself is cooperative: the ``cancel_requested`` flag is what the
    background run polls between units and inside every long portal call, and
    it cannot always be interrupted mid-unit.
    """
    fetch = await db.get(PermitInventoryFetch, fetch_id)
    if not fetch or fetch.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Fetch not found"
        )
    if fetch.status in ACTIVE_FETCH_STATUSES:
        # Cancelling closes the run here and now — for every portal and from
        # either active state — so the portal is available again the moment the
        # operator clicks, instead of hanging on "Cancelling…" while a worker
        # winds down a browser session (or, if the task was revoked before it
        # ever ran, forever).
        #
        # The flag is what actually stops the work: a worker mid-run polls it
        # between units and inside every long portal call, tears its browser
        # down, and rewrites the same ``cancelled`` state with whatever counts
        # it managed to persist. A worker that never claimed the task leaves the
        # row correctly closed. Either way the run never reopens — the worker
        # refuses to reopen a closed row, and ``_save_fetch`` will not let a
        # progress write overwrite a terminal status.
        fetch.cancel_requested = True
        fetch.status = PermitFetchStatus.cancelled
        fetch.completed_at = datetime.now(UTC)
        # A cancel supersedes any error from an earlier run on this (reused) row,
        # so the UI never shows a stale/misleading message after cancelling.
        fetch.error_message = None
        fetch.failure_summary = None
        await fetch.save(db)

        # Mirror it onto the config the portal card reads, so its sync banner
        # clears too — "back to normal" has to include the error left behind by
        # whatever the operator was cancelling out of.
        config_result = await db.execute(
            select(CarrierPermitConfig).where(
                CarrierPermitConfig.client_id == client.id,
                CarrierPermitConfig.permit_type == fetch.permit_type,
            )
        )
        config = config_result.scalars().first()
        if config is not None:
            config.last_sync_status = "cancelled"
            config.last_sync_error = None
            await config.save(db)

        # Best-effort revoke so a still-queued task never starts.
        try:
            from src.workers.celery_app import app as celery_app

            if fetch.celery_task_id:
                celery_app.control.revoke(fetch.celery_task_id, terminate=False)
        except Exception as exc:
            logger.warning(
                "permit_inventory_fetch_revoke_failed",
                fetch_id=fetch_id,
                error=str(exc)[:200],
            )
        logger.info(
            "permit_inventory_fetch_cancelled",
            client_id=client.id,
            permit_type=str(fetch.permit_type),
            fetch_id=fetch_id,
            user_id=current_user.id,
        )
    return fetch


@router.get(
    "/portal/inventory/vehicles",
    response_model=PermitInventorySnapshotRead,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_inventory_snapshot",
    openapi_extra=agent_brief(
        "Reads the SAVED result of the last inventory fetch: portal units (unmatched first), their fleet match, tractors missing. Live: get_portal_inventory.",
        params={
            "permit_type": "State portal: oregon, new_mexico, new_york, kentucky or california_ctc. Defaults to kentucky when omitted, so always pass the state the user means."
        },
    ),
    tags=["agent:fleet"],
)
async def get_inventory_snapshot(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Return the saved portal inventory snapshot + latest run status.

    ``vehicles`` are the units from the most recent fetch (matched *and*
    unmatched), unmatched first so missing units are easy to spot.
    """
    latest_result = await db.execute(
        select(PermitInventoryFetch)
        .where(
            PermitInventoryFetch.client_id == client.id,
            PermitInventoryFetch.permit_type == permit_type,
        )
        .order_by(PermitInventoryFetch.id.desc())
        .limit(1)
    )
    latest = latest_result.scalars().first()

    v_result = await db.execute(
        select(PermitPortalVehicle)
        .where(
            PermitPortalVehicle.client_id == client.id,
            PermitPortalVehicle.permit_type == permit_type,
        )
        .order_by(
            PermitPortalVehicle.is_matched,
            PermitPortalVehicle.unit_number,
        )
    )
    vehicles = v_result.scalars().all()

    # Resolve the carrier's own unit number for each VIN-matched unit so the UI
    # can surface the fleet unit number rather than the portal's.
    #
    # A match is re-checked against the fleet *as it is now*, not trusted as
    # stored. ``is_matched`` is written at fetch time, while the reverse count
    # below is live — so a truck set inactive or archived after the fetch (or a
    # snapshot taken before matching was narrowed to in-service units) stayed
    # "in fleet" on one side of the screen and "not a fleet tractor" on the
    # other, and the footer's numbers stopped adding up. Same in-service scope
    # as ``_persist_portal_inventory``.
    from fleetmule_core.models.driver import Vehicle, VehicleStatus

    matched_ids = {v.matched_vehicle_id for v in vehicles if v.matched_vehicle_id}
    fleet_by_id: dict[int, tuple[str | None, str | None, str]] = {}
    if matched_ids:
        fleet_result = await db.execute(
            select(Vehicle.id, Vehicle.unit_number, Vehicle.vin, Vehicle.type).where(
                Vehicle.id.in_(matched_ids),
                Vehicle.client_id == client.id,
                Vehicle.archived_at.is_(None),
                Vehicle.status == VehicleStatus.active,
            )
        )
        fleet_by_id = {
            vid: (unit, vin, vtype) for vid, unit, vin, vtype in fleet_result.all()
        }

    def _vin_key(vin: str | None) -> str:
        return (vin or "").strip().upper()

    # One fleet vehicle is "in fleet" for one portal row. Snapshots written
    # before the unit-number fallback stopped double-claiming can hold two rows
    # pointing at the same truck; the row that names it by VIN keeps it.
    claim_order = sorted(
        vehicles,
        key=lambda v: (
            not (
                v.matched_vehicle_id in fleet_by_id
                and _vin_key(v.vin)
                and _vin_key(v.vin) == _vin_key(fleet_by_id[v.matched_vehicle_id][1])
            ),
        ),
    )
    owner_row: dict[int, int] = {}
    for v in claim_order:
        if v.matched_vehicle_id in fleet_by_id:
            owner_row.setdefault(v.matched_vehicle_id, v.id)

    vehicle_reads: list[PermitPortalVehicleRead] = []
    for v in vehicles:
        read = PermitPortalVehicleRead.model_validate(v, from_attributes=True)
        if owner_row.get(v.matched_vehicle_id) == v.id:
            unit, _vin, vtype = fleet_by_id[v.matched_vehicle_id]
            read.is_matched = True
            read.matched_unit_number = unit
            read.matched_vehicle_type = str(vtype) if vtype is not None else None
        else:
            read.is_matched = False
            read.matched_vehicle_id = None
        vehicle_reads.append(read)
    # Re-sorted because a match can have lapsed since the query ordered them;
    # stable, so the unit-number order within each group is the query's.
    vehicle_reads.sort(key=lambda r: r.is_matched)

    # Reverse view: active fleet tractors that never surfaced in the portal
    # snapshot (missing from the permits). Trailers are excluded per product ask.
    # Shared with the daily sweep, which turns the same list into an alert or a
    # batch of enrollments — the two must not drift.
    missing_count, fleet_total = await missing_tractor_count(db, client.id, permit_type)

    return PermitInventorySnapshotRead(
        fetch=(
            PermitInventoryFetchRead.model_validate(latest, from_attributes=True)
            if latest is not None
            else None
        ),
        vehicles=vehicle_reads,
        fleet_tractors_total=fleet_total,
        fleet_tractors_missing=missing_count,
    )


@router.post(
    "/portal/add-vehicle",
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="add_vehicle_to_portal",
    openapi_extra=agent_action(
        "other",
        brief="Enrols a vehicle with a state portal; PAID where the state charges (NM $10/yr, NY $1.50, CA varies; KY, OR free). Confirm. Cancel: remove_vehicle_from_portal.",
        params={
            "permit_type": "State portal: oregon, new_mexico, new_york, kentucky or california_ctc. Defaults to kentucky when omitted, so always pass the state the user means.",
            "vehicle_id": "Id of the fleet vehicle to enrol (needs a VIN); find it with list_vehicles.",
            "unit_number": "Unit number to send the portal; defaults to the vehicle's own.",
            "plate_number": "License plate number to register, e.g. 'ABC1234'. Give it when the user has it; the vehicle record's plate is not used.",
            "registered_state": "Two-letter state the plate is registered in, e.g. 'TX'; defaults to the vehicle's plate state.",
            "combined_gross_weight": "Combined gross weight in pounds, e.g. 80000 (80000 when omitted).",
        },
    ),
    tags=["agent:fleet"],
)
async def add_vehicle_to_portal(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    request_body: AddVehicleToPortalRequest,
    response: Response,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Add a vehicle to the portal inventory.

    For HTTP-only portals (e.g. Oregon): runs synchronously, returns 200.
    For portals that need extra processing time (e.g. Kentucky): runs in the
    background and returns 202.
    Returns HTTP 404 if the portal does not support ADD_VEHICLE, and HTTP 409
    when this vehicle is already being enrolled on this portal — by an earlier
    request, by the Telegram button on the missing-units alert, or by the
    nightly sweep's auto-enrollment. All three share one claim
    (``permit_enrollment_service.claim_enrollment``), because on the portals
    that charge per vehicle a second enrollment is a second bill and New Mexico
    issues no credit for the year it cancels.
    """
    if not has_capability(permit_type, PortalCapability.ADD_VEHICLE):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support adding vehicles"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    portal_info = get_portal(permit_type)

    # Resolve and tenant-check the vehicle before claiming: a vehicle_id
    # belonging to another carrier must 404 here, not consume a claim keyed on
    # an id this carrier does not own.
    from fleetmule_core.models.driver import Vehicle

    vehicle = await db.get(Vehicle, request_body.vehicle_id)
    if not vehicle or vehicle.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Vehicle not found",
        )

    if not await claim_enrollment(client.id, permit_type, vehicle.id):
        logger.info(
            "permit_add_vehicle_already_in_flight",
            client_id=client.id,
            permit_type=permit_type,
            vehicle_id=vehicle.id,
            user_id=current_user.id,
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"{portal_info.name} is already enrolling this vehicle. Wait "
                "for it to finish before starting another — running two can "
                "enroll (and bill) the vehicle twice."
            ),
        )

    # HTTP-only portals: run synchronously (fast, no browser needed).
    # Wrapped so that every way out other than a successful enrollment hands
    # the claim back — a portal that rejected the VIN, a login that failed, a
    # timeout. The vehicle is not enrolled in any of those cases, so locking it
    # out for the claim's full hour would just block the operator's retry.
    if portal_info.access_mode == "http":
        # Setup only. Everything up to (but NOT including) the add_vehicle call
        # provably enrolled nothing, so a failure here hands the claim back
        # rather than locking the operator's retry out for the full hour.
        try:
            config, credential = await _load_config_and_credential(
                db, client.id, permit_type
            )
            portal_client = _instantiate_portal_client(permit_type, credential, config)
            cache = await _get_cookie_cache()
            try:
                await portal_client.ensure_session(
                    cookie_cache=cache,
                    carrier_id=client.id,
                    portal_name=permit_type.value,
                )
            finally:
                if cache and hasattr(cache, "_redis"):
                    await cache._redis.aclose()
        except Exception:
            await release_enrollment_claim(client.id, permit_type, vehicle.id)
            raise

        overrides = request_body.model_dump(exclude_unset=True)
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
            client_id=client.id,
            permit_type=permit_type,
            vehicle_id=request_body.vehicle_id,
            success=op_result.success,
            message=op_result.message,
            user_id=current_user.id,
        )
        # A raised exception from here on is the *unknown* case — a timeout or
        # a reset can land after the portal has already accepted the vehicle —
        # so the claim is deliberately kept and left to expire. Only a portal
        # that answered "no" is a definite non-enrollment.
        if not op_result.success:
            await release_enrollment_claim(client.id, permit_type, vehicle.id)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=scrub_message(op_result.error or op_result.message or ""),
            )
        response.status_code = status.HTTP_200_OK
        return SyncResultRead(
            task_id="inline",
            status="success",
            message=scrub_message(op_result.message or "Vehicle added successfully"),
        )

    # Browser/hybrid portals: dispatch to Celery (slow, needs Playwright)
    from src.workers.celery_app import app as celery_app

    try:
        task = celery_app.send_task(
            "src.workers.tasks.permit_sync.add_vehicle_to_portal",
            args=[
                client.id,
                permit_type.value,
                request_body.vehicle_id,
                current_user.id,
                request_body.model_dump(exclude_unset=True),
            ],
            queue="permits",
        )
    except Exception:
        # The message never left, so nothing is in flight — hand the claim back
        # rather than locking the vehicle out until the TTL expires.
        await release_enrollment_claim(client.id, permit_type, vehicle.id)
        raise
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_add_vehicle_dispatched",
        client_id=client.id,
        permit_type=permit_type,
        vehicle_id=request_body.vehicle_id,
        task_id=task_id,
        user_id=current_user.id,
    )
    response.status_code = status.HTTP_202_ACCEPTED
    return SyncResultRead(
        task_id=task_id,
        status="dispatched",
        message="Add vehicle task dispatched",
    )


# Long enough to outlast a cancellation that runs to its hard time limit, so a
# job still working the portal keeps its claim; short enough that a worker that
# died without releasing it does not strand the vehicle for long.
_CANCEL_CLAIM_TTL_SECONDS = 480


def _cancel_claim_key(client_id: int, permit_type: PermitType, vin: str) -> str:
    """Key the claim by exactly what a duplicate would repeat."""
    return f"permit:cancel:{client_id}:{permit_type.value}:{vin}"


async def _claim_cancellation(
    client_id: int, permit_type: PermitType, vin: str
) -> bool:
    """Take an exclusive claim on cancelling one vehicle's permit.

    A second dispatch for the same vehicle and state is never something the
    user meant — it is a double-click, an impatient refresh, or a model
    re-issuing a call whose result it did not see. The first job may already
    have cancelled by the time the second reaches the portal, and the second
    then either fails confusingly or cancels a permit bought again since.

    Best-effort by design: without Redis, or with Redis unreachable, this
    grants the claim rather than refusing. The guard is a second line — the
    surfaces track their own in-flight jobs — and a Redis outage must not take
    permit cancellation down with it. The failure is logged so the degraded
    state is visible rather than silent.

    The claim expires on its own rather than being released when the job
    finishes: the worker is the only party that knows the outcome, and a
    cancellation whose outcome is unknown is precisely one that must not be
    re-run. Waiting out the TTL is the correct behaviour for that case and an
    acceptable cost for the rest.
    """
    from src.settings.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        return True

    from redis.asyncio import Redis as AsyncRedis

    try:
        r = AsyncRedis.from_url(settings.REDIS_URL)
        try:
            took = await r.set(
                _cancel_claim_key(client_id, permit_type, vin),
                "1",
                nx=True,
                ex=_CANCEL_CLAIM_TTL_SECONDS,
            )
        finally:
            await r.aclose()
    except Exception:
        logger.warning("permit_cancel_claim_unavailable", exc_info=True)
        return True
    return bool(took)


async def _release_cancellation_claim(
    client_id: int, permit_type: PermitType, vin: str
) -> None:
    """Give a claim back after a dispatch that never produced a job."""
    from src.settings.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        return

    from redis.asyncio import Redis as AsyncRedis

    try:
        r = AsyncRedis.from_url(settings.REDIS_URL)
        try:
            await r.delete(_cancel_claim_key(client_id, permit_type, vin))
        finally:
            await r.aclose()
    except Exception:
        logger.debug("permit_cancel_claim_release_failed", exc_info=True)


# Portals whose automation only runs headed. Chromium cannot start headed
# without a display and the browser-worker image ships none, so a job
# dispatched for one of these cannot succeed — it burns a worker slot until
# the soft time limit kills it and reports a failure that reads like the
# portal's fault. Named here rather than in the portal registry because the
# constraint belongs to how we run the worker, not to what the portal can do:
# the same automation works on a desktop session today, and resolving the
# image is what removes the entry.
#
# Acquisition and credential verification for these portals have the same
# problem and are deliberately left alone — they are existing flows with
# their own failure handling, and changing them is not this route's job.
_PORTALS_NEEDING_A_DISPLAY: frozenset[PermitType] = frozenset({PermitType.new_york})


@router.post(
    "/portal/remove-vehicle",
    response_model=SyncResultRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="remove_vehicle_from_portal",
    openapi_extra=agent_action(
        "other",
        brief="CANCELS a vehicle's permit at the state portal (NM, OR, KY). Irreversible, usually no refund. Confirm vehicle and state first. Not delete_permit (record only).",
        params={
            "permit_type": "State portal to cancel on: oregon, new_mexico or kentucky (new_york is currently refused with 503; california_ctc has no cancel). Required: use the state the user named.",
            "vehicle_id": "Id of the fleet vehicle whose permit to cancel; its VIN is read from the record. Give this or vin.",
            "vin": "17-character VIN of the vehicle; use when there is no vehicle_id.",
            "portal_vehicle_guid": "Kentucky's own vehicle id. Usually omit it: it is read from the last inventory fetch. On VIN-keyed portals it can carry the unit number as a fallback.",
        },
    ),
    tags=["agent:fleet"],
)
async def remove_vehicle_from_portal(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    request_body: RemoveVehicleFromPortalRequest,
    # Required, and deliberately without the default its read-only siblings
    # carry. A default answers "which state" for a caller that never said,
    # and here that answer cancels a real permit in a state nobody named —
    # irreversibly, with no refund, and plausibly on a carrier that holds
    # permits in several states. The wrong-state case is worse than the
    # unspecified one: a caller that omits it gets a 422 it can correct,
    # where a default gets a cancellation it cannot. The read-only siblings
    # keep their default because a wrong guess there costs a re-read; the
    # other route that ends something identifies its target outright too.
    permit_type: PermitType,
) -> Any:
    """Cancel a vehicle's permit on the state portal.

    Ends the carrier's registration for that vehicle with New Mexico, Oregon
    or Kentucky — the portal-side counterpart to deleting the permit record.
    Identify the vehicle by ``vehicle_id`` (the VIN is read from the fleet
    record) or by ``vin`` directly; Kentucky additionally needs
    ``portal_vehicle_guid`` because KYU matches on its own id. New York
    supports cancellation but cannot be run from here yet and returns 503.

    ``permit_type`` names the state and has no default: pass the state the
    user actually asked about. Cancellation is irreversible and earns no
    refund on most portals, so the caller is expected to have confirmed both
    the vehicle and the state with the user first.

    Returns HTTP 202 immediately; the cancellation runs asynchronously and its
    outcome is read from the task status. Returns HTTP 404 if the portal does
    not support cancellation, or if ``vehicle_id`` names no vehicle belonging
    to this carrier; HTTP 503 for a portal we cannot drive right now; and
    HTTP 409 when a cancellation for the same vehicle and state is already
    running.
    """
    portal_info = get_portal(permit_type)
    if not has_capability(permit_type, PortalCapability.REMOVE_VEHICLE):
        detail = f"{portal_info.name} does not support removing vehicles"
        if not portal_info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    if permit_type in _PORTALS_NEEDING_A_DISPLAY:
        # 503 rather than 404: the portal does support cancellation, we
        # cannot run it right now. Refusing here is the whole point — a
        # dispatched job would sit for the soft time limit and then report a
        # failure indistinguishable from the portal being down, which is the
        # one message that must not be sent about a cancellation.
        logger.warning(
            "permit_remove_vehicle_rejected_no_display",
            client_id=client.id,
            permit_type=permit_type,
            user_id=current_user.id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Cancelling a {portal_info.name} permit is temporarily "
                "unavailable. Cancel it directly in the portal for now — "
                "nothing has been changed here."
            ),
        )

    from fleetmule_core.models.driver import Vehicle

    vin = (request_body.vin or "").strip().upper()
    vehicle_id = request_body.vehicle_id

    # Resolving identifiers here (rather than in the worker) keeps the tenant
    # check on the request path: a vehicle_id belonging to another carrier must
    # fail as a 404 now, not as a dispatched job that cancels someone else's
    # permit.
    if vehicle_id is not None:
        vehicle = await db.get(Vehicle, vehicle_id)
        if not vehicle or vehicle.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Vehicle not found",
            )
        if not vin:
            vin = (vehicle.vin or "").strip().upper()

    if not vin:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "This vehicle has no VIN on file, and the portals look a permit "
                "up by VIN. Add the VIN to the vehicle record and retry."
            ),
        )

    portal_guid = (request_body.portal_vehicle_guid or "").strip()
    if portal_info.removal_requires_portal_guid and not portal_guid:
        # Kentucky selects the row by its own id, so a VIN is not enough. The
        # last inventory sync already stored that id on the permit, so read it
        # rather than making the caller run a fresh scan to hand back a value
        # we hold — the same reason the VIN is resolved above.
        portal_guid = await _stored_portal_guid(
            db, client.id, permit_type, vehicle_id=vehicle_id, vin=vin
        )
        if not portal_guid:
            # Nothing stored either, so this portal has never been synced for
            # the vehicle. Refusing now beats dispatching a job that cannot
            # succeed.
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"{portal_info.name} identifies vehicles by its own id, and "
                    "none is on file for this vehicle. Fetch the portal "
                    "inventory first, then retry the cancellation."
                ),
            )

    if not await _claim_cancellation(client.id, permit_type, vin):
        logger.info(
            "permit_remove_vehicle_already_in_flight",
            client_id=client.id,
            permit_type=permit_type,
            vin=vin,
            user_id=current_user.id,
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "A cancellation is already running for this vehicle and "
                "state. Wait for it to finish before starting another — "
                "running two can cancel a permit twice."
            ),
        )

    from src.workers.celery_app import app as celery_app

    try:
        task = celery_app.send_task(
            "src.workers.tasks.permit_sync.remove_vehicle_from_portal",
            args=[
                client.id,
                permit_type.value,
                vin,
                portal_guid,
                current_user.id,
            ],
            queue="permits",
        )
    except Exception:
        # A claim with no job behind it would lock the vehicle out for the
        # full TTL for nothing.
        await _release_cancellation_claim(client.id, permit_type, vin)
        raise
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_remove_vehicle_dispatched",
        client_id=client.id,
        permit_type=permit_type,
        vin=vin,
        vehicle_id=vehicle_id,
        portal_guid_resolved=bool(portal_guid),
        task_id=task_id,
        user_id=current_user.id,
    )
    return SyncResultRead(
        task_id=task_id,
        status="dispatched",
        message="Permit cancellation dispatched",
    )


@router.post(
    "/portal/get-document",
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    response_model=EntityDocumentRead | None,
    responses={202: {"model": PermitDocumentDispatchRead}},
    operation_id="get_permit_document",
    openapi_extra=agent_action(
        "other",
        brief="ORDERS a vehicle's permit: enrols it at the state and PAYS the fee if unregistered (NM $10, NY $1.50, CA varies). Not a lookup: list_permits_by_vehicle.",
        params={
            "permit_type": "State portal: oregon, new_mexico, new_york, kentucky or california_ctc. Defaults to kentucky when omitted, so always pass the state the user means.",
            "vehicle_id": "Id of the vehicle to get the permit for; it needs a VIN and the portal's required fields (year, make, plate...). Find it with list_vehicles.",
        },
    ),
    tags=["agent:fleet"],
)
async def get_permit_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    request_source: RequestSource,
    request_body: GetPermitDocumentRequest,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Obtain a permit: enrolls the vehicle and pays if it is not registered yet.

    Despite the name this is the acquisition path, not a lookup — when the
    vehicle is not already registered with the state it enrolls it and pays the
    portal's fee (New Mexico $10/yr, New York $1.50 biennial, California
    variable). Never call it to inspect or find an existing permit; use
    ``list_permits_by_vehicle`` for that, and ``remove_vehicle_from_portal``
    to cancel one.

    Calling it again while a request for the same vehicle and portal is still
    running is safe: nothing new is dispatched and the response describes the
    run already going (``status`` ``"already_running"``, with that run's
    ``task_id``, or no ``task_id`` at all if it has not started processing yet
    — use ``run_id`` and ``list_permit_runs`` then). Calling it again *after*
    one has finished is a fresh acquisition and can enroll and charge a second
    time, so do that only when the user asked for it. That guard is this
    operation's alone — ``create_permit`` and ``retry_permit`` reach the same
    portal with nothing de-duplicating them.

    Portals that need extra processing time (KY, OR, NM, NY) run this in the
    background and return 202 immediately with ``status`` ``"dispatched"``.
    Poll it via GET /portal/task/{task_id}.

    Returns HTTP 404 if the portal does not support GET_DOCUMENT.
    Returns HTTP 422 if the vehicle is not found, does not belong to this carrier,
    or has no VIN.
    Returns HTTP 503 if the request could not be queued at all — nothing
    reached the portal, so it is safe to try again.
    """
    if not has_capability(permit_type, PortalCapability.GET_DOCUMENT):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support fetching permit documents"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    portal_info = get_portal(permit_type)

    if portal_info.access_mode in ("browser", "hybrid"):
        # Validate vehicle before dispatching Celery task (same checks as the
        # sync HTTP path below) so we fail fast with a clear 404/422 instead
        # of returning a misleading 202 for a task that will immediately fail.
        from fleetmule_core.models.driver import Vehicle

        vehicle = await db.get(Vehicle, request_body.vehicle_id)
        if not vehicle or vehicle.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Vehicle not found",
            )
        if not vehicle.vin:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Vehicle does not have a VIN — cannot fetch permit document",
            )

        # Validate portal-specific required fields before dispatching.
        required = _PORTAL_REQUIRED_FIELDS.get(permit_type.value, [])
        missing = [f for f in required if not getattr(vehicle, f, None)]
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Vehicle is missing required fields for "
                    f"{portal_info.name}: {', '.join(missing)}"
                ),
            )

        # Claim the run BEFORE dispatching. Two things depend on the row
        # existing by the time this returns: the permit page has to be able to
        # show *Processing* to somebody who did not place the request, and a
        # second request for the same vehicle + portal has to be turned away
        # rather than enrolling the vehicle with the state a second time and
        # charging the carrier's card again.
        from src.services.permit_run_service import (
            QUEUED_STALE_AFTER,
            attach_task_id,
            fail_permit_run_by_id,
            start_permit_run,
        )

        run, created = await start_permit_run(
            db,
            carrier_id=client.id,
            vehicle_id=request_body.vehicle_id,
            permit_type=permit_type,
            source=request_source,
            requested_by=current_user.id,
        )
        if not created:
            # Somebody is already ordering this exact permit. Hand back the
            # run they started, so the caller reports (and polls) the real
            # request instead of believing it opened a second one.
            if run.client_id != client.id:
                # ``find_active_run`` matches on vehicle + portal alone, which
                # is right while a vehicle belongs to one carrier for the life
                # of a run. If that ever stops holding, the alternative to
                # refusing is echoing another carrier's run id and task id
                # back to this one.
                logger.error(
                    "permit_run_carrier_mismatch",
                    request_client_id=client.id,
                    run_client_id=run.client_id,
                    run_id=run.id,
                    vehicle_id=request_body.vehicle_id,
                )
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=(
                        "A permit request for this vehicle is already running "
                        "under a different carrier."
                    ),
                )
            logger.info(
                "permit_document_browser_already_running",
                client_id=client.id,
                permit_type=permit_type,
                vehicle_id=request_body.vehicle_id,
                run_id=run.id,
                task_id=run.celery_task_id,
            )
            content: dict[str, Any] = {
                "status": "already_running",
                "message": (
                    f"A {portal_info.name} permit request for this vehicle "
                    "is already in progress — no second request was sent."
                ),
                "run_id": run.id,
            }
            # Omitted rather than empty when the run has not reached a worker:
            # a caller handed ``task_id: ""`` polls with it regardless of what
            # the docstring says, and gets a stranger's answer or a 404.
            if run.celery_task_id:
                content["task_id"] = run.celery_task_id
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content=content,
            )

        # Dispatch async Celery task for browser/hybrid portals (KY, OR, NM, NY)
        from src.workers.celery_app import app as celery_app

        try:
            task = celery_app.send_task(
                "src.workers.tasks.permit_automation.get_permit_document_browser",
                args=[
                    client.id,
                    permit_type.value,
                    request_body.vehicle_id,
                    current_user.id,
                ],
                queue="permits",
                # The row stops believing in a queued run after
                # QUEUED_STALE_AFTER; the message has to stop at the same
                # moment, not merely a similar one. Without this a message
                # that outlives its row still executes — against a run the
                # user has already been told is dead and may have replaced,
                # which is a second enrolment and a second charge.
                expires=QUEUED_STALE_AFTER.total_seconds(),
            )
        except Exception:
            logger.exception(
                "permit_document_browser_dispatch_failed",
                client_id=client.id,
                permit_type=permit_type,
                vehicle_id=request_body.vehicle_id,
                run_id=run.id,
            )
            # The run is claimed but nothing will ever work on it, so close it
            # rather than let it hold the vehicle's portal until it goes
            # stale. Guarded because whatever stopped the broker may well have
            # stopped the database too, and a failure here must not turn a
            # clean 503 into a 500 — the staleness sweep is the backstop.
            try:
                await fail_permit_run_by_id(
                    db,
                    run.id,
                    message=(
                        "The permit request could not be queued. Please try again."
                    ),
                )
            except Exception:  # noqa: BLE001 — the 503 outranks the bookkeeping
                logger.warning(
                    "permit_run_close_after_dispatch_failure_failed", run_id=run.id
                )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Could not queue the permit request. Please try again.",
            ) from None

        task_id = task.id if task is not None else "mock"
        try:
            await attach_task_id(db, run.id, task_id)
        except Exception:  # noqa: BLE001 — the work is already dispatched
            # Reporting failure here would be a lie the user acts on: the task
            # is running, and a retry prompted by a 500 would be refused by
            # the run this write failed to annotate. The worker re-attaches
            # the id itself when it picks the run up.
            logger.warning(
                "permit_run_task_id_attach_failed", run_id=run.id, task_id=task_id
            )

        logger.info(
            "permit_document_browser_dispatched",
            client_id=client.id,
            permit_type=permit_type,
            vehicle_id=request_body.vehicle_id,
            task_id=task_id,
            run_id=run.id,
            source=str(request_source),
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "task_id": task_id,
                "status": "dispatched",
                "message": f"Permit document retrieval started for {portal_info.name}",
                "run_id": run.id,
            },
        )

    from datetime import date

    from fleetmule_core.integrations.s3 import get_s3_service
    from fleetmule_core.models.document import (
        EntityDocument,
        EntityDocumentFile,
        EntityType,
    )
    from fleetmule_core.models.driver import Vehicle
    from sqlalchemy.orm import selectinload

    from src.services.permit_document_service import (
        supersede_existing_permit_documents,
    )
    from src.services.permit_document_types import canonical_permit_document_type

    # Load and validate the vehicle
    vehicle = await db.get(Vehicle, request_body.vehicle_id)
    if not vehicle or vehicle.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Vehicle not found",
        )
    if not vehicle.vin:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Vehicle does not have a VIN — cannot fetch permit document",
        )

    # Load config + credential and instantiate portal client
    config, credential = await _load_config_and_credential(db, client.id, permit_type)
    portal_client = _instantiate_portal_client(permit_type, credential, config)

    # Authenticate with cookie cache
    cache = await _get_cookie_cache()
    try:
        await portal_client.ensure_session(
            cookie_cache=cache,
            carrier_id=client.id,
            portal_name=permit_type.value,
        )
    finally:
        if cache:
            await cache._redis.aclose()

    # Fetch the permit document PDF from the portal
    pdf_bytes = await portal_client.get_permit_document(vehicle.vin)

    # Build S3 key and upload. The document_type must be the canonical name
    # (see src/services/permit_document_types.py) — the old
    # f"{portal_info.name} Permit" form matched neither the vehicle's
    # required-documents checklist nor the vehicle-list Permits count.
    doc_type = canonical_permit_document_type(permit_type.value)
    filename = f"{permit_type.value}_permit_{date.today().isoformat()}.pdf"
    s3_key = f"clients/{client.id}/vehicle/{request_body.vehicle_id}/Permit/{filename}"

    s3_service = get_s3_service()
    success = s3_service.upload_file(
        file_content=pdf_bytes,
        object_name=s3_key,
        content_type="application/pdf",
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload file to storage",
        )

    # Supersede any earlier permit document of this type on the vehicle so
    # repeat fetches don't accumulate duplicate pending_review rows (same
    # contract as the browser-automation and inventory-fetch paths).
    await supersede_existing_permit_documents(
        db,
        client_id=client.id,
        vehicle_id=request_body.vehicle_id,
        permit_type=permit_type.value,
    )

    # Create document record
    document = EntityDocument(
        client_id=client.id,
        entity_type=EntityType.vehicle,
        entity_id=request_body.vehicle_id,
        document_type=doc_type,
        notes=f"Fetched from {portal_info.name} portal",
    )
    await document.save(db)

    # Create file record
    file_record = EntityDocumentFile(
        document_id=document.id,
        s3_key=s3_key,
        filename=filename,
        mime_type="application/pdf",
        size_bytes=len(pdf_bytes),
        uploaded_by_id=str(current_user.id),
    )
    await file_record.save(db)

    logger.info(
        "permit_document_fetched",
        client_id=client.id,
        permit_type=permit_type,
        vehicle_id=request_body.vehicle_id,
        vin=vehicle.vin,
        document_id=document.id,
        user_id=current_user.id,
    )

    # Reload with files relationship
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return result.one()


@router.post(
    "/portal/credentials/verify",
    response_model=SyncResultRead,
    responses={202: {"model": SyncResultRead}},
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="verify_portal_credentials",
    openapi_extra=agent_action(
        "other",
        brief="Test-signs in to a state portal with the saved login and marks it verified. Free; changes nothing at the state. Browser portals return a task_id to poll.",
        params={
            "permit_type": "State portal: oregon, new_mexico, new_york, kentucky or california_ctc. Defaults to kentucky when omitted, so always pass the state the user means."
        },
    ),
    tags=["agent:fleet"],
)
async def verify_portal_credentials(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    response: Response,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Test portal credentials.

    For HTTP-only portals: runs synchronously, returns 200.
    For portals that need extra processing time (Oregon, NM, NY, Kentucky):
    runs in the background and returns 202 — callers must poll the task
    status. Kentucky needs a state-side sign-in step before its HTTP calls
    work, so it takes the async path too.
    Returns HTTP 404 if the portal does not support AUTHENTICATE.
    Returns HTTP 422 if no active permit config or credential is found.
    """
    if not has_capability(permit_type, PortalCapability.AUTHENTICATE):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support credential verification"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    portal_info = get_portal(permit_type)

    # HTTP-only portals: verify synchronously (fast, no browser needed)
    if portal_info.access_mode == "http":
        config, credential = await _load_config_and_credential(
            db, client.id, permit_type
        )
        portal_client = _instantiate_portal_client(permit_type, credential, config)
        cache = await _get_cookie_cache()
        try:
            await portal_client.ensure_session(
                cookie_cache=cache,
                carrier_id=client.id,
                portal_name=permit_type.value,
            )
            if not config.credential_verified:
                config.credential_verified = True
                await config.save(db)
            logger.info(
                "permit_credential_verify_success",
                client_id=client.id,
                permit_type=permit_type,
                user_id=current_user.id,
            )
            response.status_code = status.HTTP_200_OK
            return SyncResultRead(
                task_id="inline",
                status="success",
                message="Credentials verified successfully",
            )
        except Exception as exc:
            # The raw exception (a portal HTTP error, a parse failure) is
            # never returned — only logged, for support — this route is an
            # agent tool and its detail reaches the AI agent as well as the
            # web app.
            logger.warning(
                "permit_credential_verify_failed",
                client_id=client.id,
                permit_type=permit_type,
                error=str(exc),
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "Credential verification failed. Check the saved sign-in "
                    "details for this portal and try again."
                ),
            ) from None
        finally:
            if cache and hasattr(cache, "_redis"):
                await cache._redis.aclose()

    # Browser/hybrid portals: validate config + credential up-front so callers
    # get a fast 422 rather than a 202 followed by an immediately-failing worker
    # task when no active config or credential is configured.
    await _load_config_and_credential(db, client.id, permit_type)

    # Browser/hybrid portals: dispatch to Celery (slow, needs Playwright)
    from src.workers.celery_app import app as celery_app

    task = celery_app.send_task(
        "src.workers.tasks.permit_sync.verify_portal_credentials",
        args=[client.id, permit_type.value, current_user.id],
        queue="permits",
    )
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_credential_verify_dispatched",
        client_id=client.id,
        permit_type=permit_type,
        task_id=task_id,
        user_id=current_user.id,
    )
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "task_id": task_id,
            "status": "dispatched",
            "message": "Credential verification started",
        },
    )


@router.post(
    "/portal/pay-past-due-fee",
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    responses={202: {"model": SyncResultRead}},
    operation_id="pay_past_due_fee",
    openapi_extra=agent_action(
        "commit_payment",
        brief="PAYS a California CTC past-due compliance fee on the card, then re-fetches the certificate. Real money, no undo. Only after a non_compliant result; confirm.",
        params={
            "permit_type": "Must be california_ctc (the default); any other value is rejected with 404.",
            "vehicle_id": "Id of the non-compliant vehicle (needs a VIN); find it with list_vehicles.",
        },
    ),
    tags=["agent:fleet"],
)
async def pay_past_due_fee(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    request_body: GetPermitDocumentRequest,
    permit_type: PermitType = PermitType.california_ctc,
) -> Any:
    """Pay a vehicle's past-due California CTC compliance fee.

    Triggered by the "Proceed payment" action shown when a CTC get-document
    returns ``non_compliant`` with ``can_proceed_payment=True``. Runs in the
    background (signs in, pays the fee on the hosted checkout, then
    re-fetches the certificate) and returns 202. Poll the task status via
    GET /portal/task/{task_id}.

    Returns HTTP 404 if the portal is not California CTC.
    Returns HTTP 422 if the vehicle is not found, not this carrier's, or has no
    VIN.
    """
    if permit_type != PermitType.california_ctc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Past-due fee payment is only supported for California CTC",
        )

    from fleetmule_core.models.driver import Vehicle

    vehicle = await db.get(Vehicle, request_body.vehicle_id)
    if not vehicle or vehicle.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Vehicle not found",
        )
    if not vehicle.vin:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Vehicle does not have a VIN — cannot pay a CTC fee",
        )

    from src.workers.celery_app import app as celery_app

    task = celery_app.send_task(
        "src.workers.tasks.permit_automation.pay_ctc_past_due_fee",
        args=[client.id, request_body.vehicle_id, current_user.id],
        queue="permits",
    )
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_pay_ctc_fee_dispatched",
        client_id=client.id,
        vehicle_id=request_body.vehicle_id,
        task_id=task_id,
        user_id=current_user.id,
    )
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "task_id": task_id,
            "status": "dispatched",
            "message": "California CTC past-due fee payment started",
        },
    )


@router.get(
    "/portal/task/{task_id}",
    response_model=PermitTaskStatusResponse,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_permit_task_status",
    openapi_extra=agent_brief(
        "Polls a background permit task (sync, fetch, enrol, cancel, verify, order, pay) for its state and user-safe result. Use the task_id the starting call returned.",
        params={
            "task_id": "The task_id returned by the call that started the job (trigger_sync, get_permit_document, remove_vehicle_from_portal ...)."
        },
    ),
    tags=["agent:fleet"],
)
async def get_permit_task_status(
    task_id: str,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get the status of a dispatched permit portal task.

    Returns the background task state (PENDING, STARTED, SUCCESS, FAILURE,
    RETRY) and the result once the task has completed. The result is always
    the user-safe view — ``title``/``category``/``portal_issue``/
    ``portal_name``/``retry_eligible``/``user_message`` on failure — never the
    internal failure detail: this response is read by the web app AND by the
    AI agent, which repeats it to carriers verbatim.

    The task must have been dispatched for this carrier — returns 404 if the
    task_id is unknown or belongs to a different carrier.
    """
    result = _resolve_owned_task_result(task_id, client.id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found",
        )

    response = {
        "task_id": task_id,
        "status": result.status,
        "result": None,
    }
    if result.ready():
        if result.successful():
            response["result"] = public_task_result(
                result.result,
                task_name=result.name,
                permit_type=_best_effort_permit_type(result.args),
            )
        else:
            # The worker converts every failure it can into a structured
            # result, so reaching here means something escaped it entirely.
            # ``str(result.result)`` is the raw exception — never logged or
            # returned in full; only a truncated copy goes to the worker logs
            # for support, and the response gets a clean catalogue summary.
            logger.warning(
                "permit_task_failed_unstructured",
                task_id=task_id,
                client_id=client.id,
                error=str(result.result)[:500],
            )
            response["result"] = _opaque_task_failure(result.name)
    return response


def _best_effort_permit_type(task_args: tuple | list | None) -> str | None:
    """Best-effort ``permit_type`` guess from a task's positional args.

    Every permit task that takes one puts it at ``args[1]`` (see
    ``src.services.permit_failure_public._best_effort_permit_type`` for the
    full rationale) — used only to resolve a portal display name, never to
    change what is returned.
    """
    if not task_args or len(task_args) < 2:
        return None
    candidate = task_args[1]
    return candidate if isinstance(candidate, str) else None


# The task whose unclassified death is ambiguous rather than harmless: it ends
# a state registration, so "it stopped, try again" is the one thing that must
# never be said about it without knowing whether it landed.
_CANCEL_TASK_NAME = "src.workers.tasks.permit_sync.remove_vehicle_from_portal"


def _opaque_task_failure(task_name: str | None) -> dict:
    """The result payload for a permit task that died without classifying itself.

    An unclassified death is by definition a run whose outcome nobody
    recorded, so nothing here may assert what did or did not happen at the
    portal. What it can do is say which way the uncertainty cuts, and that
    depends on what was being attempted.

    A cancellation may already have ended the registration, and both the web
    UI and Molly read this payload and act on it — so it says the outcome is
    unknown and sends the reader to the portal. Anything else keeps the
    original wording, minus the claim that nothing was charged: a request
    that died after checkout cannot promise that either, and the retry
    endpoint next door already refuses post-checkout retries for exactly
    that reason.

    *task_name* comes from the result backend and is ``None`` when the name
    was not recorded. Unknown is treated as the cautious branch: a payload
    that cannot tell which task it describes cannot promise anything about
    it.

    The returned shape already matches :func:`public_failure_view`'s output
    exactly — ``title``/``category``/``portal_issue``/``portal_name``/
    ``retry_eligible``/``user_message``, nothing else — since it is built
    from the same catalogue rather than a hand-written dict.
    """
    if task_name is None or task_name == _CANCEL_TASK_NAME:
        category = CANCELLATION_UNKNOWN_CATEGORY
    else:
        category = "automation_error"
    failure = public_failure_view({"category": category, "retry_eligible": False})
    return {
        "success": False,
        "error": category,
        "message": failure["user_message"],
        "failure": failure,
    }


def _resolve_owned_task_result(task_id: str, client_id: int):
    """Resolve a Celery ``AsyncResult`` for *task_id*, scoped to *client_id*.

    Shared by ``get_permit_task_status`` and ``schedule_permit_retry`` — both
    need the same "is this task even this carrier's" check before trusting
    anything about it.

    Best-effort carrier ownership check: if Celery stored the task args
    (requires ``result_extended=True``), verify ``args[0]`` matches the
    requesting carrier. If args aren't available (task still queued, or
    dispatched before ``result_extended`` was enabled), fall through — task
    UUIDs are cryptographically random and not guessable.

    Returns the ``AsyncResult``, or ``None`` when the task is known to
    belong to a different carrier (callers should treat that the same as
    "not found" — a 404/422, never revealing the task exists at all).
    """
    from src.workers.celery_app import app as celery_app

    result = celery_app.AsyncResult(task_id)
    task_args = result.args  # tuple or None (requires result_extended=True)
    if task_args and len(task_args) >= 1 and task_args[0] != client_id:
        return None
    return result


# ── Scheduled retries ─────────────────────────────────────────────────────────


@router.post(
    "/portal/retries",
    response_model=PermitRetryJobRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="schedule_permit_retry",
)
async def schedule_permit_retry(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    request_body: SchedulePermitRetryRequest,
) -> Any:
    """Ask us to run this permit request again later.

    Offered by the failure modal only when the state portal was at fault —
    but the modal's gate is a UI nicety, not a security boundary, so this
    endpoint independently verifies eligibility itself before scheduling
    anything. It does NOT trust a client-supplied category or boolean: it
    re-fetches the Celery result for ``request_body.task_id`` (the run this
    retry is for — same lookup ``get_permit_task_status`` does, including
    the carrier-ownership check) and requires the *worker's own* verdict on
    that specific run: ``failure.retry_eligible is True``. That verdict is
    already operation-scoped — a payment task (e.g. the CTC past-due fee)
    always computes it as False regardless of error code, which a
    category-only check could never encode. ``is_retry_eligible_failure()``
    is then applied as a second, defense-in-depth check against that same
    run's own ``failure.category`` (not anything the client sent). The task
    is also bound to the exact vehicle + permit_type this request targets
    (its own ``args[1]``/``args[2]``) — an eligible task_id for vehicle A
    cannot be presented alongside a request for vehicle B. All checks must
    pass, or this returns 422 — including when the task result is missing,
    unowned, for a different vehicle/portal, not finished, or has expired
    from the result backend (its TTL means an old run simply cannot be
    retried through this endpoint any more; the operator has to trigger the
    request again).

    In particular, every mid-checkout code and ``automation_interrupted``
    are never eligible: a payment may already have been submitted, and an
    unattended re-run risks charging the card twice. The job is picked up by
    a beat sweep once its moment passes, so the promise survives the
    operator closing the tab, and the result reaches them through a
    notification (and the in-app modal, if they are still around).
    """
    from fleetmule_core.models.driver import Vehicle

    from src.services.permit_retry_service import (
        is_retry_eligible_failure,
        schedule_retry,
    )

    vehicle = await db.get(Vehicle, request_body.vehicle_id)
    if not vehicle or vehicle.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Vehicle not found",
        )

    ineligible_detail = (
        "This failure is not eligible for an automatic retry. A scheduled "
        "retry is only offered when the state portal itself was at fault, "
        "never for a failure at or after cart/checkout or from a payment "
        "run — a payment may already have been submitted."
    )

    task_result = _resolve_owned_task_result(request_body.task_id, client.id)
    if task_result is None or not task_result.ready():
        # Covers all three cases the caller cannot tell apart from a task_id
        # alone: unknown id, a different carrier's task, and an expired
        # result-backend entry (TTL) — Celery reports all of them as a
        # not-ready/PENDING lookup, so they get the same conservative answer.
        logger.warning(
            "permit_retry_rejected_task_not_found",
            client_id=client.id,
            vehicle_id=request_body.vehicle_id,
            task_id=request_body.task_id,
            user_id=current_user.id,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Could not find the failed run this retry is for — it may "
                "have expired, already completed, or belong to a different "
                "carrier. Please try the request again and retry from that "
                "fresh failure."
            ),
        )

    # Bind the task to the exact vehicle/portal this request targets. Without
    # this, a caller could present an eligible task_id for one vehicle while
    # asking to retry a different vehicle whose own failure was NOT eligible
    # (e.g. mid-checkout) — the eligibility check above would pass on the
    # wrong run entirely, which is exactly the double-charge path this
    # endpoint exists to close off. get_permit_document_browser tasks carry
    # args=[client_id, permit_type_value, vehicle_id, user_id]; when args
    # aren't available yet this falls through unchecked, same as the
    # ownership check above (task UUIDs are cryptographically random).
    task_args = task_result.args
    if task_args and len(task_args) >= 3:
        if (
            task_args[1] != request_body.permit_type.value
            or task_args[2] != request_body.vehicle_id
        ):
            logger.warning(
                "permit_retry_rejected_target_mismatch",
                client_id=client.id,
                vehicle_id=request_body.vehicle_id,
                permit_type=request_body.permit_type.value,
                task_id=request_body.task_id,
                task_permit_type=task_args[1],
                task_vehicle_id=task_args[2],
                user_id=current_user.id,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=ineligible_detail,
            )

    if not task_result.successful():
        # The task raised instead of returning a structured result (the same
        # condition get_permit_task_status calls _opaque_task_failure() for)
        # — there is no failure summary to trust, so no retry can be offered.
        logger.warning(
            "permit_retry_rejected_unstructured_result",
            client_id=client.id,
            vehicle_id=request_body.vehicle_id,
            task_id=request_body.task_id,
            user_id=current_user.id,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=ineligible_detail,
        )

    task_payload = task_result.result
    failure = task_payload.get("failure") if isinstance(task_payload, dict) else None
    task_retry_eligible = (
        isinstance(failure, dict) and failure.get("retry_eligible") is True
    )
    category = failure.get("category") if isinstance(failure, dict) else None

    if not task_retry_eligible or not is_retry_eligible_failure(category):
        logger.warning(
            "permit_retry_rejected_ineligible",
            client_id=client.id,
            vehicle_id=request_body.vehicle_id,
            permit_type=request_body.permit_type.value,
            task_id=request_body.task_id,
            task_retry_eligible=task_retry_eligible,
            failure_category=category,
            user_id=current_user.id,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=ineligible_detail,
        )

    job = await schedule_retry(
        db,
        carrier_id=client.id,
        vehicle_id=request_body.vehicle_id,
        permit_type=request_body.permit_type,
        user_id=current_user.id,
        delay_minutes=request_body.delay_minutes,
        # Derived from the task's own (authoritative) failure summary, not
        # the client-supplied legacy hint fields — see the schema docstring.
        # `category` is always truthy here: is_retry_eligible_failure()
        # above already rejects a falsy category with a 422, so the
        # `or request_body.failure_category` fallback this used to have was
        # dead code.
        failure_category=category,
        failure_title=(failure or {}).get("title") or request_body.failure_title,
    )
    logger.info(
        "permit_retry_requested",
        client_id=client.id,
        vehicle_id=request_body.vehicle_id,
        permit_type=request_body.permit_type.value,
        task_id=request_body.task_id,
        job_id=job.id,
        user_id=current_user.id,
    )
    return job


@router.get(
    "/portal/runs",
    response_model=list[PermitRunRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="list_permit_runs",
    openapi_extra=agent_brief(
        "Lists permit orders (get_permit_document) running now. Check before ordering; empty does not mean the portal is idle (enrol, cancel and pay are not listed).",
        params={
            "vehicle_id": "Only runs for this vehicle; the carrier-wide list caps at 200, this one is complete."
        },
    ),
    tags=["agent:fleet"],
)
async def list_permit_runs(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle_id: int | None = None,
) -> Any:
    """Permits currently being fetched for this carrier's vehicles.

    The permit page renders one *Processing* card per row, which is the only
    way a request placed somewhere else — in chat, by a colleague, in another
    tab — becomes visible here. Worth reading before ordering a permit: a
    vehicle and portal listed here already has one being fetched, and asking
    again would be refused rather than starting a second run.

    Covers ``get_permit_document`` only. Enrolling a vehicle, cancelling a
    registration and paying a past-due fee also run in the background and are
    not listed here, so an empty result does not mean the portal is idle.

    Abandoned runs drop out on their own, so an empty list means nothing is
    running rather than that nothing was ever asked for. A carrier-wide list
    is capped at 200 — pass ``vehicle_id`` for a complete answer about one
    vehicle, which is never more than one run per portal.
    """
    from src.services.permit_run_service import active_permit_runs

    return await active_permit_runs(db, carrier_id=client.id, vehicle_id=vehicle_id)


@router.get(
    "/portal/retries",
    response_model=list[PermitRetryJobRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="list_permit_retries",
    openapi_extra=agent_brief(
        "Lists scheduled retries of failed permit requests that are pending, plus those dispatched in the last two hours. Withdraw one with cancel_permit_retry.",
        params={
            "vehicle_id": "Only retries for this vehicle; find it with list_vehicles."
        },
    ),
    tags=["agent:fleet"],
)
async def list_permit_retries(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle_id: int | None = None,
) -> Any:
    """Retries still pending, plus any dispatched in the last couple of hours.

    The web client polls this to learn the background task id of a retry that
    has started running, so it can deliver that run's outcome wherever the
    operator is in the app.
    """
    from src.services.permit_retry_service import list_active_retry_jobs

    return await list_active_retry_jobs(db, carrier_id=client.id, vehicle_id=vehicle_id)


@router.post(
    "/portal/retries/{job_id}/cancel",
    response_model=PermitRetryJobRead,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="cancel_permit_retry",
    openapi_extra=agent_action(
        "other",
        brief="Withdraws a pending scheduled retry so it won't run; one already running finishes. Charges nothing. Find ids with list_permit_retries.",
        params={"job_id": "Id of the scheduled retry, from list_permit_retries."},
    ),
    tags=["agent:fleet"],
)
async def cancel_permit_retry(
    job_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Withdraw a pending retry. A retry already running is left to finish."""
    from src.services.permit_retry_service import cancel_retry_job

    job = await db.get(PermitRetryJob, job_id)
    if not job or job.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Retry not found",
        )
    return await cancel_retry_job(db, job)


# ── Private helpers ────────────────────────────────────────────────────────────


async def _stored_portal_guid(
    db: AsyncSession,
    client_id: int,
    permit_type: PermitType,
    *,
    vehicle_id: int | None,
    vin: str,
) -> str:
    """Return the portal's own vehicle id from the last inventory sync, or "".

    Portals that select a vehicle by their own identifier (Kentucky) need a
    value the caller usually does not hold. The inventory sync already writes
    it to ``VehiclePermit.portal_vehicle_guid``, so it is read back here
    instead of sending the caller off to run a fresh scan.

    Matches on ``vehicle_id`` when the caller gave one, otherwise on the
    vehicle's VIN — both scoped to the carrier, so a VIN that repeats across
    tenants cannot select another carrier's permit. Newest sync wins when a
    vehicle somehow carries more than one permit for the portal.

    Blank ids are excluded alongside NULL. Nothing constrains the column to
    non-empty, and with ``LIMIT 1`` a blank row would otherwise outrank a
    sibling that holds the real id and be reported as "none on file".
    """
    from fleetmule_core.models.driver import Vehicle
    from fleetmule_core.models.permit import VehiclePermit

    from src.services.permit_vin_match import vin_matches

    stmt = (
        select(VehiclePermit.portal_vehicle_guid)
        .where(
            VehiclePermit.client_id == client_id,
            VehiclePermit.permit_type == permit_type,
            VehiclePermit.portal_vehicle_guid.is_not(None),
            VehiclePermit.portal_vehicle_guid != "",
        )
        .order_by(VehiclePermit.last_synced_at.desc().nullslast())
        .limit(1)
    )
    if vehicle_id is not None:
        stmt = stmt.where(VehiclePermit.vehicle_id == vehicle_id)
    else:
        stmt = stmt.where(
            VehiclePermit.vehicle_id.in_(
                select(Vehicle.id).where(
                    Vehicle.client_id == client_id,
                    vin_matches(Vehicle.vin, vin),
                )
            )
        )

    return (await db.scalar(stmt)) or ""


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


async def _load_config_and_credential(
    db: AsyncSession, client_id: int, permit_type: PermitType
):
    """Load the active CarrierPermitConfig and the credential to log in with.

    Raises HTTP 404/422 when config or credential is missing.
    """
    from src.services.permit_credential_service import resolve_permit_credential

    stmt = select(CarrierPermitConfig).where(
        CarrierPermitConfig.client_id == client_id,
        CarrierPermitConfig.permit_type == permit_type,
        CarrierPermitConfig.is_active == True,  # noqa: E712
    )
    result = await db.execute(stmt)
    config = result.scalars().first()
    if not config:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"No active permit config found for permit_type='{permit_type}'. "
                "Create one via POST /config first."
            ),
        )
    credential = await resolve_permit_credential(db, client_id, permit_type)
    if not credential:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "No portal login found for this permit. Add it under "
                "Settings → Credentials and select this portal on it."
            ),
        )
    return config, credential


def _instantiate_portal_client(permit_type: PermitType, credential, config):
    """Instantiate the correct portal client for the given permit type."""
    from fleetmule_core.integrations.permits.kentucky import KentuckyKYUClient

    if permit_type == PermitType.kentucky:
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

    if permit_type == PermitType.oregon:
        return OregonWMTClient(
            username=credential.username,
            password=credential.password,
            config_data=config.config_data or {},
        )
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"No HTTP portal client implemented for permit_type='{permit_type}'",
    )
