from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.services import driver_service, fleet_service

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    get_uc_dispatcher,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.driver import (
    CDLScanResult,
    DriverCreate,
    DriverListItem,
    DriverRead,
    DriverTerminateRequest,
    DriverUpdate,
)
from src.schemas.vehicle import VehicleAssignmentRead
from src.utils.recruiter import resolve_recruiter_assignment

logger = structlog.get_logger()

router = APIRouter()

MAX_CDL_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.get("/", response_model=FleetPage[DriverListItem])
async def list_drivers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    search: str | None = Query(None, max_length=200),
    lifecycle_stage: str | None = None,
    driver_status: str | None = None,
    include_archived: bool = False,
    archived_only: bool = False,
    driver_type: str | None = None,
    recruiter_user_id: int | None = None,
) -> Any:
    """List drivers for this client with pagination and sorting.

    By default only non-archived drivers are returned.
    Pass ``archived_only=true`` to return only archived drivers, or
    ``include_archived=true`` to return all drivers regardless of archive status.
    Pass ``recruiter_user_id`` to filter to drivers assigned to that recruiter.
    """
    from fleetmule_core.models.driver import Driver, DriverStatus, LifecycleStage

    stage_enum = LifecycleStage(lifecycle_stage) if lifecycle_stage else None
    status_enum = DriverStatus(driver_status) if driver_status else None

    stmt = await driver_service.list_for_client(
        db,
        client_id=client.id,
        search=search,
        lifecycle_stage=stage_enum,
        driver_status=status_enum,
        include_archived=include_archived,
        archived_only=archived_only,
        driver_type=driver_type,
        recruiter_user_id=recruiter_user_id,
    )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Driver.created_at,
            "first_name": Driver.first_name,
            "last_name": Driver.last_name,
            "lifecycle_stage": Driver.lifecycle_stage,
        },
        default_column=Driver.created_at,
    )

    async def transform(items: list) -> list:
        driver_dicts = [d.model_dump() for d in items]
        enriched = await fleet_service.enrich_drivers_with_vehicle(db, driver_dicts)
        return [DriverListItem.model_validate(d) for d in enriched]

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/",
    response_model=DriverRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("drivers.create"))],
)
async def create_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver_in: DriverCreate,
    client: ClientDep,
) -> Any:
    """Create a new driver under this client."""
    data = driver_in.model_dump()
    await resolve_recruiter_assignment(db, client.id, data)
    return await driver_service.create_driver(
        db,
        actor=current_user,
        client_id=client.id,
        data=data,
    )


@router.get("/{driver_id}", response_model=DriverRead)
async def get_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> Any:
    """Get driver detail."""
    vehicle_id, unit_number = await fleet_service.get_driver_current_vehicle(
        db, driver.id
    )
    response_data = driver.model_dump()
    response_data["current_vehicle_id"] = vehicle_id
    response_data["current_vehicle_unit_number"] = unit_number
    return DriverRead.model_validate(response_data)


@router.get(
    "/{driver_id}/vehicle-assignments",
    response_model=list[VehicleAssignmentRead],
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def list_driver_vehicle_assignments(
    driver: DriverDep,
    client: ClientDep,
    db: AsyncSessionDep,
) -> Any:
    """List all vehicle assignments for a driver."""
    rows = await fleet_service.list_driver_assignments(db, driver.id, client.id)
    return [VehicleAssignmentRead.model_validate(r) for r in rows]


@router.patch(
    "/{driver_id}",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("drivers.edit"))],
)
async def update_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver_in: DriverUpdate,
    driver: DriverDep,
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Update a driver."""
    from fleetmule_core.services.driver_service import CDL_FIELDS, COMPLIANCE_FIELDS

    from src.services.unifiedchat_service.driver_contact_sync import (
        driver_contact_fields_changed,
        sync_driver_to_contact,
    )
    from src.workers.tasks.driver_post_save import (
        relink_fmcsa_inspections,
        run_compliance_scan,
    )

    data = driver_in.model_dump(exclude_unset=True)
    await resolve_recruiter_assignment(db, driver.client_id, data)

    if "is_reviewed" in data:
        if data["is_reviewed"]:
            data["reviewed_at"] = datetime.now(UTC)
            data["reviewed_by"] = current_user.email
        else:
            data["reviewed_at"] = None
            data["reviewed_by"] = None

    compliance_changed = bool(COMPLIANCE_FIELDS & data.keys())
    cdl_changed = bool(CDL_FIELDS & data.keys())

    result = await driver_service.update_driver(
        db,
        actor=current_user,
        driver=driver,
        data=data,
        defer_side_effects=True,
    )

    # Dispatch heavy post-save work to Celery background tasks.
    # Wrapped in try/except so a Redis outage doesn't turn a successful
    # driver save into a 500 — the scheduled compliance beat task will
    # catch up on the next run.
    try:
        if compliance_changed:
            run_compliance_scan.delay(driver.client_id)
        if cdl_changed:
            relink_fmcsa_inspections.delay(driver.client_id)
    except Exception:
        logger.warning(
            "driver_post_save_dispatch_failed",
            driver_id=driver.id,
            client_id=driver.client_id,
            exc_info=True,
        )

    # Mirror name/email/phone edits into the linked UnifiedChat contact so
    # the inbox stays in sync. Failures here must not break the driver save.
    if driver_contact_fields_changed(data.keys()):
        try:
            await sync_driver_to_contact(db, driver=result, dispatcher=dispatcher)
        except Exception:
            logger.warning(
                "driver_contact_sync_failed",
                driver_id=driver.id,
                client_id=driver.client_id,
                exc_info=True,
            )

    return result


@router.post(
    "/{driver_id}/archive",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("drivers.delete"))],
)
async def archive_driver_post(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> None:
    """Soft-delete via POST: sets ``archived_at = utcnow()``."""
    await driver_service.archive_driver(db, actor=current_user, driver=driver)


@router.delete(
    "/{driver_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("drivers.delete"))],
)
async def archive_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> None:
    """Soft-delete via DELETE: sets ``archived_at = utcnow()``."""
    await driver_service.archive_driver(db, actor=current_user, driver=driver)


@router.post(
    "/{driver_id}/restore",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("drivers.delete"))],
)
async def restore_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
) -> Any:
    """Restore an archived driver by clearing ``archived_at`` and ``archived_reason``."""
    try:
        driver = await driver_service.find_by_id_for_client(db, driver_id, client.id)
        return await driver_service.restore_driver(
            db, actor=current_user, driver=driver
        )
    except DomainNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@router.post(
    "/{driver_id}/terminate",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("drivers.edit"))],
)
async def terminate_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver: DriverDep,
    terminate_in: DriverTerminateRequest,
) -> Any:
    """Terminate a driver: update status/lifecycle, end active vehicle assignments,
    optionally send insurance emails, and log activity."""
    try:
        return await driver_service.terminate_driver(
            db,
            actor=current_user,
            client_id=client.id,
            driver=driver,
            termination_date=terminate_in.termination_date,
            reason=terminate_in.reason,
            send_insurance_email=terminate_in.send_insurance_email,
        )
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@router.post(
    "/scan-cdl",
    response_model=CDLScanResult,
    dependencies=[Depends(require_carrier_permission("drivers.create"))],
)
async def scan_cdl(
    current_user: CurrentUser,
    client: ClientDep,
    front: UploadFile = File(..., description="Front of CDL image"),
    back: UploadFile | None = File(None, description="Back of CDL image (optional)"),
) -> Any:
    """Scan CDL front (and optional back) to extract driver data. No DB writes."""
    from fleetmule_core.services.docs.documents import (
        detect_document_type,
        extract_cdl_data,
        preprocess_image,
    )

    front_bytes = await front.read()
    if len(front_bytes) > MAX_CDL_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")
    if not front_bytes:
        raise HTTPException(status_code=400, detail="Front image file is empty")

    processed_front = preprocess_image(front_bytes)

    # Detect document type and collect quality issues
    doc_validation = await detect_document_type(processed_front)
    quality_issues = list(doc_validation.quality_issues)

    # Extract CDL data from front
    cdl_data = await extract_cdl_data(processed_front)

    # If back is provided, extract and merge supplemental data
    if back:
        back_bytes = await back.read()
        if len(back_bytes) > MAX_CDL_FILE_SIZE:
            raise HTTPException(status_code=413, detail="File too large (max 10 MB)")
        if back_bytes:
            processed_back = preprocess_image(back_bytes)
            back_validation = await detect_document_type(processed_back)
            quality_issues.extend(back_validation.quality_issues)

            try:
                back_data = await extract_cdl_data(processed_back)
                # Merge: back supplements front (endorsements etc.)
                if back_data.endorsements:
                    all_e = set(cdl_data.endorsements) | set(back_data.endorsements)
                    cdl_data.endorsements = sorted(all_e)
                # Fill in any missing fields from back
                supplement_fields = (
                    "first_name",
                    "middle_name",
                    "last_name",
                    "date_of_birth",
                    "license_number",
                    "state",
                    "expiration_date",
                    "cdl_class",
                )
                for field in supplement_fields:
                    if not getattr(cdl_data, field) and getattr(back_data, field):
                        setattr(cdl_data, field, getattr(back_data, field))
            except Exception:
                logger.warning("cdl_back_extraction_failed", exc_info=True)

    exp = cdl_data.expiration_date
    return CDLScanResult(
        first_name=cdl_data.first_name,
        middle_name=cdl_data.middle_name,
        last_name=cdl_data.last_name,
        date_of_birth=(str(cdl_data.date_of_birth) if cdl_data.date_of_birth else None),
        license_number=cdl_data.license_number,
        license_state=cdl_data.state,
        license_class=cdl_data.cdl_class,
        license_expiry=str(exp) if exp else None,
        endorsements=cdl_data.endorsements,
        confidence_score=cdl_data.confidence_score,
        document_type=doc_validation.document_type,
        quality_issues=quality_issues,
        is_limited_term=cdl_data.is_limited_term,
    )
