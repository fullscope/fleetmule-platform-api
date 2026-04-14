from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.models.client import Activity
from fleetmule_core.models.driver import (
    AssignmentStatus,
    Driver,
    DriverStatus,
    LifecycleStage,
    VehicleAssignment,
)
from fleetmule_core.models.insurance_contact import InsuranceContact
from sqlalchemy import func
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    require_permission,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.schemas.driver import (
    CDLScanResult,
    DriverCreate,
    DriverRead,
    DriverTerminateRequest,
    DriverUpdate,
)
from src.services.compliance_service import generate_client_alerts

logger = structlog.get_logger()

router = APIRouter()


@router.get("/", response_model=FleetPage[DriverRead])
async def list_drivers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    search: str | None = None,
    lifecycle_stage: LifecycleStage | None = None,
    driver_status: DriverStatus | None = None,
    include_archived: bool = False,
    archived_only: bool = False,
    driver_type: str | None = None,
) -> Any:
    """List drivers for this client with pagination and sorting.

    By default only non-archived drivers are returned.
    Pass ``archived_only=true`` to return only archived drivers, or
    ``include_archived=true`` to return all drivers regardless of archive status.
    """
    stmt = select(Driver).where(Driver.client_id == client.id)

    if archived_only:
        stmt = stmt.where(Driver.archived_at.is_not(None))
    elif not include_archived:
        stmt = stmt.where(Driver.archived_at.is_(None))

    if lifecycle_stage:
        stmt = stmt.where(Driver.lifecycle_stage == lifecycle_stage)
    else:
        # Default filter: only show "hired" drivers, not "leads"
        stmt = stmt.where(
            Driver.lifecycle_stage.in_(
                [
                    LifecycleStage.active,
                    LifecycleStage.inactive,
                    LifecycleStage.terminated,
                ]
            )
        )

    if driver_status:
        stmt = stmt.where(Driver.status == driver_status)

    if search:
        pattern = f"%{search}%"
        full_name = func.concat(Driver.first_name, " ", Driver.last_name)
        stmt = stmt.where(
            or_(
                Driver.first_name.ilike(pattern),
                Driver.last_name.ilike(pattern),
                full_name.ilike(pattern),
            )
        )

    if driver_type:
        stmt = stmt.where(Driver.driver_type == driver_type)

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

    return await paginate(db, stmt)


@router.post(
    "/",
    response_model=DriverRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.DRIVERS_CREATE))],
)
async def create_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver_in: DriverCreate,
    client: ClientDep,
) -> Any:
    """Create a new driver under this client."""
    driver = Driver(client_id=client.id, **driver_in.model_dump())
    await driver.save(db)

    # Auto-trigger compliance scan (fire-and-forget)
    try:
        await generate_client_alerts(client.id, db)
    except Exception:
        logger.warning(
            "compliance_auto_scan_failed", client_id=client.id, exc_info=True
        )

    return driver


@router.get("/{driver_id}", response_model=DriverRead)
async def get_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> Any:
    """Get driver detail."""
    return driver


@router.patch(
    "/{driver_id}",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.DRIVERS_EDIT))],
)
async def update_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver_in: DriverUpdate,
    driver: DriverDep,
) -> Any:
    """Update a driver."""
    update_data = driver_in.model_dump(exclude_unset=True)

    # Track if compliance-relevant fields changed
    compliance_fields = {
        "license_expiry",
        "license_number",
        "license_state",
        "license_class",
        "status",
        "drug_test_status",
    }
    compliance_changed = bool(compliance_fields & update_data.keys())

    for field, value in update_data.items():
        setattr(driver, field, value)

    await driver.save(db)

    # Auto-trigger compliance scan if relevant fields changed
    if compliance_changed:
        try:
            await generate_client_alerts(driver.client_id, db)
        except Exception:
            logger.warning(
                "compliance_auto_scan_failed",
                client_id=driver.client_id,
                exc_info=True,
            )

    # Re-link inspections if CDL fields changed
    cdl_fields = {"license_number", "license_state"}
    if cdl_fields & set(update_data.keys()):
        from src.services.inspection_linking_service import link_inspections_for_client

        try:
            await link_inspections_for_client(client_id=driver.client_id, db=db)
        except Exception as exc:
            logger.warning("inspection_relink_on_cdl_change_failed", error=str(exc))

    return driver


@router.post(
    "/{driver_id}/archive",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_permission(PERMISSIONS.DRIVERS_DELETE))],
)
async def archive_driver_post(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> None:
    """
    Soft-delete via POST: sets ``archived_at = utcnow()``.
    """
    driver.archived_at = datetime.now(UTC)
    await driver.save(db)


@router.delete(
    "/{driver_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_permission(PERMISSIONS.DRIVERS_DELETE))],
)
async def archive_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> None:
    """
    Soft-delete via DELETE: sets ``archived_at = utcnow()``.
    """
    driver.archived_at = datetime.now(UTC)
    await driver.save(db)


@router.post(
    "/{driver_id}/restore",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.DRIVERS_DELETE))],
)
async def restore_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
) -> Any:
    """Restore an archived driver by clearing ``archived_at`` and ``archived_reason``."""
    driver = await Driver.find(db, driver_id)
    if driver is None or driver.client_id != client.id:
        raise HTTPException(status_code=404, detail="Driver not found")

    if driver.archived_at is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Driver is not archived",
        )

    driver.archived_at = None
    driver.archived_reason = None
    await driver.save(db)
    return driver


@router.post(
    "/{driver_id}/terminate",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.DRIVERS_EDIT))],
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
    if driver.status == DriverStatus.terminated:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Driver is already terminated",
        )

    # Update driver status and lifecycle
    driver.status = DriverStatus.terminated
    driver.lifecycle_stage = LifecycleStage.terminated
    await driver.save(db)

    # End all active vehicle assignments for this driver
    assignments_stmt = select(VehicleAssignment).where(
        VehicleAssignment.driver_id == driver.id,
        VehicleAssignment.status == AssignmentStatus.active,
    )
    assignments_result = await db.execute(assignments_stmt)
    active_assignments = assignments_result.scalars().all()

    termination_datetime = datetime.combine(
        terminate_in.termination_date, datetime.min.time()
    ).replace(tzinfo=UTC)

    for assignment in active_assignments:
        assignment.status = AssignmentStatus.ended
        assignment.end_date = termination_datetime
        assignment.ended_by_user_id = current_user.id
        await assignment.save(db)

    # Send insurance emails if requested
    if terminate_in.send_insurance_email:
        from fleetmule_core.integrations.email import get_email_service

        email_service = get_email_service()
        contacts_stmt = select(InsuranceContact).where(
            InsuranceContact.client_id == client.id
        )
        contacts_result = await db.execute(contacts_stmt)
        insurance_contacts = contacts_result.scalars().all()

        driver_full_name = f"{driver.first_name} {driver.last_name}"
        for contact in insurance_contacts:
            try:
                email_service.send_driver_termination_notice(
                    to_email=contact.agent_email,
                    company_name=client.name,
                    usdot_number=client.usdot_number,
                    driver_full_name=driver_full_name,
                    cdl_number=driver.license_number,
                    cdl_state=driver.license_state,
                    termination_date=terminate_in.termination_date,
                    reason=terminate_in.reason,
                )
            except Exception:
                logger.error(
                    "termination_email_failed",
                    driver_id=driver.id,
                    contact_email=contact.agent_email,
                    exc_info=True,
                )

    # Log activity
    driver_full_name = f"{driver.first_name} {driver.last_name}"
    activity = Activity(
        client_id=client.id,
        type="driver_terminated",
        text=f"Driver {driver_full_name} terminated",
        entity_type="driver",
        entity_id=driver.id,
        entity_name=driver_full_name,
        actor_id=str(current_user.id),
        actor_name=f"{current_user.first_name} {current_user.last_name}",
        metadata_={
            "termination_date": str(terminate_in.termination_date),
            "reason": terminate_in.reason,
            "assignments_ended": len(active_assignments),
        },
    )
    await activity.save(db)

    return driver


@router.post(
    "/scan-cdl",
    response_model=CDLScanResult,
    dependencies=[Depends(require_permission(PERMISSIONS.DRIVERS_CREATE))],
)
async def scan_cdl(
    current_user: CurrentUser,
    client: ClientDep,
    front: UploadFile = File(..., description="Front of CDL image"),
    back: UploadFile | None = File(None, description="Back of CDL image (optional)"),
) -> Any:
    """Scan CDL front (and optional back) to extract driver data. No DB writes."""
    from src.services.document_processor import (
        detect_document_type,
        extract_cdl_data,
        preprocess_image,
    )

    front_bytes = await front.read()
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
