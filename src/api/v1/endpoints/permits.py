from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.document import EntityDocument
from fleetmule_core.models.irp_data import VehicleIrpData
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit
from sqlalchemy import func
from sqlmodel import select

from src.api.agent_action import agent_action
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    PermitDep,
    VehicleDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.permit import (
    PermitsSummary,
    VehicleIrpDataRead,
    VehicleIrpDataUpdate,
    VehiclePermitCreate,
    VehiclePermitRead,
    VehiclePermitUpdate,
)
from src.services.permit_document_service import filed_under_another_record
from src.services.permit_renewal_service import trigger_renewal

router = APIRouter()
logger = structlog.get_logger()


@router.get(
    "/",
    response_model=FleetPage[VehiclePermitRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="list_permits",
)
async def list_permits(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    status: PermitStatus | None = None,
    permit_type: PermitType | None = None,
) -> Any:
    """List all permits for this carrier with optional filters."""
    stmt = select(VehiclePermit).where(VehiclePermit.client_id == client.id)
    if status is not None:
        stmt = stmt.where(VehiclePermit.status == status)
    if permit_type is not None:
        stmt = stmt.where(VehiclePermit.permit_type == permit_type)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": VehiclePermit.created_at,
            "permit_type": VehiclePermit.permit_type,
            "status": VehiclePermit.status,
            "expires_at": VehiclePermit.expires_at,
        },
        default_column=VehiclePermit.created_at,
    )

    return await paginate(db, stmt)


@router.get(
    "/vehicles/{vehicle_id}",
    response_model=FleetPage[VehiclePermitRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="list_permits_by_vehicle",
)
async def list_permits_by_vehicle(
    vehicle_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
) -> Any:
    """List all permits for a specific vehicle belonging to this carrier."""
    stmt = (
        select(VehiclePermit)
        .where(VehiclePermit.client_id == client.id)
        .where(VehiclePermit.vehicle_id == vehicle_id)
    )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": VehiclePermit.created_at,
            "permit_type": VehiclePermit.permit_type,
            "status": VehiclePermit.status,
            "expires_at": VehiclePermit.expires_at,
        },
        default_column=VehiclePermit.created_at,
    )

    return await paginate(db, stmt)


@router.post(
    "/vehicles/{vehicle_id}",
    response_model=VehiclePermitRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="create_permit",
    openapi_extra=agent_action("other"),
)
async def create_permit(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_in: VehiclePermitCreate,
) -> Any:
    """Create a new permit for a specific vehicle.

    For a portal permit this also starts the acquisition, which enrols the
    vehicle with the state and charges the carrier's portal fee. Nothing
    de-duplicates it: calling this twice for one vehicle enrols and charges
    twice. Read ``list_permit_runs`` first, and prefer ``get_permit_document``
    when the vehicle is already on the portal — that one refuses a duplicate.
    """
    try:
        data = permit_in.model_dump()
        data["client_id"] = client.id
        # vehicle_id from path takes precedence
        data["vehicle_id"] = vehicle.id

        permit = VehiclePermit(**data)
        await permit.save(db)
        logger.info(
            "permit_created",
            permit_id=permit.id,
            client_id=client.id,
            vehicle_id=vehicle.id,
            permit_type=permit.permit_type,
            user_id=current_user.id,
        )

        # IRP permits use document extraction, not portal automation — skip auto-trigger
        if permit.permit_type != PermitType.irp:
            from src.workers.celery_app import app as celery_app

            permit.status = PermitStatus.triggered
            await permit.save(db)
            celery_app.send_task(
                "src.workers.tasks.permit_automation.run_permit_automation",
                args=[permit.id],
                queue="permits",
            )

        return permit
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "create_permit_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create permit",
        ) from exc


@router.patch(
    "/{permit_id}",
    response_model=VehiclePermitRead,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="update_permit",
    openapi_extra=agent_action("other"),
)
async def update_permit(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    permit_in: VehiclePermitUpdate,
    permit: PermitDep,
) -> Any:
    """Partially update a permit."""
    update_data = permit_in.model_dump(exclude_unset=True)

    for field, value in update_data.items():
        setattr(permit, field, value)

    await permit.save(db)
    logger.info(
        "permit_updated",
        permit_id=permit.id,
        client_id=permit.client_id,
        user_id=current_user.id,
    )
    return permit


@router.delete(
    "/{permit_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="delete_permit",
    openapi_extra=agent_action("delete_record"),
)
async def delete_permit(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    permit: PermitDep,
) -> None:
    """Delete our record of a permit. Does NOT cancel it on the state portal.

    Removes the bookkeeping row only — the state still holds the registration
    and the carrier still owes any tax on it. To actually end a permit with
    the state, use ``remove_vehicle_from_portal`` instead; reach for this one
    only to clean up a record that was created in error.

    The permit must belong to the requesting carrier — tenant isolation is
    enforced by PermitDep (raises 404 if not found or belongs to another
    carrier).
    """
    await permit.delete(db)
    logger.info(
        "permit_deleted",
        permit_id=permit.id,
        client_id=permit.client_id,
        user_id=current_user.id,
    )


@router.get(
    "/failed",
    response_model=FleetPage[VehiclePermitRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="list_failed_permits",
)
async def list_failed_permits(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
) -> Any:
    """List all failed permits for this carrier."""
    stmt = select(VehiclePermit).where(
        VehiclePermit.client_id == client.id,
        VehiclePermit.status == PermitStatus.failed,
    )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": VehiclePermit.created_at,
            "permit_type": VehiclePermit.permit_type,
            "status": VehiclePermit.status,
            "expires_at": VehiclePermit.expires_at,
        },
        default_column=VehiclePermit.created_at,
    )
    return await paginate(db, stmt)


@router.post(
    "/{permit_id}/retry",
    response_model=VehiclePermitRead,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="retry_permit",
    openapi_extra=agent_action("other"),
)
async def retry_permit(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    permit: PermitDep,
) -> Any:
    """Manually retry a failed permit by requesting it again.

    Re-runs the acquisition, which can enrol the vehicle with the state and
    charge the portal fee again. Nothing de-duplicates it, and a permit marked
    failed may still have reached the portal before it died — check
    ``list_permit_runs`` and the permit's own state before retrying.
    """
    if permit.status != PermitStatus.failed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only failed permits can be retried",
        )

    permit.status = PermitStatus.triggered
    permit.error_message = None
    await permit.save(db)

    from src.workers.celery_app import app as celery_app

    celery_app.send_task(
        "src.workers.tasks.permit_automation.run_permit_automation",
        args=[permit.id],
    )

    logger.info(
        "permit_retry_dispatched",
        permit_id=permit.id,
        client_id=permit.client_id,
        user_id=current_user.id,
    )
    return permit


@router.get(
    "/upcoming-renewals",
    response_model=list[VehiclePermitRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="list_upcoming_renewals",
)
async def list_upcoming_renewals(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    days_ahead: int = 30,
) -> Any:
    """List permits due for renewal within the next N days for this carrier."""
    now = datetime.now(UTC)
    cutoff = now + timedelta(days=days_ahead)

    stmt = (
        select(VehiclePermit)
        .where(
            VehiclePermit.client_id == client.id,
            VehiclePermit.renewal_due_at.is_not(None),
            VehiclePermit.renewal_due_at <= cutoff,
            VehiclePermit.renewal_due_at >= now,
            VehiclePermit.status == PermitStatus.completed,
        )
        .order_by(VehiclePermit.renewal_due_at.asc())
    )

    result = await db.execute(stmt)
    return list(result.scalars().all())


@router.post(
    "/{permit_id}/renew",
    response_model=VehiclePermitRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="renew_permit",
    openapi_extra=agent_action("other"),
)
async def renew_permit(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    permit: PermitDep,
) -> Any:
    """Manually trigger renewal for a permit.

    The source permit must have status completed or expired.  Creates a new
    permit record with status=triggered and starts the acquisition again.
    Returns HTTP 202 with the new permit record.
    """
    if permit.status not in (PermitStatus.completed, PermitStatus.expired):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only completed or expired permits can be renewed",
        )

    new_permit = await trigger_renewal(db, permit)

    logger.info(
        "permit_manual_renewal_triggered",
        new_permit_id=new_permit.id,
        original_permit_id=permit.id,
        client_id=permit.client_id,
        user_id=current_user.id,
    )
    return new_permit


@router.get(
    "/summary",
    response_model=PermitsSummary,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_permits_summary",
)
async def get_permits_summary(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get permit counts grouped by status for this carrier."""
    stmt = (
        select(
            VehiclePermit.status,
            func.count(VehiclePermit.id),
        )
        .where(
            VehiclePermit.client_id == client.id,
        )
        .group_by(VehiclePermit.status)
    )

    result = await db.execute(stmt)
    counts: dict[str, int] = {}
    for row in result:
        key = str(row[0]) if row[0] is not None else ""
        counts[key] = row[1]

    return PermitsSummary(
        pending=counts.get(PermitStatus.pending, 0),
        triggered=counts.get(PermitStatus.triggered, 0),
        in_progress=counts.get(PermitStatus.in_progress, 0),
        completed=counts.get(PermitStatus.completed, 0),
        failed=counts.get(PermitStatus.failed, 0),
        expired=counts.get(PermitStatus.expired, 0),
        synced=counts.get(PermitStatus.synced, 0),
        cancelled=counts.get(PermitStatus.cancelled, 0),
    )


# ── IRP Data endpoints ─────────────────────────────────────────────────────────


@router.get(
    "/vehicles/{vehicle_id}/irp",
    response_model=VehicleIrpDataRead,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
    operation_id="get_vehicle_irp_data",
)
async def get_vehicle_irp_data(
    vehicle_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get the extracted IRP registration data for a specific vehicle."""
    stmt = (
        select(VehicleIrpData)
        .where(VehicleIrpData.client_id == client.id)
        .where(VehicleIrpData.vehicle_id == vehicle_id)
    )
    result = await db.execute(stmt)
    irp_data = result.scalars().first()

    if irp_data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No IRP data found for this vehicle",
        )

    return irp_data


@router.patch(
    "/vehicles/{vehicle_id}/irp",
    response_model=VehicleIrpDataRead,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="update_vehicle_irp_data",
    openapi_extra=agent_action("other"),
)
async def update_vehicle_irp_data(
    vehicle_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    irp_in: VehicleIrpDataUpdate,
) -> Any:
    """Manually correct extracted IRP registration data for a vehicle."""
    stmt = (
        select(VehicleIrpData)
        .where(VehicleIrpData.client_id == client.id)
        .where(VehicleIrpData.vehicle_id == vehicle_id)
    )
    result = await db.execute(stmt)
    irp_data = result.scalars().first()

    if irp_data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No IRP data found for this vehicle",
        )

    update_data = irp_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(irp_data, field, value)

    await irp_data.save(db)
    logger.info(
        "irp_data_updated",
        vehicle_id=vehicle_id,
        client_id=client.id,
        user_id=current_user.id,
        fields_updated=list(update_data.keys()),
    )
    return irp_data


@router.post(
    "/vehicles/{vehicle_id}/irp/extract",
    response_model=VehicleIrpDataRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
    operation_id="trigger_irp_extraction",
    openapi_extra=agent_action("spend_credits"),
)
async def trigger_irp_extraction(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    document_id: int | None = None,
) -> Any:
    """Trigger re-extraction of IRP data from an existing document.

    Starts a background job that loads the document, calls the AI
    extraction service, and persists the result.  Returns the current
    IRP data record (or a stub if none exists yet) while that job runs.
    """
    if document_id is not None:
        document = await EntityDocument.find(db, document_id)
        if document is None or document.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
            )
        if filed_under_another_record(document, vehicle_id=vehicle.id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Document {document_id} is filed under another record, not "
                    "this vehicle. Pass a document filed under this vehicle."
                ),
            )

    # Retrieve or create the IRP data record
    stmt = (
        select(VehicleIrpData)
        .where(VehicleIrpData.client_id == client.id)
        .where(VehicleIrpData.vehicle_id == vehicle.id)
    )
    result = await db.execute(stmt)
    irp_data = result.scalars().first()

    if document_id is None and (irp_data is None or irp_data.document_id is None):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No document is linked to this vehicle's IRP data. Pass document_id, "
                "uploading the IRP document first if it is not on file."
            ),
        )

    if irp_data is None:
        irp_data = VehicleIrpData(
            client_id=client.id,
            vehicle_id=vehicle.id,
            document_id=document_id,
        )
        await irp_data.save(db)
    elif document_id is not None:
        irp_data.document_id = document_id
        await irp_data.save(db)

    # Dispatch the Celery extraction task
    from src.workers.celery_app import app as celery_app

    celery_app.send_task(
        "src.workers.tasks.irp_extraction.run_irp_extraction",
        args=[irp_data.document_id, vehicle.id, client.id],
        queue="permits",
    )

    logger.info(
        "irp_extraction_dispatched",
        vehicle_id=vehicle.id,
        client_id=client.id,
        document_id=irp_data.document_id,
        user_id=current_user.id,
    )
    return irp_data
