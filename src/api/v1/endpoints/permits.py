from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit
from sqlalchemy import func
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    PermitDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.permit import (
    PermitsSummary,
    VehiclePermitCreate,
    VehiclePermitRead,
    VehiclePermitUpdate,
)

router = APIRouter()
logger = structlog.get_logger()


@router.get(
    "/",
    response_model=FleetPage[VehiclePermitRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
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
)
async def create_permit(
    vehicle_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_in: VehiclePermitCreate,
) -> Any:
    """Create a new permit for a specific vehicle."""
    data = permit_in.model_dump()
    data["client_id"] = client.id
    # vehicle_id from path takes precedence
    data["vehicle_id"] = vehicle_id

    permit = VehiclePermit(**data)
    await permit.save(db)
    logger.info(
        "permit_created",
        permit_id=permit.id,
        client_id=client.id,
        vehicle_id=vehicle_id,
        permit_type=permit.permit_type,
        user_id=current_user.id,
    )
    return permit


@router.patch(
    "/{permit_id}",
    response_model=VehiclePermitRead,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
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


@router.get(
    "/failed",
    response_model=FleetPage[VehiclePermitRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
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
)
async def retry_permit(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    permit: PermitDep,
) -> Any:
    """Manually retry a failed permit by re-dispatching the automation task."""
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
    "/summary",
    response_model=PermitsSummary,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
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
    )
