from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, status
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    require_permission,
)
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.rbac import PERMISSIONS
from src.schemas.driver import DriverCreate, DriverRead, DriverUpdate
from src.services.compliance_service import generate_client_alerts

logger = structlog.get_logger()

router = APIRouter()


@router.get("/", response_model=list[DriverRead])
async def list_drivers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    search: str | None = None,
    lifecycle_stage: LifecycleStage | None = None,
) -> Any:
    """List non-archived drivers for this client."""
    stmt = (
        select(Driver)
        .where(Driver.client_id == client.id)
        .where(Driver.archived_at.is_(None))
    )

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

    if search:
        pattern = f"%{search}%"
        stmt = stmt.where(
            or_(
                Driver.first_name.ilike(pattern),
                Driver.last_name.ilike(pattern),
            )
        )

    result = await db.execute(stmt)
    return result.scalars().all()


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
        logger.warning("compliance_auto_scan_failed", client_id=client.id, exc_info=True)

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
        "license_expiry", "license_number", "license_state", "license_class",
        "status", "drug_test_status",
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
