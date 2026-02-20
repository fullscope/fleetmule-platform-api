from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    require_permission,
)
from src.db.models.client import Client
from src.db.models.driver import Driver
from src.db.models.rbac import PERMISSIONS
from src.schemas.driver import DriverCreate, DriverRead, DriverUpdate

router = APIRouter()


@router.get("/", response_model=list[DriverRead])
async def list_drivers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    search: Optional[str] = None,
) -> Any:
    """List non-archived drivers for this client."""
    stmt = select(Driver).where(
        Driver.client_id == client.id,
        Driver.archived_at.is_(None),  # type: ignore[union-attr]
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
    for field, value in update_data.items():
        setattr(driver, field, value)

    await driver.save(db)
    return driver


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
    Soft-delete: sets ``archived_at = utcnow()``.
    Does NOT hard-delete the row.
    """
    driver.archived_at = datetime.now(timezone.utc)
    await driver.save(db)
