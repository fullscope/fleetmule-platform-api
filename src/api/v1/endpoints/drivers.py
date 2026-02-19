from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, status
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    CurrentUser,
    require_permission,
)
from src.db.models.client import Client, UserClientMembership
from src.db.models.driver import Driver
from src.db.models.rbac import PERMISSIONS
from src.schemas.driver import DriverCreate, DriverRead, DriverUpdate

router = APIRouter()


async def _verify_client_access(db: AsyncSessionDep, user: Any, client_id: int) -> None:
    """Ensure the user has access to the given client (membership or admin)."""
    client = await Client.find(db, client_id)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Client not found"
        )

    if user.is_admin:
        return

    result = await db.execute(
        select(UserClientMembership).where(
            UserClientMembership.user_id == str(user.id),
            UserClientMembership.client_id == client_id,
        )
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this client",
        )


@router.get("/", response_model=list[DriverRead])
async def list_drivers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_id: int,
    search: Optional[str] = None,
) -> Any:
    """List non-archived drivers for this client."""
    await _verify_client_access(db, current_user, client_id)

    stmt = select(Driver).where(
        Driver.client_id == client_id,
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
    dependencies=[require_permission(PERMISSIONS.DRIVERS_CREATE)],
)
async def create_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_id: int,
    driver_in: DriverCreate,
) -> Any:
    """Create a new driver under this client."""
    await _verify_client_access(db, current_user, client_id)

    driver = Driver(client_id=client_id, **driver_in.model_dump())
    await driver.save(db)
    return driver


@router.get("/{driver_id}", response_model=DriverRead)
async def get_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_id: int,
    driver_id: int,
) -> Any:
    """Get driver detail."""
    await _verify_client_access(db, current_user, client_id)

    driver = await Driver.find(db, driver_id)
    if driver is None or driver.client_id != client_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Driver not found"
        )
    return driver


@router.patch(
    "/{driver_id}",
    response_model=DriverRead,
    dependencies=[require_permission(PERMISSIONS.DRIVERS_EDIT)],
)
async def update_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_id: int,
    driver_id: int,
    driver_in: DriverUpdate,
) -> Any:
    """Update a driver."""
    await _verify_client_access(db, current_user, client_id)

    driver = await Driver.find(db, driver_id)
    if driver is None or driver.client_id != client_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Driver not found"
        )

    update_data = driver_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(driver, field, value)

    await driver.save(db)
    return driver


@router.delete(
    "/{driver_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[require_permission(PERMISSIONS.DRIVERS_DELETE)],
)
async def archive_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_id: int,
    driver_id: int,
) -> None:
    """
    Soft-delete: sets ``archived_at = utcnow()``.
    Does NOT hard-delete the row.
    """
    await _verify_client_access(db, current_user, client_id)

    driver = await Driver.find(db, driver_id)
    if driver is None or driver.client_id != client_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Driver not found"
        )

    driver.archived_at = datetime.now(timezone.utc)
    await driver.save(db)
