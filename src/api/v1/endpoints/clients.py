from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    get_admin_user,
    require_permission,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.db.models.client import Client, UserClientMembership
from src.db.models.driver import Driver, LifecycleStage, Vehicle, VehicleStatus
from src.db.models.rbac import PERMISSIONS
from src.schemas.client import ClientCreate, ClientRead, ClientUpdate

router = APIRouter()


async def _build_client_read(db: "AsyncSessionDep", client: Client) -> ClientRead:
    """Build a ClientRead with computed active driver/vehicle counts."""
    driver_count_stmt = (
        select(func.count())
        .select_from(Driver)
        .where(
            Driver.client_id == client.id,
            Driver.lifecycle_stage == LifecycleStage.active,
            Driver.archived_at.is_(None),
        )
    )
    vehicle_count_stmt = (
        select(func.count())
        .select_from(Vehicle)
        .where(
            Vehicle.client_id == client.id,
            Vehicle.status == VehicleStatus.active,
            Vehicle.archived_at.is_(None),
        )
    )

    active_drivers = (await db.execute(driver_count_stmt)).scalar_one()
    active_vehicles = (await db.execute(vehicle_count_stmt)).scalar_one()

    return ClientRead(
        **client.model_dump(),
        active_driver_count=active_drivers,
        active_vehicle_count=active_vehicles,
    )


@router.get("/", response_model=FleetPage[ClientRead])
async def list_clients(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    sort: SortParams = Depends(),
    search: str | None = None,
) -> Any:
    """
    List clients.  Admins see all; others see only clients with a membership row.
    """
    if current_user.is_admin:
        stmt = select(Client)
    else:
        stmt = (
            select(Client)
            .join(
                UserClientMembership,
                UserClientMembership.client_id == Client.id,
            )
            .where(UserClientMembership.user_id == current_user.id)
        )

    if search:
        stmt = stmt.where(
            or_(
                Client.name.ilike(f"%{search}%"),
                Client.usdot_number.ilike(f"%{search}%"),
            )
        )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Client.created_at,
            "name": Client.name,
        },
        default_column=Client.created_at,
    )

    async def transform(items: list) -> list:
        return [await _build_client_read(db, c) for c in items]

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/",
    response_model=ClientRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(get_admin_user)],
)
async def create_client(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_in: ClientCreate,
) -> Any:
    """Create a new client and auto-create membership for the creating user."""
    client = Client(**client_in.model_dump())
    await client.save(db)

    # Auto-create membership for the creator
    membership = UserClientMembership(
        user_id=current_user.id,
        client_id=client.id,
        access_scope="full",
    )
    await membership.save(db)

    return await _build_client_read(db, client)


@router.get("/{client_id}", response_model=ClientRead)
async def get_client(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get client detail.  Verify access (membership or admin)."""
    return await _build_client_read(db, client)


@router.patch(
    "/{client_id}",
    response_model=ClientRead,
    dependencies=[Depends(require_permission(PERMISSIONS.CLIENTS_EDIT))],
)
async def update_client(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_update: ClientUpdate,
    client: ClientDep,
) -> Any:
    """Update a client."""
    update_data = client_update.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(client, field, value)

    await client.save(db)
    return await _build_client_read(db, client)


@router.delete(
    "/{client_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(get_admin_user)],
)
async def delete_client(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_id: int,
) -> None:
    """Delete a client (admin only)."""
    client = await Client.find(db, client_id)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Client not found"
        )
    await client.delete(db)
