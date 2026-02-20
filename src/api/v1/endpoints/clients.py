from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    get_admin_user,
    require_permission,
)
from src.db.models.client import Client, UserClientMembership
from src.db.models.rbac import PERMISSIONS
from src.schemas.client import ClientCreate, ClientRead, ClientUpdate

router = APIRouter()


@router.get("/", response_model=list[ClientRead])
async def list_clients(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    search: Optional[str] = None,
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

    result = await db.execute(stmt)
    return result.scalars().all()


@router.post(
    "/",
    response_model=ClientRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.CLIENTS_CREATE))],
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

    return client


@router.get("/{client_id}", response_model=ClientRead)
async def get_client(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get client detail.  Verify access (membership or admin)."""
    return client


@router.patch(
    "/{client_id}",
    response_model=ClientRead,
    dependencies=[Depends(require_permission(PERMISSIONS.CLIENTS_EDIT))],
)
async def update_client(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_in: ClientUpdate,
    client: ClientDep,
) -> Any:
    """Update a client."""
    update_data = client_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(client, field, value)

    await client.save(db)
    return client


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
