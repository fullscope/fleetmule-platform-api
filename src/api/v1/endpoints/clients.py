from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.models.client import Client, UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage, Vehicle, VehicleStatus
from sqlalchemy import func
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    get_admin_user,
    require_permission,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.schemas.client import (
    ClientCreate,
    ClientRead,
    ClientSettingsRead,
    ClientSettingsUpdate,
    ClientUpdate,
    RequiredDocumentsSettings,
    TelegramBotSettings,
)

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

    # Seed system automations for the new client
    from fleetmule_core.services.compliance_service import (
        ensure_compliance_scan_task,
        ensure_fmcsa_auto_sync_task,
    )

    await ensure_compliance_scan_task(db, client.id)
    await ensure_fmcsa_auto_sync_task(db, client.id)
    await db.commit()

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

    # Ensure system automations exist for this client (idempotent)
    from fleetmule_core.services.compliance_service import (
        ensure_compliance_scan_task,
        ensure_fmcsa_auto_sync_task,
    )

    await ensure_compliance_scan_task(db, client.id)
    await ensure_fmcsa_auto_sync_task(db, client.id)
    await db.commit()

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


@router.get(
    "/{client_id}/settings",
    response_model=ClientSettingsRead,
    dependencies=[Depends(require_permission(PERMISSIONS.SETTINGS_VIEW))],
)
async def get_client_settings(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get client settings."""
    raw = client.settings or {}
    rd = (
        RequiredDocumentsSettings.model_validate(raw["required_documents"])
        if "required_documents" in raw
        else None
    )
    tb = (
        TelegramBotSettings.model_validate(raw["telegram_bot"])
        if "telegram_bot" in raw
        else None
    )
    return ClientSettingsRead(required_documents=rd, telegram_bot=tb)


@router.patch(
    "/{client_id}/settings",
    response_model=ClientSettingsRead,
    dependencies=[Depends(require_permission(PERMISSIONS.SETTINGS_MANAGE))],
)
async def update_client_settings(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    settings_in: ClientSettingsUpdate,
) -> Any:
    """Update client settings (partial merge)."""
    current_settings = dict(client.settings or {})
    update_data = settings_in.model_dump(exclude_unset=True)

    if "required_documents" in update_data:
        rd_update = update_data["required_documents"]
        if rd_update is None:
            # Explicitly set to None -> clear the override
            current_settings.pop("required_documents", None)
        else:
            # Merge: existing required_documents + new values
            existing_rd = current_settings.get("required_documents", {}) or {}
            for entity_type, doc_list in rd_update.items():
                if doc_list is not None:
                    existing_rd[entity_type] = doc_list
                # If doc_list is None, don't remove — leave entity type unchanged
            current_settings["required_documents"] = existing_rd

    if "telegram_bot" in update_data:
        tb_update = update_data["telegram_bot"]
        if tb_update is None:
            current_settings.pop("telegram_bot", None)
        else:
            current_settings["telegram_bot"] = tb_update

    client.settings = current_settings if current_settings else None
    flag_modified(client, "settings")
    await client.save(db)

    # Build response
    raw = client.settings or {}
    rd = (
        RequiredDocumentsSettings.model_validate(raw["required_documents"])
        if "required_documents" in raw
        else None
    )
    tb = (
        TelegramBotSettings.model_validate(raw["telegram_bot"])
        if "telegram_bot" in raw
        else None
    )
    return ClientSettingsRead(required_documents=rd, telegram_bot=tb)


@router.delete(
    "/{client_id}/settings/required-documents",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_permission(PERMISSIONS.SETTINGS_MANAGE))],
)
async def reset_required_documents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> None:
    """Reset required documents to global defaults by clearing the client override."""
    if client.settings and "required_documents" in client.settings:
        settings = dict(client.settings)
        del settings["required_documents"]
        client.settings = settings if settings else None
        flag_modified(client, "settings")
        await client.save(db)
