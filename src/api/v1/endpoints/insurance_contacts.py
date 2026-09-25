from typing import Any

import structlog
from fastapi import APIRouter, Depends, status
from fleetmule_core.models.insurance_contact import InsuranceContact
from sqlmodel import select

from src.api.agent_action import agent_action
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    InsuranceContactDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.insurance_contact import (
    InsuranceContactCreate,
    InsuranceContactRead,
    InsuranceContactUpdate,
)

router = APIRouter()
logger = structlog.get_logger()


@router.get(
    "/",
    response_model=FleetPage[InsuranceContactRead],
    dependencies=[Depends(require_carrier_permission("settings.view"))],
    operation_id="list_insurance_contacts",
)
async def list_insurance_contacts(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
) -> Any:
    """List all insurance contacts for this client."""
    stmt = select(InsuranceContact).where(InsuranceContact.client_id == client.id)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={"created_at": InsuranceContact.created_at},
        default_column=InsuranceContact.created_at,
    )

    return await paginate(db, stmt)


@router.post(
    "/",
    response_model=InsuranceContactRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
    operation_id="create_insurance_contact",
    openapi_extra=agent_action("other"),
)
async def create_insurance_contact(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    contact_in: InsuranceContactCreate,
) -> Any:
    """Create a new insurance contact for this client."""
    contact = InsuranceContact(
        client_id=client.id,
        **contact_in.model_dump(),
    )
    await contact.save(db)
    logger.info(
        "insurance_contact_created",
        contact_id=contact.id,
        client_id=client.id,
        user_id=current_user.id,
    )
    return contact


@router.get(
    "/{contact_id}",
    response_model=InsuranceContactRead,
    dependencies=[Depends(require_carrier_permission("settings.view"))],
    operation_id="get_insurance_contact",
)
async def get_insurance_contact(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    contact: InsuranceContactDep,
) -> Any:
    """Get a single insurance contact."""
    return contact


@router.patch(
    "/{contact_id}",
    response_model=InsuranceContactRead,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
    operation_id="update_insurance_contact",
    openapi_extra=agent_action("other"),
)
async def update_insurance_contact(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    contact_in: InsuranceContactUpdate,
    contact: InsuranceContactDep,
) -> Any:
    """Partially update an insurance contact."""
    update_data = contact_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(contact, field, value)
    await contact.save(db)
    logger.info(
        "insurance_contact_updated",
        contact_id=contact.id,
        client_id=contact.client_id,
        user_id=current_user.id,
    )
    return contact


@router.delete(
    "/{contact_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
    operation_id="delete_insurance_contact",
    openapi_extra=agent_action("delete_record"),
)
async def delete_insurance_contact(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    contact: InsuranceContactDep,
) -> None:
    """Delete an insurance contact."""
    await contact.delete(db)
    logger.info(
        "insurance_contact_deleted",
        contact_id=contact.id,
        client_id=contact.client_id,
        user_id=current_user.id,
    )
