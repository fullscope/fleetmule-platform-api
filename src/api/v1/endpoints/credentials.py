from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CredentialDep,
    CurrentUser,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.credential import (
    ClientCredentialCreate,
    ClientCredentialDetailRead,
    ClientCredentialRead,
    ClientCredentialUpdate,
)

router = APIRouter()
logger = structlog.get_logger()


@router.get(
    "/",
    response_model=FleetPage[ClientCredentialRead],
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
)
async def list_credentials(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    status: CredentialStatus | None = None,
) -> Any:
    """List all credentials for this client. Sensitive fields are excluded."""
    stmt = select(ClientCredential).where(ClientCredential.client_id == client.id)
    if status is not None:
        stmt = stmt.where(ClientCredential.status == status)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": ClientCredential.created_at,
            "portal_name": ClientCredential.portal_name,
            "status": ClientCredential.status,
        },
        default_column=ClientCredential.created_at,
    )

    return await paginate(db, stmt)


@router.post(
    "/",
    response_model=ClientCredentialDetailRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("credentials.manage"))],
)
async def create_credential(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    credential_in: ClientCredentialCreate,
) -> Any:
    """Create a new credential for this client."""
    data = credential_in.model_dump()
    data["client_id"] = client.id
    data["submitted_by"] = current_user.id

    credential = ClientCredential(**data)

    if (
        credential.status == CredentialStatus.submitted
        and credential.submitted_at is None
    ):
        credential.submitted_at = datetime.now(UTC)

    await credential.save(db)
    logger.info(
        "credential_created",
        credential_id=credential.id,
        client_id=client.id,
        user_id=current_user.id,
    )
    response_data = ClientCredentialDetailRead.model_validate(credential)
    response_data.has_totp_secret = bool(credential.totp_secret)
    return response_data


@router.get(
    "/{credential_id}",
    response_model=ClientCredentialDetailRead,
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
)
async def get_credential(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    credential: CredentialDep,
) -> Any:
    """Get a single credential with sensitive fields (password, mfa_backup_codes)."""
    response_data = ClientCredentialDetailRead.model_validate(credential)
    response_data.has_totp_secret = bool(credential.totp_secret)
    return response_data


@router.patch(
    "/{credential_id}",
    response_model=ClientCredentialDetailRead,
    dependencies=[Depends(require_carrier_permission("credentials.manage"))],
)
async def update_credential(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    credential_in: ClientCredentialUpdate,
    credential: CredentialDep,
) -> Any:
    """Partially update a credential."""
    update_data = credential_in.model_dump(exclude_unset=True)

    old_status = credential.status
    old_password = credential.password

    for field, value in update_data.items():
        setattr(credential, field, value)

    # If status changed to verified, record who verified and when
    new_status = update_data.get("status")
    if (
        new_status is not None
        and new_status == CredentialStatus.verified
        and old_status != CredentialStatus.verified
    ):
        credential.verified_by = current_user.id
        credential.verified_at = datetime.now(UTC)

    # If password changed, update last_rotated_at
    new_password = update_data.get("password")
    if new_password is not None and new_password != old_password:
        credential.last_rotated_at = datetime.now(UTC)

    await credential.save(db)
    logger.info(
        "credential_updated",
        credential_id=credential.id,
        client_id=credential.client_id,
        user_id=current_user.id,
    )
    response_data = ClientCredentialDetailRead.model_validate(credential)
    response_data.has_totp_secret = bool(credential.totp_secret)
    return response_data


@router.delete(
    "/{credential_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("credentials.manage"))],
)
async def delete_credential(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    credential: CredentialDep,
) -> None:
    """Delete a credential."""
    if credential.is_system:
        raise HTTPException(
            status_code=409,
            detail="System credentials cannot be deleted. Update the username and password instead.",
        )
    await credential.delete(db)
    logger.info(
        "credential_deleted",
        credential_id=credential.id,
        client_id=credential.client_id,
        user_id=current_user.id,
    )
