from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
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
    CredentialTotpRead,
)

router = APIRouter()
logger = structlog.get_logger()

_BASE32_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")


def _sanitize_base32_secret(secret: str | None) -> str | None:
    """Normalise a TOTP secret into a pyotp-safe Base32 string.

    Authenticator secrets are commonly copied with spaces/dashes and in mixed
    case (e.g. ``"szi4 ii2s gm3o 5qhl"``). pyotp's Base32 decoder rejects
    anything outside ``A-Z2-7``. Strips whitespace/dashes/``=`` padding,
    upper-cases, and returns ``None`` if anything invalid remains.
    """
    if not secret:
        return None
    cleaned = secret.strip().replace(" ", "").replace("-", "").replace("=", "").upper()
    if not cleaned or any(ch not in _BASE32_ALPHABET for ch in cleaned):
        return None
    return cleaned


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

    try:
        return await paginate(db, stmt)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("list_credentials_failed", client_id=client.id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load credentials: {exc}",
        ) from exc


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
    try:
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
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "create_credential_failed", client_id=client.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create credential: {exc}",
        ) from exc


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
    try:
        response_data = ClientCredentialDetailRead.model_validate(credential)
        response_data.has_totp_secret = bool(credential.totp_secret)
        return response_data
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "get_credential_failed", credential_id=credential.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load credential: {exc}",
        ) from exc


@router.get(
    "/{credential_id}/totp",
    response_model=CredentialTotpRead,
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
)
async def get_credential_totp(
    current_user: CurrentUser,
    credential: CredentialDep,
) -> Any:
    """Generate the current TOTP code for a credential's stored 2FA secret.

    The secret never leaves the server — only the time-limited 6-digit code is
    returned, along with how long the current window lasts so the client can
    show a countdown and refetch.
    """
    import time

    import pyotp

    if not credential.totp_secret:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No TOTP secret is configured for this credential.",
        )

    secret = _sanitize_base32_secret(credential.totp_secret)
    if secret is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Stored TOTP secret is not a valid Base32 value. "
                "Re-enter the authenticator secret (A-Z and 2-7 only)."
            ),
        )

    totp = pyotp.TOTP(secret)
    seconds_remaining = int(totp.interval - (time.time() % totp.interval))
    return CredentialTotpRead(
        code=totp.now(),
        period=totp.interval,
        seconds_remaining=seconds_remaining,
    )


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
    try:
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
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "update_credential_failed",
            credential_id=credential.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update credential: {exc}",
        ) from exc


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
    try:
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
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "delete_credential_failed",
            credential_id=credential.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete credential: {exc}",
        ) from exc
