from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from sqlmodel import select

from src.api.agent_action import agent_brief
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CredentialDep,
    CurrentUser,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.credential import (
    AccuSourceCredentialsStatusResponse,
    ClientCredentialCreate,
    ClientCredentialDetailRead,
    ClientCredentialRead,
    ClientCredentialUpdate,
    CredentialTotpRead,
    MedStopCredentialsStatusResponse,
    QuestEspCredentialsStatusResponse,
)
from src.services.permit_credential_service import link_credential_to_permit_config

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
    "/medstop-status",
    response_model=MedStopCredentialsStatusResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:compliance"],
    operation_id="get_medstop_credentials_status",
    openapi_extra=agent_brief(
        "Says whether the MedStop integration is set up (login key entered): configured true/false. Never returns the credentials.",
    ),
)
async def get_medstop_credentials_status(
    db: AsyncSessionDep,
    client: ClientDep,
) -> MedStopCredentialsStatusResponse:
    """Return whether this carrier has MedStop login credentials in the vault."""
    from fleetmule_core.integrations.medstop.credentials import (
        medstop_credentials_configured,
    )

    configured = await medstop_credentials_configured(db, client.id)
    return MedStopCredentialsStatusResponse(configured=configured)


@router.get(
    "/accusource-status",
    response_model=AccuSourceCredentialsStatusResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:compliance"],
    operation_id="get_accusource_credentials_status",
    openapi_extra=agent_brief(
        "Says whether the AccuSource integration is set up and connected (keys entered), with service ids. Calls AccuSource live; no secrets.",
    ),
)
async def get_accusource_credentials_status(
    db: AsyncSessionDep,
    client: ClientDep,
) -> AccuSourceCredentialsStatusResponse:
    """Return this carrier's AccuSource vault status and catalog ids.

    Credentials come from Settings → Integrations → AccuSource. When
    present, calls ``company/details`` and ``company/accountingCodes`` so
    the frontend can confirm MVR / drug service ids are resolvable.
    """
    from fleetmule_core.integrations.accusource import AccuSourceClient
    from fleetmule_core.integrations.accusource.credentials import (
        AccuSourceCredentialsError,
        resolve_accusource_credentials,
    )

    try:
        creds = await resolve_accusource_credentials(db, client.id)
    except AccuSourceCredentialsError:
        return AccuSourceCredentialsStatusResponse(configured=False)

    as_client = AccuSourceClient.from_credentials(creds)
    if not as_client.is_configured():
        return AccuSourceCredentialsStatusResponse(configured=False)

    mvr_service_id: int | None = None
    drug_service_id: int | None = None
    accounting_code: str | None = None
    accounting_code_id: int | None = None

    try:
        ids = await as_client.get_service_ids()
        mvr_raw = ids.get("mvr")
        drug_raw = ids.get("drug_screen")
        mvr_service_id = int(mvr_raw) if mvr_raw else None
        drug_service_id = int(drug_raw) if drug_raw else None
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "accusource_status_service_ids_failed",
            client_id=client.id,
            error=str(exc),
        )

    try:
        accounting_code, accounting_code_id = await as_client.resolve_accounting()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "accusource_status_accounting_failed",
            client_id=client.id,
            error=str(exc),
        )

    return AccuSourceCredentialsStatusResponse(
        configured=True,
        mvr_service_id=mvr_service_id,
        drug_service_id=drug_service_id,
        accounting_code=accounting_code,
        accounting_code_id=accounting_code_id,
    )


@router.get(
    "/quest-status",
    response_model=QuestEspCredentialsStatusResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    tags=["agent:compliance"],
    operation_id="get_quest_esp_credentials_status",
    openapi_extra=agent_brief(
        "Says whether Quest ESP drug testing is set up for the carrier: lab account, unit codes, environment, and a suggested fix if not. Never returns passwords.",
    ),
)
async def get_quest_esp_credentials_status(
    db: AsyncSessionDep,
    client: ClientDep,
) -> QuestEspCredentialsStatusResponse:
    """Return whether TPA env login and this carrier's LabAccount/unit codes are set."""
    from fleetmule_core.integrations.quest_esp.credentials import (
        QuestEspCredentialsError,
        resolve_quest_esp_credentials,
    )

    try:
        creds = await resolve_quest_esp_credentials(db, client.id)
    except QuestEspCredentialsError as exc:
        return QuestEspCredentialsStatusResponse(
            configured=False,
            suggested_action=exc.suggested_action,
        )

    return QuestEspCredentialsStatusResponse(
        configured=bool(
            creds.username
            and creds.password
            and creds.lab_account
            and creds.default_unit_codes
        ),
        source=creds.source,
        lab_account=creds.lab_account or None,
        unit_codes=list(creds.default_unit_codes) or None,
        environment=creds.environment or None,
    )


@router.get(
    "/",
    response_model=FleetPage[ClientCredentialRead],
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
    tags=["agent:compliance"],
    operation_id="list_credentials",
    openapi_extra=agent_brief(
        "Lists the carrier's stored portal logins (portal, username, status), no passwords. MedStop, AccuSource, Quest setup: the *_credentials_status reads.",
        params={
            "status": "Only credentials in this status: missing, submitted, verified or rejected.",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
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
    operation_id="create_credential",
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

        # A login bound to a permit portal is only useful once that portal's config
        # points at it — carriers rarely go back to the permits settings to select
        # it, so adopt it there when nothing is linked yet.
        await link_credential_to_permit_config(db, credential)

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
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "create_credential_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create credential",
        ) from exc


@router.get(
    "/{credential_id}",
    response_model=ClientCredentialDetailRead,
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
    operation_id="get_credential",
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
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "get_credential_failed",
            credential_id=credential.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load credential",
        ) from exc


@router.get(
    "/{credential_id}/totp",
    response_model=CredentialTotpRead,
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
    operation_id="get_credential_totp",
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
    operation_id="update_credential",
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
    # Snapshot the login-secret fields so we can tell whether the credentials
    # actually used to log into a portal have changed (below).
    old_login_fields = {
        "username": credential.username,
        "password": credential.password,
        "totp_secret": credential.totp_secret,
        "secondary_identifier": credential.secondary_identifier,
    }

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

    # If any login secret changed, any prior portal verification no longer
    # holds — reset credential_verified on every permit config using this
    # credential so the "Verify Credentials" button re-appears for the carrier.
    login_changed = any(
        field in update_data and update_data[field] != old_value
        for field, old_value in old_login_fields.items()
    )

    await credential.save(db)

    if update_data.get("permit_type") is not None:
        await link_credential_to_permit_config(db, credential)

    if login_changed:
        from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig

        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.credential_id == credential.id,
            CarrierPermitConfig.credential_verified == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        reset_configs = result.scalars().all()
        for cfg in reset_configs:
            cfg.credential_verified = False
            await cfg.save(db)
        if reset_configs:
            logger.info(
                "credential_verification_reset_on_secret_change",
                credential_id=credential.id,
                client_id=credential.client_id,
                config_ids=[c.id for c in reset_configs],
                user_id=current_user.id,
            )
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
    operation_id="delete_credential",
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
