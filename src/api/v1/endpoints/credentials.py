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
    AccuSourceCredentialsStatusResponse,
    ClientCredentialCreate,
    ClientCredentialDetailRead,
    ClientCredentialRead,
    ClientCredentialUpdate,
    CredentialTotpRead,
    MedStopCredentialsStatusResponse,
    QuestEspCredentialsStatusResponse,
)

router = APIRouter()
logger = structlog.get_logger()

_BASE32_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")


def _validated_extra_fields(
    service_id: str | None, extra: dict[str, str] | None
) -> dict[str, str]:
    """Whitelist ``extra_fields`` keys against the service's schema.

    Unknown keys are an error, never silent passthrough: a typo'd key would
    otherwise be encrypted into the blob and never read back by anything.

    The error names the offending *keys* and the service, never any value —
    these fields can hold secrets.
    """
    from fleetmule_core.credentials.schemas import allowed_extra_field_keys

    if not extra:
        return {}

    allowed = allowed_extra_field_keys(service_id)
    unknown = sorted(set(extra) - allowed)
    if unknown:
        detail = (
            f"Unknown field(s) for this service: {', '.join(unknown)}."
            if service_id
            else (
                f"Field(s) {', '.join(unknown)} require a service to be selected; "
                "a generic credential has no extra fields."
            )
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=detail
        )
    return dict(extra)


def _detail_response(credential: ClientCredential) -> ClientCredentialDetailRead:
    """Build the detail payload, withholding write-only secret values.

    Mirrors the existing ``has_totp_secret`` treatment: a secret's presence is
    reported, its value is not.
    """
    from fleetmule_core.credentials.schemas import get_service

    response = ClientCredentialDetailRead.model_validate(credential)
    response.has_totp_secret = bool(credential.totp_secret)

    stored = credential.extra_fields_decrypted
    service = get_service(credential.service_id)
    secret_keys = (
        {f.key for f in service.fields if f.secret and f.storage is None}
        if service
        else set()
    )
    response.extra_fields = {k: v for k, v in stored.items() if k not in secret_keys}
    response.extra_field_secrets_set = sorted(
        k for k in stored if k in secret_keys and stored[k]
    )
    return response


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
)
async def get_accusource_credentials_status(
    db: AsyncSessionDep,
    client: ClientDep,
) -> AccuSourceCredentialsStatusResponse:
    """Return AccuSource OAuth status and resolved service/accounting ids.

    When credentials are available, calls AccuSource ``company/details`` and
    ``company/accountingCodes`` so the frontend can inspect the live catalog
    for this carrier's OAuth identity.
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
)
async def get_quest_esp_credentials_status(
    db: AsyncSessionDep,
    client: ClientDep,
) -> QuestEspCredentialsStatusResponse:
    """Return whether this carrier has Quest ESP SOAP credentials (vault or env)."""
    from fleetmule_core.integrations.quest_esp.credentials import (
        QuestEspCredentialsError,
        resolve_quest_esp_credentials,
    )

    try:
        creds = await resolve_quest_esp_credentials(db, client.id)
    except QuestEspCredentialsError:
        return QuestEspCredentialsStatusResponse(configured=False)

    return QuestEspCredentialsStatusResponse(
        configured=bool(creds.username and creds.password),
        source=creds.source,
        lab_account=creds.lab_account or None,
        environment=creds.environment or None,
    )


@router.get(
    "/",
    response_model=FleetPage[ClientCredentialRead],
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
    tags=["agent:compliance"],
    operation_id="list_credentials",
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
    data = credential_in.model_dump()
    data["client_id"] = client.id
    data["submitted_by"] = current_user.id

    # extra_fields arrives as a dict but the column stores an encrypted string,
    # so it goes through the model's accessor rather than the constructor.
    extra_fields = _validated_extra_fields(
        data.get("service_id"), data.pop("extra_fields", None)
    )

    credential = ClientCredential(**data)
    credential.extra_fields_decrypted = extra_fields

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
    return _detail_response(credential)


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
    return _detail_response(credential)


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
    old_extra_fields = credential.extra_fields_decrypted

    # extra_fields is a dict destined for an encrypted string column, so it is
    # applied via the accessor instead of the setattr loop below. Validate
    # against the service the row will have *after* this update.
    extra_fields_provided = "extra_fields" in update_data
    new_extra_fields = update_data.pop("extra_fields", None)
    if extra_fields_provided:
        effective_service_id = update_data.get("service_id", credential.service_id)
        new_extra_fields = _validated_extra_fields(
            effective_service_id, new_extra_fields
        )

    for field, value in update_data.items():
        setattr(credential, field, value)

    if extra_fields_provided:
        credential.extra_fields_decrypted = new_extra_fields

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
    # Per-service values are login inputs too (account numbers, client codes),
    # so changing one must invalidate a prior portal verification just the same.
    if extra_fields_provided and new_extra_fields != old_extra_fields:
        login_changed = True

    await credential.save(db)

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
    return _detail_response(credential)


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
