"""Screening-provider credential endpoints (AccuSource, Quest, MedStop).

These replace the trip to Settings ▸ Credentials that connecting a screening
vendor used to require. The vault stored them as ``ClientCredential`` rows
found by a free-text ``portal_name`` the carrier typed themselves — the connect
dialog literally instructed them to "save the row with Portal Name
``accusource``, that name is how Fleetmule finds it". A typo produced a row
that looked saved and resolved as "not configured", and the secrets sat in
plaintext columns that a detail route served back verbatim.

Credentials now live on ``carrier_integrations`` beside Samsara/Motive/
QuickManage: one row per (carrier, provider) enforced by ``uq_carrier_provider``,
the secret Fernet-encrypted, and no read path for it at all.

Every route here is driven by the field specs in core rather than by a branch
per vendor, so a fourth screening provider is a spec entry plus a ``validate``
case.
"""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationProvider,
    IntegrationStatus,
)
from fleetmule_core.services.screening_credential_service import (
    SCREENING_SPECS,
    credentials_complete,
    load_screening_integration,
    missing_fields,
    read_config,
    store_credentials,
)
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.screening_integration import (
    ScreeningCredentialsUpdate,
    ScreeningFieldSpecRead,
    ScreeningIntegrationRead,
    ScreeningProviderSpecRead,
    ScreeningValidateResult,
)

router = APIRouter()
logger = structlog.get_logger(__name__)


def _resolve_provider(provider: str) -> IntegrationProvider:
    """Parse a path parameter into a screening provider, or 404.

    404 rather than 422: to a caller, ``/screening/samsara`` is a URL that does
    not exist, not a malformed one.
    """
    resolved = None
    try:
        resolved = IntegrationProvider(provider)
    except ValueError:
        resolved = None
    if resolved is None or resolved not in SCREENING_SPECS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"'{provider}' is not a screening provider",
        )
    return resolved


def _wrote_secret(spec, values: dict[str, Any]) -> bool:
    """Whether this payload supplied a new value for the provider's secret."""
    secret = spec.secret_field()
    if secret is None:
        return False
    return bool(str(values.get(secret.name) or "").strip())


async def _invalidate_medstop_session(client_id: int) -> None:
    """Drop the carrier's cached MedStop bearer session.

    ``MedStopSessionCache`` is a process-wide Redis cache keyed by carrier with
    a 30-minute TTL, and nothing but an expiry retry clears it. Without this, a
    disconnected carrier keeps making MedStop calls for up to half an hour, and
    a rotated password does not take effect until the old session ages out.
    This is the credential write path now, so it is the right place to do it.

    Best-effort: Redis being unavailable must not fail a credential save that
    already committed. The session expires on its own either way.
    """
    try:
        from src.api.medstop.helpers import medstop_session_cache_from_settings
        from src.settings.settings import get_settings

        cache = medstop_session_cache_from_settings(get_settings())
        if cache is not None:
            await cache.invalidate(client_id)
    except Exception as exc:  # noqa: BLE001 — cache eviction is not the write
        logger.warning(
            "medstop_session_invalidate_failed", client_id=client_id, error=str(exc)
        )


def _read_model(
    provider: IntegrationProvider,
    integration: CarrierIntegration | None,
) -> ScreeningIntegrationRead:
    """Project a row into the response. Never carries the secret."""
    spec = SCREENING_SPECS[provider]
    if integration is None:
        return ScreeningIntegrationRead(
            provider=provider.value,
            label=spec.label,
            connected=False,
            configured=False,
            missing_fields=[f.name for f in spec.fields if f.required],
            has_secret=False,
            config={},
        )
    return ScreeningIntegrationRead(
        provider=provider.value,
        label=spec.label,
        connected=True,
        configured=credentials_complete(integration),
        missing_fields=missing_fields(integration),
        has_secret=bool(integration.api_token_encrypted),
        config=read_config(integration),
        status=str(integration.status) if integration.status else None,
        last_error=integration.last_sync_error,
    )


@router.get(
    "/specs",
    response_model=list[ScreeningProviderSpecRead],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    operation_id="list_screening_provider_specs",
)
async def list_screening_provider_specs(client: ClientDep) -> Any:
    """Return the fields each screening vendor needs.

    The web app generates its connect form from this rather than keeping a
    parallel copy of the field list — the old UI had one hand-written label map
    per vendor (``accusource-credential-fields.ts``, ``quest-credential-fields.ts``)
    that could and did drift from what the resolver actually read.
    """
    return [
        ScreeningProviderSpecRead(
            provider=spec.provider.value,
            label=spec.label,
            help=spec.help,
            fields=[
                ScreeningFieldSpecRead(
                    name=f.name,
                    label=f.label,
                    secret=f.secret,
                    required=f.required,
                    placeholder=f.placeholder,
                    help=f.help,
                    multi=f.multi,
                )
                for f in spec.fields
            ],
        )
        for spec in SCREENING_SPECS.values()
    ]


@router.get(
    "",
    response_model=list[ScreeningIntegrationRead],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    include_in_schema=False,
    operation_id="list_screening_integrations_no_slash",
)
@router.get(
    "/",
    response_model=list[ScreeningIntegrationRead],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    operation_id="list_screening_integrations",
)
async def list_screening_integrations(
    db: AsyncSessionDep,
    client: ClientDep,
) -> Any:
    """Return every screening vendor's state for this carrier, connected or not.

    One select for all of them rather than one per provider — the answer is a
    handful of rows on an indexed column, and the loop shape is how a
    three-vendor list becomes a six-vendor N+1 later.
    """
    # Paused rows included, matching GET /{provider}: this is the management
    # surface, and omitting one would report a paused vendor as never connected
    # while the detail route reported it connected-and-paused.
    stmt = select(CarrierIntegration).where(
        CarrierIntegration.client_id == client.id,
        CarrierIntegration.provider.in_(tuple(SCREENING_SPECS)),
    )
    rows = {r.provider: r for r in (await db.execute(stmt)).scalars().all()}
    return [_read_model(provider, rows.get(provider)) for provider in SCREENING_SPECS]


@router.get(
    "/{provider}",
    response_model=ScreeningIntegrationRead,
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    operation_id="get_screening_integration",
)
async def get_screening_integration(
    db: AsyncSessionDep,
    client: ClientDep,
    provider: str,
) -> Any:
    """Return one vendor's state. 200 with ``connected=False`` when absent.

    Not a 404: "this carrier has not connected AccuSource" is an answer the
    form needs in order to render, not a missing resource.
    """
    resolved = _resolve_provider(provider)
    # include_inactive: this router *manages* the row, so it has to see one an
    # operator has paused. The exclusion exists to stop the order-placing
    # resolvers using a switched-off vendor — hiding it here instead made a
    # paused row unreconnectable, since the upsert could not find it and then
    # collided with uq_carrier_provider on insert (409 "already connected",
    # against a GET that reported not connected).
    integration = await load_screening_integration(
        db, client.id, resolved, include_inactive=True
    )
    return _read_model(resolved, integration)


@router.put(
    "/{provider}",
    response_model=ScreeningIntegrationRead,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="upsert_screening_integration",
)
async def upsert_screening_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    provider: str,
    payload: ScreeningCredentialsUpdate,
) -> Any:
    """Create or update this carrier's credentials for *provider*.

    PUT rather than POST+PATCH because there is exactly one row per carrier per
    vendor, so "connect" and "reconfigure" are the same operation and the
    caller need not know which it is doing.

    Partial by design: a value the caller omits is left as-is, which is what
    lets the edit form submit an unchanged (and unreadable) secret as blank.
    """
    resolved = _resolve_provider(provider)
    spec = SCREENING_SPECS[resolved]

    unknown = sorted(set(payload.values) - {f.name for f in spec.fields})
    if unknown:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Unknown field(s) for {spec.label}: {', '.join(unknown)}. "
                f"Expected: {', '.join(f.name for f in spec.fields)}"
            ),
        )

    if not any(str(v or "").strip() for v in payload.values.values()):
        # Without this, {"values": {}} creates a row with no secret and no
        # settings, and the hub then reports needs_attention ("missing: Client
        # ID, Client Secret") for a vendor the carrier may never have selected
        # — where having no row at all was a quiet not_connected. Only DELETE
        # undid it.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"No values supplied for {spec.label}. Send at least one of: "
                f"{', '.join(f.name for f in spec.fields)}"
            ),
        )

    integration = await load_screening_integration(
        db, client.id, resolved, include_inactive=True
    )
    created = integration is None
    if integration is None:
        integration = CarrierIntegration(
            client_id=client.id,
            provider=resolved,
            status=IntegrationStatus.active,
        )

    store_credentials(integration, payload.values, get_encryption_service())

    # A successful re-save clears a stale failure banner, matching what the
    # telematics PATCH route does when a new token is supplied.
    if credentials_complete(integration):
        integration.status = IntegrationStatus.active
        integration.last_sync_error = None

    try:
        await integration.save(db)
    except IntegrityError:
        await db.rollback()
        # Another request connected the same vendor between our read and write.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"{spec.label} is already connected for this carrier. "
                "Reload and try again."
            ),
        ) from None

    if resolved is IntegrationProvider.medstop and _wrote_secret(spec, payload.values):
        await _invalidate_medstop_session(client.id)

    logger.info(
        "screening_integration_saved",
        client_id=client.id,
        provider=resolved.value,
        integration_id=integration.id,
        created=created,
        configured=credentials_complete(integration),
        user_id=current_user.id,
        # Field *names* only — never the values.
        fields=sorted(payload.values),
    )
    return _read_model(resolved, integration)


@router.delete(
    "/{provider}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="delete_screening_integration",
)
async def delete_screening_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    provider: str,
) -> None:
    """Disconnect a screening vendor by deleting its credentials."""
    resolved = _resolve_provider(provider)
    integration = await load_screening_integration(
        db, client.id, resolved, include_inactive=True
    )
    if integration is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{SCREENING_SPECS[resolved].label} is not connected",
        )

    await integration.delete(db)

    if resolved is IntegrationProvider.medstop:
        await _invalidate_medstop_session(client.id)

    logger.info(
        "screening_integration_deleted",
        client_id=client.id,
        provider=resolved.value,
        user_id=current_user.id,
    )


@router.post(
    "/{provider}/validate",
    response_model=ScreeningValidateResult,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="validate_screening_integration",
)
async def validate_screening_integration(
    db: AsyncSessionDep,
    client: ClientDep,
    provider: str,
) -> Any:
    """Check the stored credentials against the vendor.

    Like the telematics ``validate`` route, a rejection is data rather than an
    exception: this answers 200 with ``valid=False`` and a human message. An
    unhandled 500 would bypass CORSMiddleware and reach the browser as a bare
    CORS error with nothing to show the user.
    """
    resolved = _resolve_provider(provider)
    integration = await load_screening_integration(
        db, client.id, resolved, include_inactive=True
    )
    if integration is None or not credentials_complete(integration):
        missing = (
            ", ".join(missing_fields(integration)) if integration is not None else "all"
        )
        return ScreeningValidateResult(
            valid=False,
            error=f"Not configured yet — missing: {missing}",
        )

    try:
        return await _validate_provider(db, client.id, resolved)
    except Exception as exc:  # noqa: BLE001 — failure is data, never a 500
        logger.warning(
            "screening_validate_failed",
            client_id=client.id,
            provider=resolved.value,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        return ScreeningValidateResult(valid=False, error=_validation_error_text(exc))


def _validation_error_text(exc: Exception) -> str:
    """A message safe to show the carrier.

    Only the credential and login errors carry a sentence written for a person.
    Everything else reaching here — an httpx error carrying a URL, a database
    error carrying SQL — would otherwise be echoed verbatim into the UI, so it
    is logged in full above and summarised here.
    """
    from fleetmule_core.integrations.accusource.credentials import (
        AccuSourceCredentialsError,
    )
    from fleetmule_core.integrations.medstop.client import (
        MedStopApiError,
        MedStopLoginError,
    )
    from fleetmule_core.integrations.medstop.credentials import MedStopCredentialsError
    from fleetmule_core.integrations.quest_esp.credentials import (
        QuestEspCredentialsError,
    )

    # Every MedStop error carries a MedStopFailureSummary whose ``detail`` is
    # already written for a carrier to read.
    if isinstance(exc, MedStopCredentialsError | MedStopLoginError | MedStopApiError):
        return exc.summary.detail
    if isinstance(exc, AccuSourceCredentialsError | QuestEspCredentialsError):
        return exc.message

    return (
        "Could not reach the provider with these credentials. Check them and try again."
    )


async def _validate_provider(
    db: AsyncSessionDep,
    client_id: int,
    provider: IntegrationProvider,
) -> ScreeningValidateResult:
    """Make the cheapest real call that proves the credentials work."""
    if provider is IntegrationProvider.accusource:
        from fleetmule_core.integrations.accusource.credentials import (
            build_accusource_client,
        )

        api = await build_accusource_client(db, client_id)
        # An OAuth token fetch is the whole credential check for AccuSource.
        # force=True so a cached token cannot make a rotated-away secret look
        # valid — the same reason QuickManage's validate drops its cache.
        await api.get_access_token(force=True)
        return ScreeningValidateResult(valid=True)

    if provider is IntegrationProvider.medstop:
        from fleetmule_core.integrations.medstop.credentials import (
            resolve_medstop_credentials,
        )

        creds = await resolve_medstop_credentials(db, client_id)
        from fleetmule_core.integrations.medstop.auth import get_medstop_client

        await get_medstop_client().login(creds.username, creds.password)
        return ScreeningValidateResult(valid=True)

    if provider is IntegrationProvider.quest:
        # Quest's SOAP login is platform-wide env config; the per-carrier half
        # is a lab account and unit codes with no endpoint that echoes them
        # back. Resolving proves the platform login exists and this carrier's
        # config is complete, which is everything we can check without placing
        # a real order.
        from fleetmule_core.integrations.quest_esp.credentials import (
            resolve_quest_esp_credentials,
        )

        await resolve_quest_esp_credentials(db, client_id)
        return ScreeningValidateResult(valid=True)

    return ScreeningValidateResult(
        valid=False, error=f"No validation available for {provider.value}"
    )
