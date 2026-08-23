"""Motive OAuth connect flow and webhook registration.

Connecting Motive is deliberately **two steps**, because Motive splits its
credentials:

  Step 1 — OAuth 2.0 grants REST access (drivers, vehicles, company).
  Step 2 — the carrier's API key enables webhook management, which OAuth
           tokens cannot do.

Step 1 alone leaves the integration *inert*: connected and able to read
drivers, but receiving no events. That is why the integration is left in
``error`` status until step 2 succeeds, and why the UI surfaces a distinct
"action required" state rather than showing it as connected.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import RedirectResponse
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.integrations.motive.constants import MOTIVE_OAUTH_SCOPES
from fleetmule_core.integrations.motive.credentials import (
    get_motive_credentials,
    motive_credentials_configured,
)
from fleetmule_core.integrations.motive.motive_service import (
    MotiveApiError,
    MotiveAuthError,
    generate_webhook_secret,
    get_motive_service,
)
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.services import motive_credential_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.integration import (
    MotiveAuthorizeUrl,
    MotiveStatus,
    MotiveWebhookRegisterRequest,
    MotiveWebhookRegisterResult,
)
from src.settings.settings import get_settings
from src.utils.motive_sig import sign_state, verify_state

logger = structlog.get_logger(__name__)

# Carrier-scoped router: /carriers/{client_id}/integrations/motive
router = APIRouter()
# Unauthenticated callback router: /integrations/motive
callback_router = APIRouter()


def _require_configured():
    """Return the deployment's Motive URLs, or 503 when they are not set."""
    motive_cfg = get_settings().motive
    if not motive_cfg.configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Motive integration is not configured on this deployment. "
                "Set APP_MOTIVE__REDIRECT_URI."
            ),
        )
    return motive_cfg


#: Shown whenever a carrier tries to connect before saving credentials. Names
#: the exact place to add them so the user is not left guessing.
_MISSING_CREDENTIALS_DETAIL = (
    "Motive API credentials are not set up for this carrier. Add your Motive "
    "Client ID and Client Secret under Settings → Integrations → Credentials "
    '(portal "Motive API"), then try again.'
)


async def _require_carrier_oauth_app(db: AsyncSessionDep, carrier_id: int):
    """Return the carrier's Motive credentials from the credential vault.

    Motive OAuth apps are registered per-carrier, so a carrier cannot connect
    until they have stored their own app credentials. There is no platform
    fallback by design — one carrier's app must never authorise another's.
    """
    creds = await get_motive_credentials(db, carrier_id)
    if creds is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_MISSING_CREDENTIALS_DETAIL,
        )
    return creds


async def _get_motive_integration(
    db: AsyncSessionDep, client_id: int
) -> CarrierIntegration | None:
    result = await db.exec(
        select(CarrierIntegration).where(
            CarrierIntegration.client_id == client_id,
            CarrierIntegration.provider == TelematicsProvider.motive,
        )
    )
    return result.first()


def _webhook_url(token: str) -> str:
    settings = get_settings()
    base = (settings.motive.webhook_base_url or settings.API_BASE_URL or "").rstrip("/")
    return f"{base}/api/v1/webhooks/motive/{token}"


# ---------------------------------------------------------------------------
# Step 1 — OAuth
# ---------------------------------------------------------------------------


@router.get(
    "/status",
    response_model=MotiveStatus,
    tags=["agent:safety"],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    operation_id="get_motive_status",
)
async def get_motive_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Report Motive setup progress for this carrier.

    Lets the UI check whether credentials exist *before* opening the connect
    panel, so a carrier who has not added them gets a clear message instead of
    a form they cannot complete. Needed as its own endpoint because a carrier
    may have vault credentials with no integration row yet.
    """
    integration = await _get_motive_integration(db, client.id)
    return MotiveStatus(
        credentials_saved=await motive_credentials_configured(db, client.id),
        api_key_saved=bool(
            integration
            and motive_credential_service.get_api_key(
                integration, get_encryption_service()
            )
        ),
        oauth_connected=bool(
            integration and motive_credential_service.get_token_expires_at(integration)
        ),
        webhook_registered=bool(
            integration and motive_credential_service.is_webhook_registered(integration)
        ),
        deployment_configured=get_settings().motive.configured,
        redirect_uri=get_settings().motive.redirect_uri or None,
    )


@router.post(
    "/oauth/authorize-url",
    response_model=MotiveAuthorizeUrl,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="get_motive_authorize_url",
)
async def get_motive_authorize_url(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Build the Motive consent URL for this carrier.

    Uses the carrier's own OAuth app credentials, so the carrier must have
    saved them first. The returned ``state`` is signed and short-lived so a
    third party cannot swap the carrier id and bind their Motive account to
    another carrier.
    """
    motive_cfg = _require_configured()
    settings = get_settings()

    # Credentials come from the credential vault (Settings -> Integrations ->
    # Credentials), not from this integration row.
    creds = await _require_carrier_oauth_app(db, client.id)

    state = sign_state(
        {"carrier_id": client.id, "user_id": current_user.id},
        settings.SECRET_KEY.get_secret_value(),
    )

    authorize_url = get_motive_service().build_authorize_url(
        client_id=creds.client_id,
        redirect_uri=motive_cfg.redirect_uri,
        scopes=MOTIVE_OAUTH_SCOPES,
        state=state,
    )

    logger.info(
        "motive_authorize_url_issued",
        client_id=client.id,
        user_id=current_user.id,
    )
    return MotiveAuthorizeUrl(authorize_url=authorize_url)


@callback_router.get("/oauth/callback", operation_id="motive_oauth_callback")
async def motive_oauth_callback(
    db: AsyncSessionDep,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    """Handle the Motive OAuth redirect.

    Unauthenticated by necessity — the browser arrives from Motive with no
    session context. Trust comes entirely from the signed ``state``.
    """
    settings = get_settings()
    frontend = settings.FRONTEND_BASE_URL.rstrip("/")

    def _fail(reason: str, carrier_id: int | None = None) -> RedirectResponse:
        target = (
            f"{frontend}/carriers/{carrier_id}/settings"
            f"?tab=integrations&subtab=providers&motive_error={reason}"
            if carrier_id
            else f"{frontend}/?motive_error={reason}"
        )
        return RedirectResponse(url=target, status_code=status.HTTP_302_FOUND)

    if error:
        logger.warning("motive_oauth_callback_denied", error=error)
        return _fail("access_denied")

    if not code or not state:
        return _fail("missing_code")

    payload = verify_state(state, settings.SECRET_KEY.get_secret_value())
    if payload is None:
        return _fail("invalid_state")

    carrier_id = payload.get("carrier_id")
    if not isinstance(carrier_id, int):
        return _fail("invalid_state")

    # The state proves the carrier id was ours when the flow started, not that
    # the carrier still exists. Without this check a carrier deleted mid-flow
    # would leave an integration row pointing at a missing FK.
    if await Carrier.find(db, carrier_id) is None:
        logger.warning("motive_oauth_callback_carrier_missing", carrier_id=carrier_id)
        return _fail("carrier_not_found")

    motive_cfg = get_settings().motive
    if not motive_cfg.configured:
        return _fail("not_configured", carrier_id)

    motive_svc = get_motive_service()
    encryption_svc = get_encryption_service()

    # The code must be exchanged with the SAME OAuth app that issued it — the
    # carrier's own, read from the credential vault.
    creds = await get_motive_credentials(db, carrier_id)
    if creds is None:
        logger.warning("motive_oauth_callback_no_credentials", carrier_id=carrier_id)
        return _fail("missing_credentials", carrier_id)

    integration = await _get_motive_integration(db, carrier_id)
    if integration is None:
        integration = CarrierIntegration(
            client_id=carrier_id,
            provider=TelematicsProvider.motive,
            api_token_encrypted="",
            # Webhook-driven; this column is NOT NULL but meaningless here.
            sync_interval_minutes=1440,
        )

    try:
        tokens = await motive_svc.exchange_code(
            code=code,
            redirect_uri=motive_cfg.redirect_uri,
            client_id=creds.client_id,
            client_secret=creds.client_secret,
        )
    except MotiveAuthError:
        logger.warning("motive_oauth_exchange_failed", carrier_id=carrier_id)
        return _fail("token_exchange_failed", carrier_id)

    motive_credential_service.store_oauth_tokens(
        integration,
        tokens,
        encryption_svc,
        granted_scopes=list(MOTIVE_OAUTH_SCOPES),
    )

    # Identify the company for display; never fatal.
    try:
        company = await motive_svc.fetch_company(tokens["access_token"])
        motive_credential_service.store_company(
            integration,
            company_id=str(company.get("id")) if company.get("id") else None,
            company_name=company.get("name"),
        )
    except Exception:
        logger.warning("motive_company_fetch_failed", carrier_id=carrier_id)

    # Mint the routing token once and keep it stable across re-auth so an
    # already-registered webhook URL stays valid.
    if not integration.motive_webhook_token:
        integration.motive_webhook_token = (
            motive_credential_service.generate_webhook_routing_token()
        )

    # OAuth alone does not deliver events. Stay in ``error`` until the API
    # key is supplied and the webhook is registered — a connected-but-inert
    # integration must never look healthy.
    if not motive_credential_service.is_webhook_registered(integration):
        integration.status = IntegrationStatus.error
        integration.last_sync_error = (
            "Motive is connected, but not yet receiving events — add your "
            "Motive API key to enable real-time safety events."
        )

    await integration.save(db)

    logger.info(
        "motive_oauth_connected",
        carrier_id=carrier_id,
        integration_id=integration.id,
    )

    return RedirectResponse(
        url=(
            f"{frontend}/carriers/{carrier_id}/settings"
            f"?tab=integrations&subtab=providers&motive_connected=1"
        ),
        status_code=status.HTTP_302_FOUND,
    )


# ---------------------------------------------------------------------------
# Step 2 — API key + webhook registration
# ---------------------------------------------------------------------------


@router.post(
    "/webhook/register",
    response_model=MotiveWebhookRegisterResult,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="register_motive_webhook",
)
async def register_motive_webhook(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: MotiveWebhookRegisterRequest,
) -> Any:
    """Store the carrier's Motive API key and register the webhook.

    The API key is persisted **independently of OAuth**: it authenticates
    Motive's webhook-management endpoints, which do not accept OAuth tokens,
    so there is no reason to make it wait on the authorization flow. The
    integration row is created on first save if it does not exist yet.

    Idempotent — this is also the "Retry" and "re-key" action. Registration
    reconciles against the existing webhook list rather than blindly
    creating, because Motive caps active webhooks at two per action and a
    blind create would eventually exhaust that quota.
    """
    _require_configured()

    integration = await _get_motive_integration(db, client.id)
    if integration is None:
        # No OAuth yet — create the row so the key has somewhere to live.
        integration = CarrierIntegration(
            client_id=client.id,
            provider=TelematicsProvider.motive,
            api_token_encrypted="",
            # Webhook-driven; the column is NOT NULL but meaningless here.
            sync_interval_minutes=1440,
            status=IntegrationStatus.error,
        )

    encryption_svc = get_encryption_service()
    motive_svc = get_motive_service()

    api_key = body.api_key.strip()
    motive_credential_service.store_api_key(integration, api_key, encryption_svc)

    if not integration.motive_webhook_token:
        integration.motive_webhook_token = (
            motive_credential_service.generate_webhook_routing_token()
        )

    # Reuse the stored secret so re-registering does not invalidate
    # in-flight deliveries signed with the previous one.
    secret = (
        motive_credential_service.get_webhook_secret(integration, encryption_svc)
        or generate_webhook_secret()
    )

    try:
        hook = await motive_svc.reconcile_webhook(
            api_key,
            url=_webhook_url(integration.motive_webhook_token),
            secret=secret,
        )
    except MotiveApiError as exc:
        # The key is already stored above and is kept. Registration is a
        # separate concern: it can fail because Motive is unreachable, because
        # the deployment URL is not publicly routable (local dev), or because
        # the key is wrong — and we cannot tell those apart from here. Log it
        # and report the outcome instead of discarding the key, so the carrier
        # does not have to re-enter it just to retry.
        integration.status = IntegrationStatus.error
        integration.last_sync_error = (
            "API key saved, but the Motive webhook could not be registered. "
            "Verify the key in Motive → Settings → API and retry."
        )
        await integration.save(db)
        logger.warning(
            "motive_webhook_register_failed",
            client_id=client.id,
            integration_id=integration.id,
            api_key_saved=True,
            error=str(exc),
        )
        return MotiveWebhookRegisterResult(
            webhook_registered=False,
            webhook_id=None,
            actions=[],
            enabled=False,
        )

    motive_credential_service.store_webhook_registration(
        integration,
        webhook_id=hook.get("id"),
        # Motive may echo its own secret; persist whatever it will sign with.
        webhook_secret=hook.get("secret") or secret,
        encryption_svc=encryption_svc,
    )
    integration.status = IntegrationStatus.active
    integration.last_sync_error = None
    await integration.save(db)

    logger.info(
        "motive_webhook_registered",
        client_id=client.id,
        integration_id=integration.id,
        webhook_id=hook.get("id"),
        reconcile_action=hook.get("_action"),
        user_id=current_user.id,
    )

    return MotiveWebhookRegisterResult(
        webhook_registered=True,
        webhook_id=str(hook.get("id")) if hook.get("id") else None,
        actions=list(hook.get("actions") or []),
        enabled=bool(hook.get("enabled", True)),
    )


@router.delete(
    "/webhook",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="deregister_motive_webhook",
)
async def deregister_motive_webhook(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> None:
    """Deregister the Motive webhook without disconnecting OAuth."""
    integration = await _get_motive_integration(db, client.id)
    if integration is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Integration not found"
        )

    encryption_svc = get_encryption_service()
    webhook_id = motive_credential_service.get_webhook_id(integration)
    api_key = motive_credential_service.get_api_key(integration, encryption_svc)

    if webhook_id and api_key:
        try:
            await get_motive_service().delete_webhook(api_key, webhook_id)
        except MotiveApiError:
            # Best-effort: a Motive outage must not block the local teardown.
            # Any orphaned delivery is ack-and-dropped by the receiver.
            logger.warning(
                "motive_webhook_deregister_failed",
                integration_id=integration.id,
                webhook_id=webhook_id,
            )

    motive_credential_service.clear_webhook_registration(integration)
    integration.status = IntegrationStatus.error
    integration.last_sync_error = (
        "Motive webhook deregistered — no safety events will be received."
    )
    await integration.save(db)

    logger.info(
        "motive_webhook_deregistered",
        client_id=client.id,
        integration_id=integration.id,
        user_id=current_user.id,
    )
