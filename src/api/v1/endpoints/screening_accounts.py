"""A carrier's own screening-vendor account — StarPoint today, more later.

Mounted at its own prefix, ``/carriers/{client_id}/screening-accounts``, rather
than under ``/credentials``: that router already claims
``GET /{credential_id}`` with an integer path param, which would 422 on a
string ``provider`` segment before ever reaching a route here.

**The router carries no ``agent:*`` tag**, mirroring ``credentials.router`` /
``credentials.py``'s own per-endpoint opt-in pattern (see that module's
docstring precedent). ``ScreeningAccountUpsert.password`` is the reason: a
write route that took it as a tagged tool parameter is exactly what
``tests/unit/test_agent_credential_exposure.py`` exists to catch, and this
router keeps every route untagged except one. ``GET .../status`` is the single
opt-in — its response (``ScreeningAccountStatusRead``) carries presence and
status only, never a secret-shaped name, which is what makes an
``agent:compliance`` tag on it safe.

Every route takes ``ClientDep``, so tenant isolation and explicit carrier
membership are enforced exactly as elsewhere in this repo — there is no admin
bypass.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.integrations.starpoint.failures import StarpointOperationError
from fleetmule_core.models.carrier_screening_account import ScreeningAccountProvider
from fleetmule_core.services.screening_account_service import (
    ScreeningAccountError,
    delete_screening_account,
    get_screening_account,
    public_view,
    record_login_failure,
    record_login_success,
    screening_account_configured,
    upsert_screening_account,
)
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.endpoints.auth import limiter
from src.deps.rbac import require_carrier_permission
from src.schemas.screening_account import (
    ScreeningAccountRead,
    ScreeningAccountStatusRead,
    ScreeningAccountTestLoginRead,
    ScreeningAccountUpsert,
)
from src.settings.settings import get_settings

router = APIRouter()
logger = structlog.get_logger()

_NOT_CONFIGURED_DETAIL = "No {provider} account configured for this carrier."


async def _build_starpoint_client(
    db: AsyncSession,
    client_id: int,
    *,
    capsolver_api_key: str,
    redis: Any | None,
):
    """Resolve the carrier's decrypted StarPoint login and build a raw client.

    Deliberately mirrors ``mvr_service.starpoint_provider.build_starpoint_mvr_service``
    rather than calling it: that factory returns a ``StarpointMVRService``
    (the order/status/PDF adapter, ticket 5's concern), not the underlying
    ``StarpointClient`` this route needs to call ``.login()`` on directly.
    Raises :class:`ScreeningAccountError` exactly as the factory does — no row,
    a disabled account, an incomplete row, or a decryption failure.

    ``redis`` is built and closed by the caller — this route's one shot at a
    live login, not a resource this helper owns.
    """
    from fleetmule_core.integrations.permits.cookie_cache import PortalCookieCache
    from fleetmule_core.integrations.starpoint.client import StarpointClient
    from fleetmule_core.services.screening_account_service import (
        resolve_screening_account,
    )
    from fleetmule_core.settings import get_settings as get_core_settings

    creds = await resolve_screening_account(
        db, client_id, ScreeningAccountProvider.starpoint
    )

    core_starpoint_settings = get_core_settings().starpoint
    cookie_cache = PortalCookieCache(redis) if redis is not None else None

    return StarpointClient(
        client_id,
        creds.account_number,
        creds.username,
        creds.password,
        capsolver_api_key=capsolver_api_key,
        cookie_cache=cookie_cache,
        redis=redis,
        base_url=core_starpoint_settings.base_url,
        proxy_url=core_starpoint_settings.proxy_url or None,
        session_ttl_seconds=core_starpoint_settings.session_ttl_seconds,
        request_timeout_seconds=core_starpoint_settings.request_timeout_seconds,
        login_cooldown_seconds=core_starpoint_settings.login_cooldown_seconds,
    )


def _get_redis_client() -> Any | None:
    """A raw ``redis.asyncio.Redis`` for the cookie cache + login-cooldown
    breaker, or ``None`` when Redis is not configured — the client then just
    logs in fresh every time with no cooldown circuit breaker.

    Bounded with a socket timeout so a broken Redis never turns a test-login
    into a hung request — the caller is responsible for ``aclose()``-ing the
    returned client once the login attempt it backs is done."""
    settings = get_settings()
    if not settings.REDIS_URL:
        return None
    from redis.asyncio import Redis

    return Redis.from_url(
        settings.REDIS_URL, socket_timeout=5, socket_connect_timeout=5
    )


@router.get(
    "/{provider}",
    response_model=ScreeningAccountRead,
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
    operation_id="get_screening_account",
)
async def read_screening_account(
    db: AsyncSessionDep,
    client: ClientDep,
    provider: ScreeningAccountProvider,
) -> Any:
    """Return this carrier's *provider* screening account. Never the password."""
    account = await get_screening_account(db, client.id, provider)
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_NOT_CONFIGURED_DETAIL.format(provider=provider.value),
        )
    return ScreeningAccountRead(**public_view(account))


@router.put(
    "/{provider}",
    response_model=ScreeningAccountRead,
    dependencies=[Depends(require_carrier_permission("credentials.manage"))],
    operation_id="upsert_screening_account",
)
async def upsert_screening_account_route(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    provider: ScreeningAccountProvider,
    payload: ScreeningAccountUpsert,
) -> Any:
    """Create or update this carrier's *provider* screening account.

    A second call for the same ``(client_id, provider)`` updates the existing
    row rather than creating a second one — the unique constraint is never hit
    from this route. Omitting ``password`` keeps the stored secret.
    """
    try:
        account = await upsert_screening_account(
            db,
            client_id=client.id,
            provider=provider,
            account_number=payload.account_number,
            username=payload.username,
            password=payload.password,
            actor_id=current_user.id,
        )
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    logger.info(
        "screening_account_upserted_via_api",
        client_id=client.id,
        provider=provider.value,
        user_id=current_user.id,
    )

    if provider == ScreeningAccountProvider.starpoint:
        await _lift_starpoint_login_cooldown(client.id)

    return ScreeningAccountRead(**public_view(account))


async def _lift_starpoint_login_cooldown(client_id: int) -> None:
    """Newly saved credentials are a new login attempt, not a retry of the
    one the breaker is guarding against — lift it so the carrier can test
    (and order) straight away instead of waiting out the window on a
    password they have already corrected. Best-effort: a Redis hiccup here
    must not fail the save that just committed."""
    try:
        from fleetmule_core.integrations.starpoint.client import (
            clear_login_cooldown,
        )
    except ImportError:  # pragma: no cover - older fleetmule-core pin
        return

    redis = _get_redis_client()
    if redis is None:
        return
    try:
        if await clear_login_cooldown(redis, client_id):
            logger.info(
                "screening_account_login_cooldown_lifted",
                client_id=client_id,
                provider=ScreeningAccountProvider.starpoint.value,
            )
    except Exception:
        logger.warning(
            "screening_account_login_cooldown_lift_failed",
            client_id=client_id,
            exc_info=True,
        )
    finally:
        await redis.aclose()


@router.delete(
    "/{provider}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("credentials.manage"))],
    operation_id="delete_screening_account",
)
async def delete_screening_account_route(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    provider: ScreeningAccountProvider,
) -> None:
    """Delete this carrier's *provider* screening account, if any."""
    deleted = await delete_screening_account(db, client.id, provider)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_NOT_CONFIGURED_DETAIL.format(provider=provider.value),
        )
    logger.info(
        "screening_account_deleted_via_api",
        client_id=client.id,
        provider=provider.value,
        user_id=current_user.id,
    )


@router.post(
    "/{provider}/test-login",
    response_model=ScreeningAccountTestLoginRead,
    dependencies=[Depends(require_carrier_permission("credentials.manage"))],
    operation_id="test_screening_account_login",
)
@limiter.limit(lambda: get_settings().SCREENING_RATE_LIMIT_TEST_LOGIN)
async def test_screening_account_login(
    request: Request,  # noqa: ARG001 — required by the rate limiter's key func
    db: AsyncSessionDep,
    client: ClientDep,
    provider: ScreeningAccountProvider,
) -> Any:
    """Run a live login against the vendor portal and record the outcome.

    Never returns the portal's raw HTML or an exception string, and never logs
    the submitted password — only ``StarpointClient``'s own user-facing
    failure summary. The stored password is never re-typed here: this route
    exercises the credential already on file.
    """
    if provider != ScreeningAccountProvider.starpoint:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Live test-login is not supported for provider '{provider.value}'.",
        )

    account = await get_screening_account(db, client.id, provider)
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_NOT_CONFIGURED_DETAIL.format(provider=provider.value),
        )

    settings = get_settings()
    capsolver_api_key = settings.CAPSOLVER_API_KEY.get_secret_value().strip()
    if not capsolver_api_key:
        return ScreeningAccountTestLoginRead(
            success=False,
            message="CAPTCHA solving is not configured on this deployment",
            category="captcha_not_configured",
        )

    redis = _get_redis_client()
    try:
        try:
            starpoint_client = await _build_starpoint_client(
                db, client.id, capsolver_api_key=capsolver_api_key, redis=redis
            )
        except ScreeningAccountError as exc:
            return ScreeningAccountTestLoginRead(
                success=False, message=exc.message, category="account_not_configured"
            )

        try:
            await starpoint_client.login()
        except StarpointOperationError as exc:
            summary = exc.summary
            if summary.category == "login_cooldown":
                # The circuit breaker against an unknown lockout policy is
                # open — answer 429 with the remaining wait, not a login
                # failure. No attempt reached the portal, so nothing is
                # recorded against the account's status.
                retry_after = (summary.evidence or {}).get("retry_after_seconds")
                headers = {"Retry-After": str(retry_after)} if retry_after else None
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=summary.detail,
                    headers=headers,
                ) from exc

            invalid_credentials = summary.category == "invalid_credentials"
            await record_login_failure(
                db,
                account,
                message=summary.detail,
                invalid_credentials=invalid_credentials,
            )
            logger.info(
                "screening_account_test_login_failed",
                client_id=client.id,
                provider=provider.value,
                category=summary.category,
            )
            return ScreeningAccountTestLoginRead(
                success=False, message=summary.detail, category=summary.category
            )

        await record_login_success(db, account)
        logger.info(
            "screening_account_test_login_succeeded",
            client_id=client.id,
            provider=provider.value,
        )
    finally:
        if redis is not None:
            await redis.aclose()

    return ScreeningAccountTestLoginRead(
        success=True,
        message=f"Signed in to {provider.value} successfully.",
        category=None,
    )


@router.get(
    "/{provider}/status",
    response_model=ScreeningAccountStatusRead,
    dependencies=[Depends(require_carrier_permission("credentials.view"))],
    tags=["agent:compliance"],
    operation_id="get_screening_account_status",
    openapi_extra=agent_brief(
        "Says whether the screening integration (Starpoint MVR) is set up and connected: keys entered, last login, fix. Never returns the password.",
    ),
)
async def get_screening_account_status(
    db: AsyncSessionDep,
    client: ClientDep,
    provider: ScreeningAccountProvider,
) -> Any:
    """Agent-safe status card: whether this carrier has a usable *provider*
    account, and whether it needs attention. Never the account's secret."""
    account = await get_screening_account(db, client.id, provider)
    if account is None:
        return ScreeningAccountStatusRead(
            configured=False,
            status=None,
            last_login_at=None,
            verified_at=None,
            suggested_action=(
                f"Add your {provider.value} customer number, username and "
                "password under Settings → Integrations → Screening."
            ),
        )

    configured = await screening_account_configured(db, client.id, provider)
    suggested_action: str | None = None
    if not configured or account.last_error:
        suggested_action = (
            f"Test the {provider.value} login under Settings → Integrations → "
            "Screening."
        )

    return ScreeningAccountStatusRead(
        configured=configured,
        status=account.status.value,
        last_login_at=account.last_login_at,
        verified_at=account.verified_at,
        suggested_action=suggested_action,
    )
