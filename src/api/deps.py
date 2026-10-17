from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Annotated, Any, NamedTuple

import jwt
import structlog
from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from fleetmule_core.db.session import get_db
from fleetmule_core.exceptions import InactiveUser, NotFound, PermissionDenied
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.credential import ClientCredential
from fleetmule_core.models.document import EntityDocument
from fleetmule_core.models.document_template import DocumentTemplate
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.fleet_maintenance import DVIRReport, PMSchedule, WorkOrder
from fleetmule_core.models.insurance_contact import InsuranceContact
from fleetmule_core.models.permit import PermitRunSource, VehiclePermit
from fleetmule_core.models.subtask import Subtask
from fleetmule_core.models.task import Task
from fleetmule_core.models.task_attachment import TaskAttachment
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.services import client_service, user_service
from sqlalchemy import distinct
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.crud.user import find_user_by_email
from src.mcp.bot_auth_middleware import ALLOWED_SURFACES, _verify_mcp_jwt
from src.settings import Settings, get_settings
from src.utils.secret_compare import secrets_equal

# ── In-process MCP identity injection ─────────────────────────────────────────
# Set by InProcessMCPTransport via the hook configured in _configure_agents.
# When set, get_current_user and get_db return the injected values instead
# of performing JWT auth / opening a new session.
#
# This is the CORRECT replacement for the previous app.dependency_overrides
# approach, which mutated module-scoped state and bled across concurrent
# real HTTP requests on the same FastAPI app.
_inproc_identity: ContextVar[tuple[Any, Any] | None] = ContextVar(
    "fleetmule_inproc_identity", default=None
)


@asynccontextmanager
async def set_inproc_identity(user: Any, db: Any) -> AsyncIterator[None]:
    """Bind (user, db) to the current async context for in-process MCP tool calls.

    Used by ``fleetmule_agents.core.transports.inproc.InProcessMCPTransport``
    via the ``inproc_context_hook`` config field.  The bound identity is
    visible only in the coroutine that entered this context manager (and any
    coroutines it awaits) — it does NOT leak to concurrent real HTTP requests.

    On exit, the previous value is restored (normally None for real HTTP
    requests, but nested inproc calls are supported if ever needed).

    .. note::
        The ``db`` argument is accepted to preserve the ``fleetmule-agents``
        contract (``inproc_context_hook(user, db)``) but is intentionally
        **not used** by ``get_db()`` — every MCP tool call opens its own
        fresh session from ``AsyncSessionPool``.  Reusing the chat request's
        session caused ``asyncpg.InterfaceError: cannot perform operation:
        another operation is in progress`` because asyncpg does not allow
        concurrent operations on a single connection.  Only the ``user`` leg
        is consumed (by ``get_current_user`` Path 0).
    """
    token = _inproc_identity.set((user, db))
    try:
        yield
    finally:
        _inproc_identity.reset(token)


#: Whether this request's bearer access token carries the ``mfa`` claim, for the
#: admin gates below. ``None`` when the request did not authenticate with one —
#: in-process tools, the bot key, MCP OAuth — and those paths are left as they
#: were. ``get_current_user`` sets it on entry, so a value from an earlier
#: request in the same context (one test driving several) never survives.
_bearer_mfa: ContextVar[bool | None] = ContextVar("fleetmule_bearer_mfa", default=None)

PLATFORM_ADMIN_ROLES = (SystemRoleEnum.super_admin, SystemRoleEnum.admin)

#: fm-web reads ``code`` to send the person back to sign in with their code.
MFA_REQUIRED_DETAIL = {
    "code": "mfa_required",
    "message": "Sign in again with your two-factor code to use admin features.",
}


def admin_mfa_missing(user: User) -> bool:
    """Is *user* an admin on a bearer token minted without a second factor?

    Such a token predates 2FA being required of admins, was issued before the
    account became one, or was minted for an agent-action replay.
    """
    return user.role in PLATFORM_ADMIN_ROLES and _bearer_mfa.get() is False


AsyncSessionDep = Annotated[AsyncSession, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings)]

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login", auto_error=False)
TokenDep = Annotated[str | None, Depends(oauth2_scheme)]

logger = structlog.get_logger(__name__)


async def get_current_user(
    db: AsyncSessionDep,
    token: TokenDep,
    settings: SettingsDep,
    x_fleetmule_user_id: str | None = Header(default=None, alias="X-Fleetmule-User-Id"),
    x_telegram_user_id: str | None = Header(default=None, alias="X-Telegram-User-Id"),
    x_bot_api_key: str | None = Header(default=None, alias="X-Bot-Api-Key"),
    x_fleetmule_surface: str | None = Header(default=None, alias="X-Fleetmule-Surface"),
) -> User:
    """
    Validates the JWT token and returns the current user from the DB.

    Auth paths (checked in order):

    Path 0 — In-process MCP short-circuit: when ``set_inproc_identity()`` has
        been entered in the calling chain, re-fetch the user by id against
        the **current** (fresh) session — do NOT return the injected User
        instance directly, because it is bound to ChatService's own session
        and cannot be attached to the new tool-call session without raising
        ``InvalidRequestError: Object is already attached to session X
        (this is Y)``.  The injected User is used only as an id source,
        identical to how Path 1 (JWT) uses ``sub`` → ``User.find``.

    Path 1 — Standard JWT bearer (web REST).

    Path 2 — Bot/back-channel MCP auth via shared secret + user-id headers.
        Accepts both the new ``X-Fleetmule-User-Id`` header and the legacy
        ``X-Telegram-User-Id`` alias (while MCP_LEGACY_BOT_TOKEN_ACCEPTED is
        True).  Surface resolution:
            - ``tgbot`` / ``tgbot_legacy``: look up by ``users.telegram_chat_id``.
            - All other surfaces: look up by ``users.id`` (integer PK).
        The ``isdigit()`` numeric-id fallback is intentionally removed — a
        numeric user-id is only valid for surfaces that explicitly use it (e.g.
        ``web_chat``).

    Path 3 — FastMCP OAuth (Claude Desktop): resolve user from the FastMCP
        AccessToken ContextVar populated by BotTokenVerifier or the
        GoogleProvider.  For bot JWTs, ``sub`` carries the external user id and
        ``surface`` determines the lookup strategy.  For OAuth, ``email``
        is used as before.
    """
    # Path 0: In-process MCP short-circuit — when set_inproc_identity() has
    # been entered in the calling chain, re-fetch the user against the
    # CURRENT (fresh) session using the injected user's id.  We cannot
    # return the injected User instance directly because it is still bound
    # to ChatService's original session; SQLAlchemy raises
    #     InvalidRequestError: Object '<User at 0x...>' is already
    #     attached to session '12' (this is '13')
    # as soon as the tool handler tries to do anything that would attach
    # the user to the new session (e.g. /users/me's last_active_at save).
    #
    # This is safe because the injected user was already authenticated at
    # the boundary of ChatService._run, so using its .id as the lookup key
    # cannot escalate auth.  We still check is_active here to match Path 1.
    _bearer_mfa.set(None)
    inproc = _inproc_identity.get()
    if inproc is not None:
        injected_user, _injected_db = inproc
        injected_id = getattr(injected_user, "id", None)
        if injected_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Inproc identity missing user id",
            )
        user = await user_service.find_by_id(db, int(injected_id))
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Inproc user not found or inactive",
            )
        return user

    # Path 1: JWT auth flow
    if token:
        credentials_exception = HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

        try:
            # Get secret (handling Pydantic SecretStr if necessary)
            secret = settings.SECRET_KEY
            if hasattr(secret, "get_secret_value"):
                secret = secret.get_secret_value()

            payload = jwt.decode(token, secret, algorithms=[settings.ALGORITHM])

            # Reject tokens that are not access tokens (e.g. MFA step-up tokens
            # with type="mfa").  Without this check an MFA token — which proves
            # only that the password step passed — could be submitted as a full
            # bearer token, bypassing the second authentication factor entirely.
            if payload.get("type") != "access":
                raise credentials_exception

            user_id: str = payload.get("sub")
            if user_id is None:
                raise credentials_exception

        except Exception:
            logger.debug("jwt_decode_error", exc_info=True)
            raise credentials_exception from None

        user = await user_service.find_by_id(db, int(user_id))

        if user is None:
            raise credentials_exception

        _bearer_mfa.set(payload.get("mfa") is True)
        structlog.contextvars.bind_contextvars(user_id=user.id, user_email=user.email)
        return user

    # Path 2: bot/back-channel MCP auth — shared secret + caller-provided user ID.
    #
    # Prefer the new X-Fleetmule-User-Id header; fall back to the legacy
    # X-Telegram-User-Id alias when MCP_LEGACY_BOT_TOKEN_ACCEPTED is True.
    effective_user_id = x_fleetmule_user_id
    legacy_telegram_header = False
    if not effective_user_id and x_telegram_user_id:
        if settings.MCP_LEGACY_BOT_TOKEN_ACCEPTED:
            effective_user_id = x_telegram_user_id
            legacy_telegram_header = True
        else:
            # Legacy header present but compat is disabled — ignore it; fall
            # through to Path 3 / unauthenticated error.
            pass

    if effective_user_id and x_bot_api_key:
        # Use constant-time comparison to prevent timing attacks when
        # checking the shared bot API key.
        if not secrets_equal(x_bot_api_key, settings.BOT_API_KEY.get_secret_value()):
            logger.warning("bot_auth_invalid_key")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid bot API key",
            )

        if legacy_telegram_header:
            logger.warning(
                "deprecated_bot_token_used",
                legacy_bot_token=True,
                sub=effective_user_id,
                reason="deprecated_telegram_user_id_header",
            )

        # Determine surface for user lookup routing.
        # X-Fleetmule-Surface header is preferred; absent in legacy mode →
        # default to "tgbot_legacy".
        surface = x_fleetmule_surface or "tgbot_legacy"

        # Defense in depth: validate surface against the allowlist before
        # passing caller-controlled input to _resolve_user_by_surface.
        if surface not in ALLOWED_SURFACES:
            logger.warning(
                "agents_rest_auth.invalid_surface",
                surface=surface,
                sub=effective_user_id,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid surface",
            )

        user = await _resolve_user_by_surface(db, effective_user_id, surface)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="No Fleetmule account linked to this identifier",
            )
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is inactive",
            )
        structlog.contextvars.bind_contextvars(
            user_id=user.id,
            surface=surface,
            auth_method="agents_rest",  # Tier-2 stateless REST call via bot headers
        )
        # Structured log so operators can monitor agent-acted-as-user REST calls
        # separately from MCP calls (auth_method="mcp_bot_jwt").
        logger.info(
            "agents_rest_auth_resolved",
            user_id=user.id,
            surface=surface,
            external_user_id=effective_user_id,
        )
        return user

    # Path 3: MCP OAuth / bot JWT — resolve user from FastMCP AccessToken
    # ContextVar populated by BotTokenVerifier or the GoogleProvider.
    try:
        from fastmcp.server.dependencies import get_access_token as _mcp_get_token

        mcp_token = _mcp_get_token()
        if mcp_token and mcp_token.claims:
            # Bot JWT path: BotTokenVerifier populated sub + surface claims.
            sub = mcp_token.claims.get("sub")
            surface = mcp_token.claims.get("surface")
            if sub and surface:
                # Defense-in-depth: re-validate surface against the allowlist
                # even though BotTokenVerifier already checked it.  An
                # attacker-controlled value must not reach _resolve_user_by_surface.
                if surface not in ALLOWED_SURFACES:
                    logger.warning(
                        "mcp.surface_claim.invalid_in_deps",
                        surface=surface,
                        sub=sub,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="invalid surface claim",
                        headers={"WWW-Authenticate": "Bearer"},
                    )
                user = await _resolve_user_by_surface(db, sub, surface)
                if user and user.is_active:
                    structlog.contextvars.bind_contextvars(
                        user_id=user.id,
                        surface=surface,
                        auth_method="mcp_bot_jwt",
                    )
                    return user

            # OAuth path (Claude Desktop / Google): use email claim.
            email = mcp_token.claims.get("email")
            if email:
                user = await find_user_by_email(db, email)
                if user and user.is_active:
                    structlog.contextvars.bind_contextvars(
                        user_id=user.id,
                        user_email=user.email,
                        auth_method="mcp_oauth",
                    )
                    return user
    except ImportError:
        pass  # MCP auth module not installed — expected in non-MCP deployments
    except RuntimeError as exc:
        logger.debug("mcp_oauth_verification_failed", error=str(exc))

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _resolve_user_by_surface(
    db,
    user_id_str: str,
    surface: str,
) -> "User | None":
    """Resolve a User from an external user-id string based on the calling surface.

    Surface routing:
    - ``telegram`` / ``tgbot`` / ``tgbot_legacy``: look up by ``users.telegram_chat_id``.
    - All other surfaces (e.g. ``web_chat``): look up by ``users.id`` (integer PK).

    The legacy ``isdigit()`` numeric-fallback that silently crossed identity
    domains is intentionally absent.  A numeric telegram id that collides with
    a web user.id will NOT resolve to the wrong user.
    """
    if surface in ("tgbot", "tgbot_legacy", "telegram"):
        return await user_service.find_by_telegram_id(db, user_id_str)

    # All other surfaces: user_id_str must be an integer PK.
    if not user_id_str.isdigit():
        logger.warning(
            "mcp_user_resolution_invalid_id",
            surface=surface,
            user_id=user_id_str,
        )
        return None
    return await user_service.find_by_id(db, int(user_id_str))


async def get_current_active_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """
    Ensures the user is not only authenticated but also active.

    Delegates to user_service.require_active and translates InactiveUser →
    HTTP 401 so frontend auth interceptors treat deactivation the same as
    an expired/invalid token — clearing the cached session and redirecting
    to the login screen on the victim's next request.
    """
    try:
        return await user_service.require_active(current_user)
    except InactiveUser as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Inactive user",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except NotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Inactive user",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


async def get_current_inactive_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """
    Ensures the user is authenticated and NOT active.
    """
    if current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Active user"
        )
    return current_user


CurrentAnyUser = Annotated[User, Depends(get_current_user)]
CurrentUser = Annotated[User, Depends(get_current_active_user)]
CurrentInactiveUser = Annotated[User, Depends(get_current_inactive_user)]


async def get_current_user_id(token: TokenDep, settings: SettingsDep) -> int:
    """Resolve the caller's user id from the JWT alone — no DB session.

    For high-frequency endpoints that only need to know *who* is calling
    (e.g. the voice presence heartbeat, which touches nothing but Redis).
    Same JWT validation as ``get_current_user`` Path 1, but never opens a
    pooled DB connection. Trade-off: no ``is_active`` re-check — a
    deactivated user is cut off by any other endpoint's 401 within the
    access-token TTL, so only use this where that window is acceptable.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not token:
        raise credentials_exception

    try:
        secret = settings.SECRET_KEY
        if hasattr(secret, "get_secret_value"):
            secret = secret.get_secret_value()

        payload = jwt.decode(token, secret, algorithms=[settings.ALGORITHM])

        # Same guard as get_current_user: reject non-access tokens (e.g.
        # MFA step-up tokens) so this path can't bypass the second factor.
        if payload.get("type") != "access":
            raise credentials_exception

        sub = payload.get("sub")
        if sub is None:
            raise credentials_exception
        user_id = int(sub)
    except HTTPException:
        raise
    except Exception:
        logger.debug("jwt_decode_error", exc_info=True)
        raise credentials_exception from None

    structlog.contextvars.bind_contextvars(user_id=user_id)
    return user_id


CurrentUserId = Annotated[int, Depends(get_current_user_id)]


async def authenticate_request(request: Request) -> User:
    """Authenticate a request from its ``Authorization: Bearer`` header.

    Used by the UnifiedChat media-proxy endpoints (attachments, call
    recordings).  Browser media tags (``<img>``/``<audio>``/``<video>``) can't
    set an Authorization header, so the SPA fetches the bytes via ``fetch()``
    (which can) and renders them from an object URL — this keeps the credential
    in the header and out of the URL, where it would otherwise leak into access
    logs, browser history and Referer.  Called directly rather than wired as a
    ``Depends`` because it manages its own DB session.
    """
    settings_obj = get_settings()
    auth_header = request.headers.get("Authorization", "")
    resolved_token = auth_header.removeprefix("Bearer ").strip() or None
    if not resolved_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)

    db_gen = get_db()
    db = await db_gen.__anext__()
    try:
        user = await get_current_user(
            db=db,
            token=resolved_token,
            settings=settings_obj,
            x_fleetmule_user_id=None,
            x_telegram_user_id=None,
            x_bot_api_key=None,
            x_fleetmule_surface=None,
        )
        return await get_current_active_user(current_user=user)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED) from exc
    finally:
        try:
            await db_gen.__anext__()
        except StopAsyncIteration:
            pass


async def get_request_source(
    x_bot_api_key: str | None = Header(default=None, alias="X-Bot-Api-Key"),
) -> PermitRunSource:
    """Which surface placed this request, for the audit trail on a permit run.

    Lives beside the authentication that reads the same header rather than in
    the endpoint, so the two cannot drift apart.

    Reading the header is not a second authentication decision. An endpoint
    body only runs once every dependency has resolved, and ``get_current_user``
    rejects a request whose bot key is present and wrong — so any request that
    reaches a caller of this value is one authentication already accepted. The
    argument does not rest on which dependency resolves first, which FastAPI
    does not promise.

    Two known limits, both benign because nothing branches on the result — it
    is recorded and displayed, never used to decide what a request may do, so
    a wrong answer mislabels a row rather than authorizing anything. An MCP
    client holding a bearer token (Claude Desktop) reads as ``web``, since that
    path carries no distinguishing header. And the vocabulary is borrowed from
    the permit domain because a permit run is its only consumer; a second one
    should promote the enum somewhere neutral rather than widen this.
    """
    return PermitRunSource.agent if x_bot_api_key else PermitRunSource.web


RequestSource = Annotated[PermitRunSource, Depends(get_request_source)]


# ──────────────────────────────────────────────
# Permission enforcement dependencies
# ──────────────────────────────────────────────


async def get_admin_user(current_user: CurrentUser, db: AsyncSessionDep) -> User:
    """
    Dependency that ensures the user is an admin or super_admin.
    Reads from the denormalized system_role column.
    """
    if current_user.role not in PLATFORM_ADMIN_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    if admin_mfa_missing(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=MFA_REQUIRED_DETAIL
        )
    return current_user


AdminUser = Annotated[User, Depends(get_admin_user)]


async def get_super_admin_user(current_user: CurrentUser) -> User:
    """Dependency that ensures the user is a super_admin."""
    if current_user.role != SystemRoleEnum.super_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Super admin access required",
        )
    if admin_mfa_missing(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=MFA_REQUIRED_DETAIL
        )
    return current_user


SuperAdminUser = Annotated[User, Depends(get_super_admin_user)]


def require_signed_bot_token(surface: str) -> Callable:
    """Returns a FastAPI dependency that enforces a valid MCP JWT with the given surface.

    The JWT must be:
    - Signed with ``settings.BOT_API_KEY`` (HS256).
    - Audience ``"fleetmule-mcp"`` and issuer in ``{"fleetmule-agents", "fleetmule-tgbot"}``.
    - Not expired.
    - Carrying a ``surface`` claim equal to the ``surface`` argument.

    Raises:
        401 — missing/invalid/expired JWT.
        403 — JWT is valid but ``surface`` claim does not match.
    """

    async def _dep(
        token: str | None = Depends(oauth2_scheme),
    ) -> dict:
        if not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Not authenticated",
                headers={"WWW-Authenticate": "Bearer"},
            )
        # Resolve settings at request time so test fixtures can override BOT_API_KEY.
        bot_api_key = get_settings().BOT_API_KEY.get_secret_value()
        payload = _verify_mcp_jwt(token, bot_api_key)
        if payload is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if payload.get("surface") != surface:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Wrong surface",
            )
        structlog.contextvars.bind_contextvars(
            mcp_sub=payload.get("sub"),
            mcp_jti=payload.get("jti"),
            mcp_surface=payload.get("surface"),
        )
        return payload

    return _dep


async def get_client(
    client_id: int, current_user: CurrentUser, db: AsyncSessionDep
) -> Client:
    """Dependency for ensuring client access.

    All users — including super_admin and admin — must have explicit
    ``user_carrier_roles`` membership to access a carrier.  Delegates to
    ``client_service.resolve_for_user`` which verifies membership.

    Translates domain exceptions to HTTP responses:
    - NotFound       → 404 with an actionable MCP-friendly message
    - PermissionDenied → 403
    """
    try:
        return await client_service.resolve_for_user(db, current_user, hint=client_id)
    except NotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Client with id={client_id} does not exist. "
                "Call list_clients_api_v1_clients first to discover valid "
                "client ids."
            ),
        ) from exc
    except PermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this client",
        ) from exc


ClientDep = Annotated[Client, Depends(get_client)]


async def get_carrier(
    carrier_id: int, current_user: CurrentUser, db: AsyncSessionDep
) -> Client:
    """RBV2.4 dependency: resolves a carrier (client) by ``carrier_id`` path param.

    Semantically identical to ``get_client`` but reads the renamed path
    parameter ``carrier_id`` so handlers mounted at ``/carriers/{carrier_id}``
    work correctly.  Service-layer calls still use the ``client_id`` kwarg name
    per policy §8 (renamed in RBV2.7).

    All users — including super_admin and admin — must have explicit
    ``user_carrier_roles`` membership to access a carrier.  No admin bypass.
    """
    try:
        return await client_service.resolve_for_user(db, current_user, hint=carrier_id)
    except NotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Carrier with id={carrier_id} does not exist. "
                "Call list_carriers first to discover valid carrier ids."
            ),
        ) from exc
    except PermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this carrier",
        ) from exc


CarrierDep = Annotated[Client, Depends(get_carrier)]


async def _carrier_driver(
    db: AsyncSession, client: Client, driver_id: int, *, not_found: str
) -> Driver:
    """The driver row ``driver_id`` names, if it belongs to ``client``; else 404.

    ``not_found`` is the 404 detail, naming the record the route addresses: a
    model reads it, and "Driver not found" for a candidate names the wrong one.
    """
    driver = await Driver.find(db, driver_id)
    if driver is None or driver.client_id != client.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=not_found)
    return driver


# Candidates and drivers are one table, but each route family gets its own
# dependency naming only the id its path carries. A single dependency taking
# both names as optional parameters published the other one as a query
# parameter on every route — ``driver_id`` beside ``{candidate_id}`` and the
# reverse — and a ``driver_id`` sent that way overrode the candidate in the
# path. The agent tool manifest is generated from that schema, so the model was
# offered two ids for one record and sometimes chose the one that fills no path
# (ENG-684).
#
# The split is of parameter names only. Neither dependency reads
# ``status``, so ``CandidateDep`` resolves a hired driver's id and
# ``DriverDep`` a lead's, exactly as the single dependency did.
async def get_driver(
    client: ClientDep,
    db: AsyncSessionDep,
    driver_id: int,
) -> Driver:
    """The ``{driver_id}`` record of a driver route, scoped to the carrier."""
    return await _carrier_driver(db, client, driver_id, not_found="Driver not found")


DriverDep = Annotated[Driver, Depends(get_driver)]


async def get_candidate(
    client: ClientDep,
    db: AsyncSessionDep,
    candidate_id: int,
) -> Driver:
    """The ``{candidate_id}`` record of a candidate route, scoped to the carrier."""
    return await _carrier_driver(
        db, client, candidate_id, not_found="Candidate not found"
    )


CandidateDep = Annotated[Driver, Depends(get_candidate)]


async def get_vehicle(
    client: ClientDep,
    db: AsyncSessionDep,
    vehicle_id: int,
) -> Vehicle:
    """Dependency for ensuring vehicle exists and belongs to client."""
    vehicle = await _carrier_vehicle(db, client, vehicle_id)
    if vehicle.archived_at is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Vehicle is archived"
        )
    return vehicle


VehicleDep = Annotated[Vehicle, Depends(get_vehicle)]


async def get_carrier_vehicle(
    client: ClientDep,
    db: AsyncSessionDep,
    vehicle_id: int,
) -> Vehicle:
    """Dependency for a vehicle of the client's, archived or not."""
    return await _carrier_vehicle(db, client, vehicle_id)


#: ``VehicleDep`` without its archived refusal: for reads, which an archived
#: vehicle's page makes (the Archived tab and a driver's assignment history
#: link to it), and for ending an assignment, which is how a driver is taken
#: off an archived unit.
CarrierVehicleDep = Annotated[Vehicle, Depends(get_carrier_vehicle)]


async def _carrier_vehicle(
    db: AsyncSession, client: Client, vehicle_id: int
) -> Vehicle:
    """The vehicle ``vehicle_id`` names, if it belongs to ``client``; else 404.

    Shared by ``VehicleDep``, which then refuses an archived vehicle, and
    ``CarrierVehicleDep``, which does not.
    """
    vehicle = await Vehicle.find(db, vehicle_id)
    if vehicle is None or vehicle.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Vehicle not found"
        )
    return vehicle


async def get_document(
    client: ClientDep, db: AsyncSessionDep, document_id: int
) -> EntityDocument:
    """Dependency for ensuring document exists and belongs to client."""
    document = await EntityDocument.find(db, document_id)
    if document is None or document.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return document


DocumentDep = Annotated[EntityDocument, Depends(get_document)]


async def get_task(
    client: ClientDep,
    db: AsyncSessionDep,
    task_id: int,
) -> Task:
    """Dependency for ensuring task exists and belongs to client."""
    task = await Task.find(db, task_id)
    if task is None or task.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Task not found"
        )
    return task


TaskDep = Annotated[Task, Depends(get_task)]


async def get_task_attachment(
    task: TaskDep,
    db: AsyncSessionDep,
    attachment_id: int,
) -> TaskAttachment:
    """Dependency for ensuring task attachment exists and belongs to the task."""
    attachment = await TaskAttachment.find(db, attachment_id)
    if attachment is None or attachment.task_id != task.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found"
        )
    return attachment


TaskAttachmentDep = Annotated[TaskAttachment, Depends(get_task_attachment)]


async def get_subtask(
    task: TaskDep,
    db: AsyncSessionDep,
    subtask_id: int,
) -> Subtask:
    """Dependency for ensuring subtask exists and belongs to the task."""
    subtask = await Subtask.find(db, subtask_id)
    if subtask is None or subtask.task_id != task.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Subtask not found"
        )
    return subtask


SubtaskDep = Annotated[Subtask, Depends(get_subtask)]


async def get_credential(
    client: ClientDep,
    db: AsyncSessionDep,
    credential_id: int,
) -> ClientCredential:
    """Dependency for ensuring credential exists and belongs to client."""
    credential = await ClientCredential.find(db, credential_id)
    if credential is None or credential.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credential not found"
        )
    return credential


CredentialDep = Annotated[ClientCredential, Depends(get_credential)]


# ──────────────────────────────────────────────
# Fleet Maintenance dependencies
# ──────────────────────────────────────────────


async def get_pm_schedule(
    client: ClientDep,
    db: AsyncSessionDep,
    vehicle_id: int,
    pm_schedule_id: int,
) -> PMSchedule:
    """Dependency for ensuring PM schedule exists and belongs to the path's vehicle."""
    # Not VehicleDep: its archived-vehicle refusal would stop update and delete,
    # which worked on an archived vehicle before this checked the vehicle at all,
    # leaving its schedules removable only by restoring the vehicle first.
    vehicle = await _carrier_vehicle(db, client, vehicle_id)
    schedule = await PMSchedule.find(db, pm_schedule_id)
    if (
        schedule is None
        or schedule.client_id != vehicle.client_id
        or schedule.vehicle_id != vehicle.id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="PM schedule not found on this vehicle",
        )
    return schedule


PMScheduleDep = Annotated[PMSchedule, Depends(get_pm_schedule)]


async def get_work_order(
    client: ClientDep,
    db: AsyncSessionDep,
    work_order_id: int,
) -> WorkOrder:
    """Dependency for ensuring work order exists and belongs to client."""
    wo = await WorkOrder.find(db, work_order_id)
    if wo is None or wo.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Work order not found",
        )
    return wo


WorkOrderDep = Annotated[WorkOrder, Depends(get_work_order)]


async def get_dvir_report(
    client: ClientDep,
    db: AsyncSessionDep,
    dvir_id: int,
) -> DVIRReport:
    """Dependency for ensuring DVIR report exists and belongs to client."""
    dvir = await DVIRReport.find(db, dvir_id)
    if dvir is None or dvir.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="DVIR report not found",
        )
    return dvir


DVIRReportDep = Annotated[DVIRReport, Depends(get_dvir_report)]


# ──────────────────────────────────────────────
# Insurance Contact dependency
# ──────────────────────────────────────────────


async def get_insurance_contact(
    client: ClientDep,
    db: AsyncSessionDep,
    contact_id: int,
) -> InsuranceContact:
    """Dependency for ensuring insurance contact exists and belongs to client."""
    contact = await InsuranceContact.find(db, contact_id)
    if contact is None or contact.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Insurance contact not found",
        )
    return contact


InsuranceContactDep = Annotated[InsuranceContact, Depends(get_insurance_contact)]


# ──────────────────────────────────────────────
# Permit dependency
# ──────────────────────────────────────────────


async def get_permit(
    permit_id: int,
    db: AsyncSessionDep,
    client: ClientDep,
) -> VehiclePermit:
    """Dependency for ensuring permit exists and belongs to client."""
    permit = await VehiclePermit.find(db, permit_id)
    if not permit or permit.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Permit not found"
        )
    return permit


PermitDep = Annotated[VehiclePermit, Depends(get_permit)]


# ──────────────────────────────────────────────
# Document Template dependency
# ──────────────────────────────────────────────


async def get_document_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
) -> DocumentTemplate:
    """Dependency for ensuring document template exists.

    Does NOT filter by client_id since templates can be global.
    """
    template = await DocumentTemplate.find(db, template_id)
    if template is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document template not found",
        )
    return template


DocumentTemplateDep = Annotated[DocumentTemplate, Depends(get_document_template)]


# ──────────────────────────────────────────────
# UnifiedChat dependencies
# ──────────────────────────────────────────────


async def get_uc_dispatcher(request: Request):
    """Return the UnifiedChat event dispatcher stored on app state, or None when disabled."""
    return getattr(request.app.state, "unifiedchat_dispatcher", None)


async def get_uc_redis(request: Request):
    """Return the UnifiedChat Redis client stored on app state, or None when disabled."""
    return getattr(request.app.state, "unifiedchat_redis", None)


async def get_uc_db(request: Request) -> AsyncSession:
    """Yield a DB session from the host's session factory stored on app state."""
    session_factory = getattr(request.app.state, "unifiedchat_db_session", None)
    if session_factory is None:
        yield None  # type: ignore[arg-type]
        return
    async with session_factory() as session:
        yield session


async def get_carrier_ids(
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> list[int]:
    """Resolve which carrier_ids the current user can access.

    All users (including admin/super_admin) must have explicit
    user_carrier_roles membership to access carrier data.  The admin bypass
    has been removed — carrier access is membership-only for everyone.

    Soft-deleted carriers are excluded: a ``user_carrier_roles`` row is never
    cleaned up when its carrier is soft-deleted, so without this filter a
    deleted carrier's id would stay in scope forever, leaking access (e.g.
    "phantom" notifications for a carrier the user can no longer see or open)
    — matching the ``Client.deleted_at.is_(None)`` pattern used by every
    other carrier-membership check (see ``deps/rbac.py``).

    Returns a list of carrier_ids the current user is a member of.
    An empty list means the user has no carrier memberships.
    """
    from fleetmule_core.models.user_carrier_role import UserCarrierRole
    from sqlmodel import select

    result = await db.execute(
        select(distinct(UserCarrierRole.carrier_id))
        .join(Client, Client.id == UserCarrierRole.carrier_id)
        .where(
            UserCarrierRole.user_id == current_user.id,
            Client.deleted_at.is_(None),
        )
    )
    return list(result.scalars().all())


CarrierScope = Annotated[list[int], Depends(get_carrier_ids)]


class UcScope(NamedTuple):
    """UnifiedChat carrier scope.

    - ``carrier_ids``: carriers the caller holds an explicit
      ``user_carrier_roles`` membership in.  Every user — including
      ``super_admin``/``admin`` — needs an explicit row to see a given
      carrier's UC rows; there is no implicit bypass for non-NULL carriers.

    - ``include_null``: whether the caller may also see UC rows whose
      ``carrier_id IS NULL`` (the platform primary inbox: contacts,
      conversations, inboxes, messages, attachments not yet attached to a
      carrier).  Only ``super_admin`` / ``admin`` get this.
    """

    carrier_ids: list[int]
    include_null: bool


async def get_uc_carrier_scope(
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> UcScope:
    """Resolve the UnifiedChat scope for the current user."""
    carrier_ids = await get_carrier_ids(current_user, db)
    include_null = current_user.role in (
        SystemRoleEnum.super_admin,
        SystemRoleEnum.admin,
    )
    return UcScope(carrier_ids=carrier_ids, include_null=include_null)


UcCarrierScope = Annotated[UcScope, Depends(get_uc_carrier_scope)]


def assert_in_uc_scope(scope: UcScope, carrier_id: int | None) -> None:
    """Raise 403 if ``carrier_id`` is outside the caller's UC scope.

    ``carrier_id IS NULL`` is allowed when ``scope.include_null`` is True
    (i.e. for ``super_admin``/``admin``).
    """
    if carrier_id is None:
        if not scope.include_null:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied",
            )
        return
    if carrier_id not in scope.carrier_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )


def uc_scope_filter(column, scope: UcScope):
    """Build a SQLAlchemy WHERE clause that restricts ``column`` to the
    caller's UC scope.  Returns ``None`` when the scope grants no access
    (no memberships and no NULL access) so the caller can short-circuit
    to an empty result.
    """
    import sqlalchemy as sa

    clauses = []
    if scope.carrier_ids:
        clauses.append(column.in_(scope.carrier_ids))
    if scope.include_null:
        clauses.append(column.is_(None))
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return sa.or_(*clauses)
