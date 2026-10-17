import asyncio
import tomllib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fleetmule_core.db.session import AsyncSessionPool
from fleetmule_core.rbac.seed import seed_rbac_v2
from fleetmule_core.services.docs.system_templates import sync_system_templates
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from starlette.middleware.sessions import SessionMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from src.agents_setup import configure_agents, is_agents_configured
from src.api.agent_action import AGENT_ACTIONS_IN_CORE
from src.api.errors import (
    bounded_path_ids,
    database_error_handler,
    unhandled_exception_handler,
)
from src.api.v1.api import api_router
from src.api.v1.endpoints.auth import limiter as auth_limiter
from src.core.observability import setup_observability
from src.core.security import TokenPurpose, signing_key
from src.db import init_db
from src.middleware import AccessLogMiddleware, RBACCacheMiddleware, RequestIDMiddleware
from src.middleware.audit_middleware import AuditMiddleware
from src.middleware.body_size import BodySizeLimitMiddleware
from src.middleware.security_headers import SecurityHeadersMiddleware
from src.routes.admin_bot import router as admin_bot_router
from src.settings import get_settings
from src.telemetry import API_SERVICE, flush_telemetry, init_telemetry

# Re-exported for backward compatibility — `is_agents_configured` used to live
# on this module.  New code should import directly from `src.agents_setup`.
__all__ = ["app", "is_agents_configured"]

# Read the canonical version from pyproject.toml so the API, OpenAPI docs, and
# the root health endpoint all report the same value automatically.
_PROJECT_DIR = Path(__file__).resolve().parent.parent
try:
    with (_PROJECT_DIR / "pyproject.toml").open("rb") as _f:
        _APP_VERSION: str = tomllib.load(_f)["project"]["version"]
except (FileNotFoundError, KeyError):
    _APP_VERSION = "unknown"


async def _configure_unifiedchat(app: FastAPI) -> None:
    """Initialise the UnifiedChat subsystem and attach it to ``app.state``.

    Called once at lifespan startup.  No-op when APP_UNIFIEDCHAT_ENABLED is
    False so the feature is fully inert in deployments that don't use it (no
    third-party webhook registrations, no Redis connection churn).

    Registers AgentMail / Telegram / Twilio webhooks, upserts the platform's
    primary inbox, then wires up the event dispatcher against Redis + Celery
    and stores the handles on ``app.state`` for request-time access.
    """
    s = get_settings()
    if not s.UNIFIEDCHAT_ENABLED:
        logger.info("unifiedchat_disabled", reason="APP_UNIFIEDCHAT_ENABLED=false")
        return

    from src.bootstrap.uc_initialize import uc_initialize  # noqa: PLC0415

    await uc_initialize()

    # Let core send a carrier's PEV / insurance mail through that carrier's own
    # inbox. Registered only when UnifiedChat is on — without it there are no
    # carrier inboxes and core correctly falls back to the global mailbox.
    from src.services.unifiedchat_service import compliance_channel  # noqa: PLC0415

    compliance_channel.register()

    # And let core's winter-chain outreach message drivers from that inbox.
    from src.services.unifiedchat_service import (  # noqa: PLC0415
        driver_outreach_channel,
    )

    driver_outreach_channel.register()

    from redis.asyncio import Redis as AsyncRedis  # noqa: PLC0415

    from src.events.dispatcher import UcEventDispatcher  # noqa: PLC0415
    from src.events.listeners import register_listeners  # noqa: PLC0415
    from src.workers.celery_app import app as celery_app  # noqa: PLC0415

    _uc_session_factory = AsyncSessionPool
    _uc_redis = AsyncRedis.from_url(s.REDIS_URL or "redis://localhost:6379")
    _uc_dispatcher = UcEventDispatcher(
        redis=_uc_redis,
        db_session_factory=_uc_session_factory,
        celery=celery_app,
    )
    register_listeners(_uc_dispatcher)

    app.state.unifiedchat_redis = _uc_redis
    app.state.unifiedchat_db_session = _uc_session_factory
    app.state.unifiedchat_dispatcher = _uc_dispatcher


def _configure_medstop_session_cache(app: FastAPI) -> None:
    """Wire a shared async Redis client for MedStop bearer session caching."""
    from fleetmule_core.integrations.medstop.auth import (
        configure_shared_medstop_session_cache,
    )
    from fleetmule_core.integrations.medstop.session_cache import MedStopSessionCache

    redis_url = settings.REDIS_URL
    if not redis_url:
        logger.info("medstop_session_cache_disabled", reason="REDIS_URL unset")
        return

    if hasattr(app.state, "unifiedchat_redis"):
        redis = app.state.unifiedchat_redis
    else:
        from redis.asyncio import Redis as AsyncRedis  # noqa: PLC0415

        redis = AsyncRedis.from_url(redis_url)
        app.state.medstop_redis = redis

    configure_shared_medstop_session_cache(MedStopSessionCache(redis))
    logger.info("medstop_session_cache_configured")


settings = get_settings()

setup_observability()
logger = structlog.get_logger()
logger.info("settings_loaded", env=settings.ENV)

# Populated at module load time after `app` is created (see bottom of file).
# lifespan() references this global — by the time it is *called* (at server
# startup), the variable is already set to the FastMCP server instance.
_mcp_server: Any = None

# Populated at module load time after `app` is created (see bottom of file).
# The lifespan function references this global — by the time it is *called*
# (at server startup), the variable is already set to the FastMCP ASGI app.
_mcp_http_app: Any = None

# Readiness gate: set to True only after the full lifespan startup sequence
# completes.  The /health endpoint returns 503 until this flips, preventing
# load balancers from routing traffic before DB seeding, RBAC setup, and
# UnifiedChat initialization are done.
_ready: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Compose FastMCP's lifespan with ours so that StreamableHTTPSessionManager
    # is initialised before the API begins serving requests.
    # _mcp_http_app is resolved from module globals at call time (not at
    # definition time), which is why the sentinel pattern works here.
    async with _mcp_http_app.lifespan(app):
        logger.info("application_startup")
        # Telemetry first and independent of chat config: configure_agents()
        # bails out in three cases and used to be the only Logfire entry point.
        init_telemetry(API_SERVICE)
        agents_ok = configure_agents()

        # Probe providers to seed the health tracker so build_model() ranks
        # unhealthy providers last in fallback chains (same pattern as tgbot).
        if agents_ok:
            try:
                from fleetmule_agents import current_config  # noqa: PLC0415
                from fleetmule_agents.core.model_factory import (  # noqa: PLC0415
                    ModelFactoryError,
                    probe_providers,
                )

                probe_results = await probe_providers(current_config())
                logger.info("provider_probe_startup", results=probe_results)
            except ModelFactoryError as exc:
                # All providers broken — chat feature will degrade but
                # the rest of the API still works.
                logger.error(
                    "provider_probe_all_failed",
                    error=str(exc),
                    exc_info=True,
                )
            except Exception:
                logger.warning("provider_probe_unexpected_error", exc_info=True)

        await init_db()

        # Seed RBAC permissions and roles (idempotent)
        async with AsyncSessionPool() as db:
            await seed_rbac_v2(db)

            _templates_dir = Path(__file__).parent / "templates" / "system"
            await sync_system_templates(db, templates_dir=_templates_dir)

            # Ensure initial admin user exists (idempotent, all environments)
            if settings.INITIAL_ADMIN_EMAIL:
                from src.bootstrap.data_seeder import ensure_initial_admin

                await ensure_initial_admin(db, settings.INITIAL_ADMIN_EMAIL)

            # Backfill/normalize the system automations (compliance scan,
            # FMCSA auto-sync, Document Analysis, Daily Brief) for existing
            # carriers (idempotent, all environments).
            from src.bootstrap.data_seeder import (
                ensure_system_automations_for_existing_carriers,
            )

            await ensure_system_automations_for_existing_carriers(db)

            # P4R-02: close "order failed" tasks opened for flagged (not failed)
            # screening results. Idempotent; a failure must not block startup.
            from src.services.order_failed_cleanup import (
                close_misfired_order_failed_tasks,
            )

            try:
                await close_misfired_order_failed_tasks(db)
                await db.commit()
            except Exception:
                await db.rollback()
                logger.warning("order_failed_cleanup_failed", exc_info=True)

            # Close "fetch inventory" runs nothing is executing any more. A
            # deploy both creates them (workers are killed mid-run) and is when
            # an operator expects a stuck portal to come back: until the run is
            # closed the card sits on "Queued…"/"Cancelling…" and every new
            # fetch for that portal is refused as a duplicate. The beat sweeper
            # does this on a timer; doing it here too means recovery doesn't
            # wait on beat, or on beat being healthy at all.
            from src.services.permit_fetch_service import sweep_stale_fetches

            try:
                closed = await sweep_stale_fetches(db)
                if closed:
                    logger.info(
                        "permit_stale_fetches_closed_at_startup",
                        count=len(closed),
                        fetch_ids=[f.id for f, _ in closed],
                    )
            except Exception:
                # Never let housekeeping keep the API from coming up.
                logger.warning("permit_stale_fetch_cleanup_failed", exc_info=True)

            if settings.DEBUG_SEED_DEV_DUMMY_DATA:
                from sqlalchemy.exc import IntegrityError

                from src.bootstrap.data_seeder import seed_dev_data

                try:
                    await seed_dev_data(db)
                except IntegrityError:
                    await db.rollback()
                    logger.info(
                        "seed_dev_data_conflict",
                        message="Dummy data seed conflicted with another worker",
                    )

        # Force SMS service init so webhook auto-registration runs at startup
        from fleetmule_core.integrations.sms import get_sms_service

        get_sms_service()

        # Auto-register the Stripe subscription webhook endpoint (idempotent,
        # best-effort — only when the subscription feature is enabled and
        # Stripe + a public APP_API_BASE_URL are set).
        if settings.SUBSCRIPTION_ENABLED:
            from src.services.stripe_webhook_registration import (
                ensure_stripe_webhook_registered,
            )

            await ensure_stripe_webhook_registered()
        else:
            logger.info(
                "subscription_disabled",
                reason="APP_SUBSCRIPTION_ENABLED=false",
            )

        await _configure_unifiedchat(app)
        _configure_medstop_session_cache(app)

        global _ready  # noqa: PLW0603
        _ready = True
        logger.info("application_ready")

        yield

        logger.info("application_shutdown")

        from fleetmule_core.integrations.medstop.auth import (  # noqa: PLC0415
            aclose_medstop_http_client,
        )

        await aclose_medstop_http_client()

        # Close UnifiedChat Redis connection
        if hasattr(app.state, "unifiedchat_redis"):
            await app.state.unifiedchat_redis.aclose()
        elif hasattr(app.state, "medstop_redis"):
            await app.state.medstop_redis.aclose()

        from src.services.chat.molly import reset_molly  # noqa: PLC0415

        reset_molly()

        flush_telemetry()


app = FastAPI(
    version=_APP_VERSION,
    # 422 for an integer path id no row can have, before any route dependency
    # runs (see ``src/api/errors.py``).
    dependencies=[Depends(bounded_path_ids)],
    docs_url="/docs" if settings.ENABLE_DOCS else None,
    redoc_url="/redoc" if settings.ENABLE_DOCS else None,
    openapi_url="/openapi.json" if settings.ENABLE_DOCS else None,
    lifespan=lifespan,
    # PERF-001: disable trailing-slash 307 redirects that double API round trips.
    # The frontend sends requests without trailing slashes; Starlette's default
    # redirect_slashes=True issues a 307 → extra CORS preflight → 2-4x latency.
    # See docs/issues/perf-001-trailing-slash-redirect-storm.md for full analysis.
    ### redirect_slashes=False,
    # CRITICAL!!! READ THIS: ^^^ This was (redirect_slashes) commented out
    # intentionally, due to awaiting frontend changes.
    # The frontend app WILL BREAK if we set redirect_slashes=False before
    # making changes in frontend app, fleetmule-web.
    # So, do NOT touch this parameter!!!
)

# Register slowapi state and exception handler for auth endpoint rate limiting
# (audit issue #6 — brute-force protection on login / OAuth routes).
app.state.limiter = auth_limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
# A value Postgres refuses answers 400, and an unhandled exception is logged
# where Logfire sees it; neither response carries exception text (ENG-1045).
app.add_exception_handler(DBAPIError, database_error_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)

# The agent policy gate, added before every other middleware so it runs
# innermost: after request ids, access logging and the RBAC cache are in place,
# and nearest the routes whose declarations it reads. A request it holds answers
# 409 and never reaches AuditMiddleware's 2xx path.
if AGENT_ACTIONS_IN_CORE:
    from src.middleware.agent_policy import AgentPolicyMiddleware  # noqa: E402

    app.add_middleware(AgentPolicyMiddleware)

# Fields a route says an agent may not send (``server_owned=`` on its
# ``agent_action``). Added after the policy gate so it wraps it: a write that
# names a field it may not is refused with a 422 before it can be proposed for
# approval. Not behind AGENT_ACTIONS_IN_CORE — it needs nothing from core.
from src.middleware.agent_input import AgentInputMiddleware  # noqa: E402

app.add_middleware(AgentInputMiddleware)

# Outside everything that reads a body (the agent policy records one, the
# agent-input check parses one), inside CORS so a browser sees the 413 rather
# than a CORS failure.
app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.MAX_REQUEST_BODY_BYTES)

app.add_middleware(
    SessionMiddleware,
    secret_key=signing_key(TokenPurpose.SESSION_COOKIE, settings),
    https_only=settings.ENV == "prod",  # Set to False only for local localhost dev
    same_site="lax",  # Crucial for OAuth redirects
)

cors_origins = [
    o
    for o in (
        *[origin.strip() for origin in settings.CORS_ORIGINS.split(",")],
        settings.FRONTEND_BASE_URL,
    )
    if o  # Filter out empty strings from unset CORS_ORIGINS
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID", "Accept"],
    expose_headers=["Content-Disposition", "X-Request-ID"],
)

app.add_middleware(AccessLogMiddleware)
# AuditMiddleware sits inside AccessLogMiddleware so that structlog contextvars
# (request_id, user_id, user_email) are already bound when we read them after
# the response is produced.  Fire-and-forget background task writes AuditLog
# entries for successful (2xx) POST/PATCH/PUT/DELETE on carrier-nested routes.
app.add_middleware(AuditMiddleware)
app.add_middleware(RequestIDMiddleware)

app.add_middleware(SecurityHeadersMiddleware)

# Parse PROXY_TRUSTED_HOSTS into the format ProxyHeadersMiddleware expects:
# a single "*" string, or a list of IP/CIDR strings.
_raw_trusted = settings.PROXY_TRUSTED_HOSTS.strip()
_trusted_hosts: str | list[str] = (
    "*"
    if _raw_trusted == "*"
    else [h.strip() for h in _raw_trusted.split(",") if h.strip()]
)
app.add_middleware(ProxyHeadersMiddleware, trusted_hosts=_trusted_hosts)
# RBV2.4: Per-request RBAC permission-cache lifecycle middleware.
# Must be added AFTER the other middleware so it wraps them correctly
# (Starlette processes middleware in reverse insertion order).
app.add_middleware(RBACCacheMiddleware)

app.include_router(api_router, prefix="/api/v1")
app.include_router(
    admin_bot_router,
    prefix="/api/v1/admin/bot",
    tags=["admin_bot"],
)


# ── Chat feature routers ──────────────────────────────────────────────────────
# Always registered so the routes exist in tests even when CHAT_ENABLED=False.
# Each endpoint checks the feature flag at request time via the
# require_chat_enabled dependency defined in src/routes/chat.py, returning 404
# when the feature is disabled.
from src.routes.chat import (  # noqa: E402
    conversation_router,
    global_chat_router,
    global_conversation_router,
    preferences_router,
)

app.include_router(
    conversation_router,
    prefix="/api/v1/carriers/{client_id}/chat/conversations",
    tags=["chat"],
)
app.include_router(
    global_chat_router,
    prefix="/api/v1/chat",
    tags=["chat"],
)
app.include_router(
    global_conversation_router,
    prefix="/api/v1/chat",
    tags=["chat"],
)
app.include_router(
    preferences_router,
    prefix="/api/v1/users/me",
    tags=["chat"],
)

# Pagination: auto-injects page/size query params into all Page[T] endpoints
from fastapi_pagination import add_pagination  # noqa: E402

add_pagination(app)

from fastmcp import FastMCP  # noqa: E402

# ── MCP server: OAuth 2.1 (Claude Desktop) + bot API key (agent-tgbot) ──
#
# When MCP_BASE_URL is set, OAuth 2.1 via Google is enabled for Claude Desktop
# users.  We wrap the GoogleProvider in MultiAuth so that the BotTokenVerifier
# is also tried — this allows the Telegram agent-tgbot to authenticate with
# signed synthetic bearer tokens (injected by BotApiKeyAuthMiddleware below).
#
# When MCP_BASE_URL is not set (local dev / no OAuth), _mcp_auth is None and
# the MCP server is unauthenticated.  BotApiKeyAuthMiddleware is still applied
# but produces no-op pass-through for requests without bot headers.
from src.mcp.bot_auth_middleware import (  # noqa: E402
    BotApiKeyAuthMiddleware,
    BotTokenVerifier,
)


def _build_mcp_auth(settings):
    """Build the MCP auth provider, or ``None`` when OAuth is not configured."""
    if not settings.MCP_BASE_URL:
        return None

    from fastmcp.server.auth.auth import MultiAuth
    from fastmcp.server.auth.providers.google import GoogleProvider
    from key_value.aio.stores.redis import RedisStore
    from redis.asyncio import Redis as AsyncRedis

    # Use Redis-backed client storage so OAuth client registrations are shared
    # across all ECS task instances.  Without this, registration lands on Task A
    # while the browser's /authorize request may hit Task B (via ALB round-robin),
    # which returns 400 "Unregistered" because its in-memory dict is empty.
    #
    # IMPORTANT: build the client ourselves via `Redis.from_url()` and inject it
    # with `client=` rather than passing `url=` directly to `RedisStore`.
    # RedisStore's `url=` path (`_create_redis_client_from_url`) parses out
    # host/port/user/pass but never inspects the URL scheme, so a `rediss://`
    # URL silently connects in plaintext and hangs forever against a TLS-only
    # endpoint (e.g. ElastiCache with transit encryption enabled). `Redis.from_url()`
    # handles `rediss://` correctly. Explicit socket timeouts also make
    # `/mcp/register` and `/mcp/authorize` fail fast (5xx) instead of hanging
    # indefinitely when Redis is unreachable.
    #
    # decode_responses=True is REQUIRED: py-key-value-aio's RedisStore reads
    # via `client.get()` and does `isinstance(redis_response, str)` before
    # deserializing (key_value/aio/stores/redis/store.py::_get_managed_entry).
    # Without decode_responses, redis-py returns raw `bytes`, that isinstance
    # check always fails, and RedisStore._get_managed_entry silently returns
    # None — so get_client() never finds a client that register_client() just
    # wrote (the write path doesn't care about str vs bytes, only the read
    # path does), producing "Client ID '<id>' is not registered with this
    # server" on every /mcp/authorize call even though the key exists in Redis.
    _mcp_redis_client = AsyncRedis.from_url(
        settings.REDIS_URL or "redis://localhost:6379/0",
        socket_connect_timeout=5,
        socket_timeout=5,
        decode_responses=True,
    )
    _mcp_client_storage = RedisStore(
        client=_mcp_redis_client,
        default_collection="mcp_oauth_clients",
    )

    _google_provider = GoogleProvider(
        client_id=settings.GOOGLE_CLIENT_ID,
        client_secret=settings.GOOGLE_CLIENT_SECRET.get_secret_value(),
        base_url=f"{settings.MCP_BASE_URL}{settings.MCP_PATH}",
        # issuer_url must match base_url so that RFC 8414 §3.3 is satisfied:
        # the protected-resource metadata advertises
        #   authorization_servers: ["{MCP_BASE_URL}{MCP_PATH}"]
        # and FastMCP registers the AS discovery doc at
        #   /.well-known/oauth-authorization-server/mcp   (path-aware form)
        # with issuer == base_url == "{MCP_BASE_URL}{MCP_PATH}".
        # Using MCP_BASE_URL (root) here causes a mismatch — the protected-resource
        # doc points to the root issuer but the AS metadata doc (also served at root)
        # declares issuer = base_url (.../mcp), which strict clients (Claude.ai) reject.
        issuer_url=f"{settings.MCP_BASE_URL}{settings.MCP_PATH}",
        required_scopes=["openid", "https://www.googleapis.com/auth/userinfo.email"],
        # Not a ``signing_key`` purpose: FastMCP derives its own key from this
        # under a salt of its own, and its tokens carry their own audience.
        # Changing the input would sign every connected MCP client out.
        jwt_signing_key=settings.SECRET_KEY.get_secret_value(),
        require_authorization_consent=True,
        client_storage=_mcp_client_storage,
    )
    return MultiAuth(
        server=_google_provider,
        verifiers=[
            BotTokenVerifier(
                bot_api_key=settings.BOT_API_KEY.get_secret_value(),
                legacy_accepted=settings.MCP_LEGACY_BOT_TOKEN_ACCEPTED,
            )
        ],
    )


_mcp_auth = _build_mcp_auth(settings)

from src.mcp import file_bridge  # noqa: E402

# Build the MCP ASGI app and store in the module global that lifespan references.
# Must be done AFTER all routes are registered (from_fastapi discovers routes at
# call time) and BEFORE the server starts (lifespan reads this global on startup).
#
# httpx event hook: the OpenAPI proxy inside from_fastapi builds an internal
# httpx.AsyncClient with an ASGITransport that routes MCP tool calls back into
# the same FastAPI app.  fastmcp strips the Authorization header by default, so
# those internal calls arrive without credentials → get_current_user returns
# 401.  forward_bot_auth_to_internal_call recovers the bot's sub + surface from
# the MCP AccessToken (or falls back to decoding the raw JWT) and injects the
# Path 2 shared-secret headers so _resolve_user_by_surface can resolve the user.
from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call  # noqa: E402

# The file-bridge hooks turn a JSON tool call into the multipart form an
# upload route expects, and release the staged upload once it succeeded —
# see src/mcp/file_bridge.py. They act only on requests to multipart routes.
_file_bridge = file_bridge.FileBridge()
_mcp_server = FastMCP.from_fastapi(
    app,
    name="Fleetmule MCP",
    auth=_mcp_auth,
    httpx_client_kwargs={
        "event_hooks": {
            "request": [
                forward_bot_auth_to_internal_call,
                _file_bridge.rewrite_multipart_request,
            ],
            "response": [file_bridge.release_consumed_uploads],
        },
    },
)

from fastmcp.server.transforms import Visibility  # noqa: E402

from src.mcp.logging_middleware import ToolCallLoggingMiddleware  # noqa: E402
from src.mcp.tag_filter import TagFilter  # noqa: E402

_mcp_server.add_middleware(ToolCallLoggingMiddleware(mode=settings.MCP_USAGE_TRACKING))
# Before TagFilter: create_upload_link carries an agent: tag, so it is exposed
# exactly when the rest of the agent surface is.
_file_bridge.install(_mcp_server)
# A route is exposed as an MCP tool iff at least one of its tags matches a
# configured prefix (production: {"agent:"}). Everything else is hidden.
TagFilter(allow_tag_prefixes=settings.MCP_ALLOW_TAG_PREFIXES).apply_to_server(
    _mcp_server
)
# After TagFilter, so it overrides the tag reveal: the presign flow hands an MCP
# client a storage form it cannot post to. create_upload_link replaces it.
_mcp_server.add_transform(Visibility(False, names=set(file_bridge.PRESIGN_FLOW_TOOLS)))
# path="/" places the Streamable HTTP endpoint at the root of the mounted sub-app.
# Default is "/mcp" (full URL: {MCP_PATH}/mcp), but we want {MCP_PATH}/ so that
# MCPServerStreamableHTTP clients can connect to just settings.MCP_SERVER_URL.
#
# stateless_http drops per-session transports: no session ID is issued and no
# state is pinned to the serving process, so a deploy no longer strands live
# connectors on a task that has gone away. Safe here because every tool is a
# request/response proxy over a REST route — nothing uses server-initiated
# messages, subscriptions, progress reporting or SSE resumability. A tool that
# needs one of those is what would make this worth revisiting.
#
# The handshake still advertises `logging` and `listChanged`, which are
# FastMCP defaults and would need the GET stream this mode declines. Inert
# either way: the tool, prompt and resource lists are built from routes at
# import and never change, so nothing here has a notification to send.
_mcp_http_app = _mcp_server.http_app(
    path="/",
    stateless_http=True,
)  # sets module global used in lifespan

# ---------------------------------------------------------------------------
# MCP middleware stack — correct ordering (outermost → innermost):
#
#   usage_tracking → rate_limit → origin → aud → bot_auth
#                 → session_binding → mcp_app
#
# Rationale:
#   usage_tracking — outermost so it observes every non-2xx (including 429
#                    from rate_limit) and skips 2xx / tool-call rows that
#                    the in-band ToolCallLoggingMiddleware already wrote.
#   rate_limit  — blocks pre-auth flooding by IP/sub before any expensive
#                 work is done.
#   origin      — browsers cannot manipulate headers; reject bad Origin early.
#   aud         — inspects the *real* incoming Authorization header before
#                 bot_auth has had a chance to replace it with a synthetic JWT,
#                 so the aud check sees the original Google OAuth token.
#   bot_auth    — mints a synthetic JWT for legacy/bot header paths.
#   session_binding — now sees the synthetic JWT's sub when needed, and runs
#                     inside bot_auth so it always operates on a normalised
#                     bearer token.
#   mcp_app     — innermost: FastMCP's Starlette app with BearerAuthBackend.
# ---------------------------------------------------------------------------

# P5.5 — Session → client_id binding (innermost auth layer).
# Intended to bind each Mcp-Session-Id to one client_id and reject requests
# that cross tenants. It cannot do that here, because no request on this
# surface carries the client_id it keys on — see the "Scope" section of
# src/mcp/session_binding.py. Left wired because it returns before reaching
# Redis and so costs nothing, and because the replacement is a different
# design rather than a config change; the startup warning below keeps an
# operator from reading `enforce` here and inferring a live protection.
from src.mcp.session_binding import MCPSessionClientBindingMiddleware  # noqa: E402

_mcp_http_app_with_session_binding = MCPSessionClientBindingMiddleware(
    _mcp_http_app,
    mode=settings.MCP_SESSION_CLIENT_BINDING,
    session_ttl_seconds=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
)

if settings.MCP_SESSION_CLIENT_BINDING != "off":
    logger.warning(
        "mcp.session_binding.inert",
        configured_mode=settings.MCP_SESSION_CLIENT_BINDING,
        reason=(
            "no request on this surface carries both an Mcp-Session-Id and an "
            "explicit client_id; tenant separation here comes from RBAC"
        ),
        remedy="set APP_MCP_SESSION_CLIENT_BINDING=off, or make the check in-band",
    )

# Wrap the MCP ASGI app with BotApiKeyAuthMiddleware so that the Telegram
# agent-tgbot can authenticate with X-Bot-Api-Key + X-Telegram-User-Id
# headers even when OAuth 2.1 is enabled for Claude Desktop users.
# The middleware converts valid bot headers into signed synthetic bearer
# tokens that BotTokenVerifier (registered in MultiAuth above) then accepts.
# bot_auth sits *outside* session_binding so the synthetic JWT is visible to
# session_binding on the inward pass.
_mcp_http_app_with_bot_auth = BotApiKeyAuthMiddleware(
    _mcp_http_app_with_session_binding,
    bot_api_key=settings.BOT_API_KEY.get_secret_value(),
    legacy_accepted=settings.MCP_LEGACY_BOT_TOKEN_ACCEPTED,
    token_ttl_seconds=settings.MCP_TOKEN_TTL_SECONDS,
)

# P5.3 — RFC 8707 audience binding.
# Validates the ``aud`` claim on the *real* incoming Authorization header —
# must sit *outside* bot_auth so it sees the original token, not the synthetic
# JWT minted by BotApiKeyAuthMiddleware.  Mode is controlled by MCP_STRICT_AUD
# (off | log_only | enforce).  Default is log_only.
from src.mcp.aud_binding_middleware import (  # noqa: E402
    AudBindingMiddleware,
    compute_default_expected_aud,
)

# MCP_EXPECTED_AUD defaults to None in settings (see SecuritySettings) and,
# until now, was never set in any environment — every mcp_aud_observed log
# line showed expected_aud=null. That is NOT a missing secret: the audience
# FastMCP's OAuthProxy mints into tokens is fully derivable from the already
# -public MCP_BASE_URL + MCP_PATH settings (see compute_default_expected_aud
# docstring for the exact derivation, verified against production log
# output). An explicit MCP_EXPECTED_AUD always overrides this default.
_mcp_expected_aud = settings.MCP_EXPECTED_AUD
if _mcp_expected_aud is None and settings.MCP_BASE_URL:
    _mcp_expected_aud = compute_default_expected_aud(
        settings.MCP_BASE_URL, settings.MCP_PATH
    )
    logger.info(
        "mcp_expected_aud_defaulted",
        expected_aud=_mcp_expected_aud,
        reason="APP_MCP_EXPECTED_AUD unset; derived from MCP_BASE_URL + MCP_PATH",
    )

_mcp_http_app_with_aud = AudBindingMiddleware(
    _mcp_http_app_with_bot_auth,
    mode=settings.MCP_STRICT_AUD,
    expected_aud=_mcp_expected_aud,
)

# P5.2 — Origin header validation (DNS-rebinding / CSRF protection).
# Browsers cannot forge Origin — reject early before any auth work.  Mode is
# controlled by MCP_VALIDATE_ORIGIN (off | log_only | enforce).  Default is
# log_only — observe real Origin values for 48 h, then enforce.
from src.mcp.origin_middleware import MCPOriginMiddleware  # noqa: E402
from src.mcp.rate_limit_middleware import MCPRateLimitMiddleware  # noqa: E402

_mcp_http_app_with_origin = MCPOriginMiddleware(
    _mcp_http_app_with_aud,
    mode=settings.MCP_VALIDATE_ORIGIN,
    allowlist=settings.MCP_ORIGIN_ALLOWLIST,
)

# P5.6 — Rate limiting on the MCP sub-app (outermost layer so that it fires
# before auth, counting unauthenticated requests by IP as a defence against
# pre-auth flooding while still keying authenticated requests by user_id).
_mcp_http_app_with_rate_limit = MCPRateLimitMiddleware(
    _mcp_http_app_with_origin,
    mode=settings.MCP_RATE_LIMIT_MODE,
    limit_string=settings.MCP_RATE_LIMIT,
    redis_url=settings.REDIS_URL,
)

# Issue #308 — MCP usage tracking (outermost, so it observes 429s from
# rate_limit and every other non-2xx below).  Fire-and-forget writes into
# mcp_tool_usage; the in-band ToolCallLoggingMiddleware handles success and
# tool_error paths and marks the scope so this middleware skips them.
from src.mcp.usage_tracking_middleware import (  # noqa: E402
    MCPUsageTrackingMiddleware,
)

_mcp_http_app_with_usage_tracking = MCPUsageTrackingMiddleware(
    _mcp_http_app_with_rate_limit,
    mode=settings.MCP_USAGE_TRACKING,
)
app.mount(settings.MCP_PATH, _mcp_http_app_with_usage_tracking)

# Serve the bare mount path (e.g. "/mcp", no trailing slash) without a 307
# redirect. Starlette's Mount only matches "{MCP_PATH}/..." — a request to
# the bare path falls through to Router.redirect_slashes and gets a genuine
# 307 to "{MCP_PATH}/". That round trip is where we traced a recurring prod
# failure: initialize succeeds, the client's very next call hits the bare
# path, 307s, and the retried request comes back "Session not found" (404)
# even though the session is still live in StreamableHTTPSessionManager
# (proven by a subsequent request on the same session succeeding moments
# later) — some caller in the fleet isn't faithfully replaying the
# Mcp-Session-Id header (or the full request) across that redirect. We can't
# fix the client, and redirect_slashes cannot be disabled globally (breaks
# the frontend — see the warning on the FastAPI() constructor above). So we
# register an explicit Route for the exact bare path that rewrites the ASGI
# scope in-process (the same transformation Mount applies) and dispatches
# straight into the *same* wrapped app instance — same session manager, same
# session dict, zero extra round trips, nothing for a client to drop.
from starlette.routing import Route  # noqa: E402

from src.mcp.bare_path_shim import MCPBarePathShim  # noqa: E402

app.routes.insert(
    0,
    Route(
        settings.MCP_PATH,
        endpoint=MCPBarePathShim(_mcp_http_app_with_usage_tracking, settings.MCP_PATH),
        # methods=None: let the wrapped app decide (mirrors Mount, which
        # never restricts methods at the routing layer either).
        methods=None,
    ),
)

# RFC 9728 / RFC 8414: OAuth discovery routes (/.well-known/*) must be served at the
# root of the domain, not inside the mounted sub-app.  FastMCP provides a helper that
# returns these routes — we insert them at the top of the parent app's route list so
# they are matched before other routes.
# See: https://gofastmcp.com/deployment/http#mounting-authenticated-servers
if _mcp_auth:
    for route in _mcp_auth.get_well_known_routes(mcp_path="/"):
        app.routes.insert(0, route)


@app.get("/")
async def root():
    """
    Root endpoint returning API information.
    """
    return {
        "message": "Fleetmule API",
        "docs": "/docs",
        "version": app.version,
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint for container orchestration.
    Used by AWS ECS, Kubernetes, or load balancers to verify service health.

    Returns 503 while the lifespan startup sequence is still running
    (DB seeding, RBAC setup, UnifiedChat init).  After startup completes,
    returns version and database connectivity status so operators can
    distinguish a healthy API from one that boots but can't reach Postgres.
    """
    if not _ready:
        return JSONResponse(
            status_code=503,
            content={
                "status": "starting",
                "version": app.version,
                "detail": "Lifespan startup in progress",
            },
        )

    # Hard-bound the DB probe: this route is the ALB health check and must
    # answer within its own deadline regardless of pool state. A slow or
    # starved DB reports "degraded" (still 200) instead of blocking until
    # the ALB times out and ECS kills the task.
    async def _db_probe() -> None:
        async with AsyncSessionPool() as db:
            conn = await db.connection()
            await conn.execute(text("SELECT 1"))

    db_ok = True
    try:
        await asyncio.wait_for(_db_probe(), timeout=2.0)
    except Exception:
        db_ok = False

    status = "healthy" if db_ok else "degraded"
    return {
        "status": status,
        "version": app.version,
        "db": "ok" if db_ok else "unreachable",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
    )
