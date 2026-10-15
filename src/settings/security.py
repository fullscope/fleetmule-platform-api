import os
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings

_MIN_BOT_API_KEY_LENGTH = 32

# Environments where the BOT_API_KEY length is strictly enforced.
# In dev/test environments the validator is intentionally skipped so that
# developers can run the server locally without generating a full-length key.
_STRICT_ENVS = {"prod", "staging"}


class SecuritySettings(BaseSettings):
    SECRET_KEY: SecretStr = ""

    ALGORITHM: str = "HS256"
    # Default 7 days (10 080 min).  Override via APP_ACCESS_TOKEN_EXPIRE_MINUTES.
    # .env.example recommends 30 min; the long default exists for mobile/driver
    # app convenience but should be reduced once refresh-token rotation is added.
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7

    CORS_ORIGINS: str = ""

    ENCRYPTION_KEY: SecretStr = Field(
        SecretStr(""), validation_alias="APP_ENCRYPTION_KEY"
    )

    BOT_API_KEY: SecretStr = SecretStr("")

    MCP_PATH: str = "/mcp"
    MCP_BASE_URL: str = ""  # Public URL for MCP OAuth callbacks

    # MCP JWT token TTL in seconds (default 5 minutes).
    MCP_TOKEN_TTL_SECONDS: int = 300

    # Clock-skew leeway added to jwt.decode() for MCP tokens (seconds).
    # 30 seconds covers typical NTP drift between containers / AZs without
    # burning an unreasonable fraction of the 5-minute token lifetime.
    MCP_JWT_LEEWAY_SECONDS: int = 30

    # Phase 5 — External MCP hardening.
    #
    # All five observation flags below follow the Claude-safety rollout pattern:
    # ship behind ``log_only`` mode → observe 48h → flip to ``enforce``.
    #
    # NOTE: each field is declared ONCE here (the authoritative, documented
    # block).  A duplicate stub block that previously appeared above this
    # comment was removed to prevent Python from silently overriding defaults
    # (e.g. MCP_RATE_LIMIT "100/minute" → "120/minute").  See P0-5 fix.

    # ── Auth endpoint rate limits (audit issue #6) ───────────────────────────
    # Controls how many requests per minute individual IPs can make to the
    # login and OAuth endpoints.  The ProxyHeadersMiddleware resolves the real
    # client IP from X-Forwarded-For before these limits are evaluated.
    #
    # Override via env vars:
    #   APP_AUTH_RATE_LIMIT_LOGIN=5/minute   (default — brute-force protection)
    #   APP_AUTH_RATE_LIMIT_OAUTH=10/minute  (default — normal OAuth flow)
    AUTH_RATE_LIMIT_LOGIN: str = "5/minute"
    AUTH_RATE_LIMIT_OAUTH: str = "10/minute"

    # ── Per-account sign-in lock (ENG-1021) ──────────────────────────────────
    # The IP limit above stops one address; it does nothing against guesses at
    # one account spread over many. This one counts sign-in attempts per typed
    # address, and 2FA attempts per user, in Redis; a success clears the count. After LOGIN_FAILURE_LIMIT
    # attempts without a success inside LOGIN_FAILURE_WINDOW_SECONDS (from the
    # first), the next answers 429 until the window ends or the password is
    # reset. See services/login_throttle.py.
    #   APP_LOGIN_FAILURE_LIMIT=10
    #   APP_LOGIN_FAILURE_WINDOW_SECONDS=900
    LOGIN_FAILURE_LIMIT: int = Field(default=10, ge=1)
    LOGIN_FAILURE_WINDOW_SECONDS: int = Field(default=900, ge=60)

    # ── More counters on the same lock (ENG-1044) ───────────────────────────
    # Reset emails per typed address: past a limit forgot-password still
    # answers 202 and sends nothing. The first limit is per client address, so
    # a stranger asking for someone else's address cannot use up the owner's
    # allowance; the second is the ceiling for that address from all callers
    # together. Wrong bot keys per client address on the
    # Telegram token exchange: past the limit it answers 429, even to the right
    # key, until the window ends.
    #   APP_PASSWORD_RESET_EMAIL_LIMIT=3
    #   APP_PASSWORD_RESET_EMAIL_ADDRESS_LIMIT=10
    #   APP_PASSWORD_RESET_EMAIL_WINDOW_SECONDS=3600
    #   APP_BOT_KEY_FAILURE_LIMIT=10
    #   APP_BOT_KEY_FAILURE_WINDOW_SECONDS=3600
    PASSWORD_RESET_EMAIL_LIMIT: int = Field(default=3, ge=1)
    PASSWORD_RESET_EMAIL_ADDRESS_LIMIT: int = Field(default=10, ge=1)
    PASSWORD_RESET_EMAIL_WINDOW_SECONDS: int = Field(default=3600, ge=60)
    BOT_KEY_FAILURE_LIMIT: int = Field(default=10, ge=1)
    BOT_KEY_FAILURE_WINDOW_SECONDS: int = Field(default=3600, ge=60)

    # ── Screening-account live test-login (StarPoint, ticket 4) ─────────────
    # POST .../screening-accounts/{provider}/test-login is the only route that
    # exercises a live third-party portal login on a user's click. A real
    # vendor lockout policy is unknown, so this per-IP backstop caps how often
    # this side can attempt one — on top of, not instead of, the portal
    # client's own login-cooldown circuit breaker (StarpointConfig).
    #
    # Override via env var:
    #   APP_SCREENING_RATE_LIMIT_TEST_LOGIN=5/minute
    SCREENING_RATE_LIMIT_TEST_LOGIN: str = "5/minute"

    # ── Password reset (self-service "Forgot password" flow) ─────────────────
    # Gates POST /auth/forgot-password and POST /auth/reset-password.  When
    # False both endpoints return 404 so the feature appears absent, mirroring
    # ``require_unifiedchat_enabled`` / ``require_chat_enabled``.
    #
    # Enabled by default; set APP_PASSWORD_RESET_ENABLED=false to hide the flow.
    PASSWORD_RESET_ENABLED: bool = True

    # Lifetime of the signed reset token emailed to the user.  Kept short to
    # limit exposure if the reset email is intercepted.
    PASSWORD_RESET_TOKEN_EXPIRE_MINUTES: int = 30

    # ── Webhook endpoint rate limits ─────────────────────────────────────────
    # Per-IP limits for unauthenticated public webhook endpoints.  These
    # endpoints are called by external services (Checkr, TazWorks, Resend,
    # AgentPhone) so limits are set generously to avoid dropping legitimate
    # deliveries while still providing DoS protection.
    #
    # Override via env vars:
    #   APP_WEBHOOK_RATE_LIMIT=30/minute        (Checkr, TazWorks, Resend)
    #   APP_WEBHOOK_RATE_LIMIT_SMS=60/minute    (AgentPhone SMS — higher volume)
    #   APP_WEBHOOK_RATE_LIMIT_TELEMATICS=300/minute
    #   APP_WEBHOOK_RATE_LIMIT_TELEGRAM=150/minute
    #
    # Every limit here and below is counted once across all API tasks (the
    # shared store), so it is the true per-IP total. Each task used to count
    # alone, so a limit of N let a client through at up to N per task. The
    # three that real traffic reaches were raised from the 14 days of access
    # logs to ~2-4x the peak seen from one address; the rest peak far under
    # their limit (checked 2026-10-08, see CLAUDE.md "Rate limits").
    WEBHOOK_RATE_LIMIT: str = "30/minute"

    # Largest body a webhook route reads (src/utils/webhook_body.py). Provider
    # events are a few kilobytes; inbound email carries the message, inline
    # images and all, so its two routes get their own limit.
    #   APP_WEBHOOK_MAX_BODY_BYTES=1048576
    #   APP_WEBHOOK_EMAIL_MAX_BODY_BYTES=26214400
    WEBHOOK_MAX_BODY_BYTES: int = 1024 * 1024
    WEBHOOK_EMAIL_MAX_BODY_BYTES: int = 25 * 1024 * 1024
    WEBHOOK_RATE_LIMIT_SMS: str = "60/minute"
    # Telematics safety-event webhooks (Motive). A whole fleet's events land
    # on one endpoint and arrive in bursts, so the general 30/minute limit is
    # far too tight: a 429 is a 4xx, which puts Motive into a ~7-hour retry
    # ladder (1 min / 1 h / 6 h) and delays every event behind it.
    WEBHOOK_RATE_LIMIT_TELEMATICS: str = "300/minute"
    # Telegram delivers every bot user's message from one address, so the
    # general limit is one sender's budget for all of them: the peak seen was
    # 41/minute against 30. A 429 makes Telegram hold back later updates, which
    # arrive late for drivers.
    WEBHOOK_RATE_LIMIT_TELEGRAM: str = "150/minute"

    # ── Public application rate limits ──────────────────────────────────────
    # Per-IP limit for driver application form auto-save (PATCH fields).
    # Needs to be generous since the form auto-saves on each field blur.
    #
    # Override via env var:
    #   APP_PUBLIC_RATE_LIMIT_AUTOSAVE=60/minute
    PUBLIC_RATE_LIMIT_AUTOSAVE: str = "60/minute"

    # Per-IP limit for driver application final submissions (sign, consents).
    # Prevents automated abuse of the public application flow.
    #
    # Override via env var:
    #   APP_PUBLIC_RATE_LIMIT_SUBMIT=10/minute
    PUBLIC_RATE_LIMIT_SUBMIT: str = "10/minute"

    # Per-IP limit for the e-sign "preview PDF" render. It is a POST but not a
    # submission: a signer re-renders as they fill fields, and the peak seen from
    # one address was 19/minute against SUBMIT's 10 (which only held because
    # each task counted alone).
    #   APP_PUBLIC_RATE_LIMIT_PREVIEW=40/minute
    PUBLIC_RATE_LIMIT_PREVIEW: str = "40/minute"

    # Per-IP limit for creating a lead through a carrier's universal apply link
    # (POST /public/apply/start/{carrier_token}). Each call writes a driver row
    # and notifies the carrier's hiring roles, so it is tighter than a submit:
    # a real applicant starts once. The hourly ceiling is what stops a script
    # that paces itself under the per-minute one.
    #   APP_PUBLIC_RATE_LIMIT_APPLY_START=5/minute;20/hour
    PUBLIC_RATE_LIMIT_APPLY_START: str = "5/minute;20/hour"

    # Per-IP limit for the FMCSA carrier name-search autocomplete endpoint.
    # This is intentionally tighter than PUBLIC_RATE_LIMIT_AUTOSAVE: the
    # frontend fires a new upstream FMCSA lookup on every keystroke, and
    # FMCSA's name-search endpoint has been observed returning 504s under
    # rapid back-to-back queries for the same carrier name prefix. Keeping
    # this endpoint on its own (lower) budget caps backend-triggered request
    # volume to FMCSA without affecting other autosave fields.
    #
    # Override via env var:
    #   APP_PUBLIC_RATE_LIMIT_CARRIER_SEARCH=20/minute
    PUBLIC_RATE_LIMIT_CARRIER_SEARCH: str = "20/minute"

    # Per-IP limit for the public truck-binder inspector page (index, per-doc
    # view, merged PDF; peak seen 3/minute). Sized for how the page is actually used: one officer,
    # on one phone, paging through a dozen documents at a roadside stop — a
    # burst of a few dozen requests over a couple of minutes is normal.
    #
    # It is not the primary defence against token guessing (a 256-bit token is),
    # but it does cap how fast a scripted caller can work through a token space
    # or re-pull a carrier's whole document set from one address.
    #
    # Override via env var:
    #   APP_PUBLIC_RATE_LIMIT_BINDER=60/minute
    PUBLIC_RATE_LIMIT_BINDER: str = "60/minute"

    # Per-IP limit for the single-use upload links MCP clients PUT file bytes
    # to (``/public/uploads/{token}``). A client filing a folder sends one PUT
    # per file in quick succession, so this is sized like the binder's. Each
    # link is minted by an authenticated, already rate-limited tool call and
    # works once, so this only caps how fast one address can probe tokens. The
    # peak seen from one address was 65/minute, so it sits well above that.
    #
    # Override via env var:
    #   APP_PUBLIC_RATE_LIMIT_UPLOAD=180/minute
    PUBLIC_RATE_LIMIT_UPLOAD: str = "180/minute"

    # When True, the legacy ``bot:<id>:<hmac>`` token format and the
    # ``X-Telegram-User-Id`` header are still accepted.  All callers
    # (fleetmule-agent-tgbot Phase 4) have migrated to JWTs, so this
    # now defaults to False.  Set to True via env var if a legacy
    # consumer is temporarily re-enabled.
    MCP_LEGACY_BOT_TOKEN_ACCEPTED: bool = False

    # Strict JTI replay enforcement for MCP tokens (P5.1, P0-R3).
    #
    # ``True`` (default): replayed JTIs raise JtiReplayError → HTTP 403;
    # cache errors (Redis unreachable) raise JtiCacheUnavailableError → HTTP 503
    # (fail-closed).
    #
    # ``False``: cache errors are logged at ERROR level but the request is
    # allowed through (log-only / gradual rollout mode).  Replay detection
    # remains a hard 403 regardless of this flag.
    #
    # Env var: APP_MCP_STRICT_JTI=false  (to re-enable log-only mode)
    MCP_STRICT_JTI: bool = True

    # ── Origin header validation (P5.2) ──────────────────────────────────────
    # Controls how the MCP sub-app handles the HTTP ``Origin`` header to prevent
    # DNS-rebinding / browser-based CSRF attacks from reaching the MCP endpoint.
    #
    # Modes:
    #   off        — middleware is a no-op; Origin header is never inspected.
    #   log_only   — (DEFAULT) every request is allowed, but a structured log
    #                event ``mcp.origin.observed`` is emitted with the Origin
    #                value and whether it appears in MCP_ORIGIN_ALLOWLIST.
    #                Use this mode for a 48-hour observation window to collect
    #                real Claude Desktop / Cursor Origin values before enforcing.
    #   enforce    — requests whose Origin is absent or not in
    #                MCP_ORIGIN_ALLOWLIST are rejected with HTTP 403.
    #
    # Workflow: deploy with log_only → observe logs → populate allowlist →
    #           flip to enforce.
    MCP_VALIDATE_ORIGIN: Literal["off", "log_only", "enforce"] = "log_only"

    # Explicit allowlist of permitted Origin header values.
    # Example: ["https://claude.ai", "https://cursor.sh"]
    # Empty list in log_only mode → every origin is logged (none blocked).
    # Empty list in enforce mode → ALL origins are rejected (fail-closed).
    MCP_ORIGIN_ALLOWLIST: list[str] = Field(default_factory=list)

    # ── RFC 8707 resource/aud binding (P5.3) ─────────────────────────────────
    # Validates that the ``aud`` claim in Google OAuth tokens matches the
    # expected MCP audience (typically the MCP base URL).
    #
    # Modes: off | log_only (default) | enforce
    MCP_STRICT_AUD: Literal["off", "log_only", "enforce"] = "log_only"
    # Expected audience value for MCP OAuth tokens (e.g. the MCP base URL).
    # Leave as None to log without matching in log_only mode.
    MCP_EXPECTED_AUD: str | None = None

    # ── Session → client_id binding (P5.5) ───────────────────────────────────
    # Binds each MCP session to the carrier/client authenticated at session
    # creation and rejects requests that cross tenant boundaries.
    #
    # No mode of this currently rejects anything on the MCP surface — read the
    # "Scope" section of the ``src.mcp.session_binding`` module docstring before
    # relying on it. Tenant separation there comes from RBAC.
    #
    # Modes: off | log_only (default) | enforce
    MCP_SESSION_CLIENT_BINDING: Literal["off", "log_only", "enforce"] = "log_only"

    # ── MCP rate limiting (P5.6) ─────────────────────────────────────────────
    # Controls how the MCP rate limiter behaves.
    #
    # Modes:
    #   off        — middleware is a no-op; requests are never counted.
    #   log_only   — every request is counted; hits that *would* exceed the
    #                limit emit a structured log event ``mcp.rate_limit.hit``
    #                with ``would_block=True`` but the request is allowed
    #                through.  Use during an observation window.
    #   enforce    — (DEFAULT) requests that exceed the limit are rejected
    #                with 429 Too Many Requests and a ``Retry-After`` header.
    #                Over the two weeks before the switch the busiest caller
    #                made 15 MCP requests in a minute (the access log, across
    #                every task) against the 100 allowed.
    #
    # Env var: APP_MCP_RATE_LIMIT_MODE=log_only
    MCP_RATE_LIMIT_MODE: Literal["off", "log_only", "enforce"] = "enforce"

    # Rate limit string in ``limits`` library format, e.g. ``"100/minute"`` or
    # ``"10/second"``.  Applied per authenticated user (JWT sub) or per IP when
    # no valid bearer token is present.
    #
    # Default is "100/minute" — the conservative value from the initial P5.6
    # rollout spec.  A duplicate field that previously set "120/minute" was
    # removed as part of the P0-5 deduplication fix; "100/minute" is retained
    # as the authoritative default.
    #
    # Env var: APP_MCP_RATE_LIMIT=100/minute
    MCP_RATE_LIMIT: str = "100/minute"

    # ── Tag-based MCP tool visibility ────────────────────────────────────────
    # A FastAPI route is exposed as an MCP tool iff at least one of its tags
    # matches ``MCP_ALLOW_TAGS`` (exact) or ``MCP_ALLOW_TAG_PREFIXES`` (prefix).
    # When ``MCP_TAGFILTER_STRICT`` is True, an unmatched exact tag raises at
    # startup — a fail-fast guard against typos. Prefixes are not validated
    # (they are patterns, not exact tags).
    MCP_ALLOW_TAGS: set[str] = Field(default_factory=set)
    MCP_ALLOW_TAG_PREFIXES: set[str] = Field(default_factory=lambda: {"agent:"})
    MCP_TAGFILTER_STRICT: bool = False

    # ── MCP usage tracking (issue #308) ──────────────────────────────────────
    # Same ``off | log_only | enforce`` rollout pattern as the other MCP
    # observation flags (aud, origin, session-binding, rate-limit).  Flip to
    # ``enforce`` after the fleetmule-core migration adding the
    # ``mcp_tool_usage`` table has landed in the target environment.  Value
    # semantics live in ``src/mcp/usage_persistence.py``.
    #
    # Env var: APP_MCP_USAGE_TRACKING=enforce
    MCP_USAGE_TRACKING: Literal["off", "log_only", "enforce"] = "log_only"

    @model_validator(mode="after")
    def _validate_secrets(self) -> "SecuritySettings":
        """Refuse to boot in prod/staging with weak or missing secrets.

        Checks (in strict environments only — prod, staging):

        1. **SECRET_KEY** — must be ≥ 32 characters.  JWTs and session cookies
           are signed with this value; an empty or short key makes forgery
           trivial.
        2. **BOT_API_KEY** — must be ≥ 32 characters when any MCP/chat surface
           is active (``CHAT_ENABLED=True`` or ``MCP_BASE_URL`` is set).
        3. **ENCRYPTION_KEY** — must be non-empty.  Used to encrypt PII such as
           SSNs.

        In dev/test the validator is skipped so developers can run the server
        without needing production-grade secrets.

        Generate secure keys with::

            # SECRET_KEY, BOT_API_KEY (any string ≥ 32 chars):
            python -c 'import secrets; print(secrets.token_urlsafe(48))'

            # ENCRYPTION_KEY (must be a Fernet key — 32 url-safe base64 bytes):
            python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'
        """
        env = os.environ.get("APP_ENV", "dev").lower()
        if env not in _STRICT_ENVS:
            return self

        # -- SECRET_KEY (issue #4 / #5) ----------------------------------------
        secret_len = len(self.SECRET_KEY.get_secret_value())
        if secret_len < _MIN_BOT_API_KEY_LENGTH:
            raise ValueError(
                f"SECRET_KEY must be at least {_MIN_BOT_API_KEY_LENGTH} characters "
                f"in {env}. Current length: {secret_len}. "
                f"Generate one with: python -c 'import secrets; print(secrets.token_urlsafe(48))'"
            )

        # -- ENCRYPTION_KEY (issue #14) -----------------------------------------
        if not self.ENCRYPTION_KEY.get_secret_value():
            raise ValueError(
                "ENCRYPTION_KEY must be non-empty in prod/staging. "
                "SSN encryption uses this key. "
                "Generate one with: python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'"
            )

        # -- BOT_API_KEY --------------------------------------------------------
        chat_enabled: bool = getattr(self, "CHAT_ENABLED", False)
        needs_key = chat_enabled or bool(self.MCP_BASE_URL)
        bot_key_val = self.BOT_API_KEY.get_secret_value()
        if needs_key and len(bot_key_val) < _MIN_BOT_API_KEY_LENGTH:
            current_length = len(bot_key_val)
            raise ValueError(
                f"BOT_API_KEY must be at least {_MIN_BOT_API_KEY_LENGTH} characters "
                f"when CHAT_ENABLED=True or MCP_BASE_URL is set. "
                f"Current length: {current_length}. "
                f"Generate a secure key with: "
                f"python -c 'import secrets; print(secrets.token_urlsafe(48))'"
            )
        return self
