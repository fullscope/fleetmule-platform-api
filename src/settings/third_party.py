from __future__ import annotations

from typing import Any, Literal

from fleetmule_core.settings import QuestEspConfig
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings


# ------------------------------------------------------------------
# Email inbox & provider config (nested models)
# ------------------------------------------------------------------
class EmailInboxes(BaseModel):
    """Inbox name → email address mapping.

    Defined fields provide IDE autocompletion for common inboxes.
    ``extra="allow"`` lets you add *any* inbox via env vars, e.g.
    ``APP_AGENTMAIL__INBOXES__CAREERS=careers@agentmail.to``.
    """

    model_config = ConfigDict(extra="allow")

    default: str = ""
    info: str = ""
    notifications: str = ""
    pev: str = ""
    uc: str = ""

    def get(self, name: str) -> str | None:
        """Resolve an inbox name to its email address."""
        val = getattr(self, name, None)
        if not val and self.model_extra:
            val = self.model_extra.get(name)
        return val or None

    def all_inboxes(self) -> dict[str, str]:
        """Return all non-empty inbox mappings (defined + extra)."""
        return {k: v for k, v in self.model_dump().items() if v}


class ResendConfig(BaseModel):
    api_key: SecretStr = SecretStr("")
    # Svix webhook signing secret from the Resend dashboard.
    # Format: whsec_<base64>. When empty, signature verification is skipped.
    # Env: APP_RESEND__WEBHOOK_SECRET
    webhook_secret: SecretStr = SecretStr("")
    inboxes: EmailInboxes = Field(default_factory=EmailInboxes)


class AgentMailConfig(BaseModel):
    api_key: SecretStr = SecretStr("")
    webhook_secret: SecretStr = SecretStr("")
    inboxes: EmailInboxes = Field(default_factory=EmailInboxes)


class MotiveConfig(BaseModel):
    """Motive telematics integration — deployment-level URLs only.

    Motive OAuth **app credentials are per-carrier**, not platform-level: each
    carrier registers their own OAuth application in the Motive developer
    portal and enters its client_id/client_secret under
    Settings → Integrations → Credentials. They are stored encrypted on that
    carrier's integration row, so rotating one carrier's secret cannot affect
    any other carrier.

    Only the two URLs live here, because they describe *this deployment*
    rather than any one carrier:

    Env vars:
        APP_MOTIVE__ENABLED         Master switch (default False). Leave off to
                                    deploy the code dark.
        APP_MOTIVE__REDIRECT_URI    OAuth callback for this deployment. Each
                                    carrier must register this exact URL
                                    against their own Motive app, or Motive
                                    rejects the authorize request.
        APP_MOTIVE__WEBHOOK_BASE_URL
                                    Public base URL Motive posts to. The
                                    per-carrier routing token is appended:
                                    ``{base}/api/v1/webhooks/motive/{token}``.
                                    Falls back to ``APP_API_BASE_URL``.
    """

    #: Dark-launch switch. When False the connect/registration endpoints
    #: return 503 and the inbound webhook acks-and-drops, so the code can ship
    #: (including migrations) before Motive is offered to anyone. Ingestion is
    #: disabled too, so a webhook registered during testing cannot quietly
    #: write events after the flag is turned off.
    enabled: bool = False
    redirect_uri: str = ""
    webhook_base_url: str = ""

    @property
    def configured(self) -> bool:
        """Whether this deployment can host the Motive OAuth flow at all.

        Per-carrier client credentials are checked separately, at connect
        time — this only reports the deployment-level prerequisites.
        """
        return bool(self.enabled and self.redirect_uri)


# ------------------------------------------------------------------
# UnifiedChat provider config (nested models)
# ------------------------------------------------------------------
class UnifiedChatAgentMailConfig(BaseModel):
    api_key: SecretStr = SecretStr("")
    inboxes: str = ""


class UnifiedChatResendConfig(BaseModel):
    api_key: SecretStr = SecretStr("")
    # Svix webhook signing secret from the Resend dashboard (format:
    # ``whsec_<base64>``). When empty, inbound signature verification is
    # skipped (dev/local-only). Env: APP_UNIFIEDCHAT__RESEND__WEBHOOK_SECRET
    webhook_secret: SecretStr = SecretStr("")
    # Default sender / inbox address used for the primary inbox when Resend is
    # the active UnifiedChat provider. Must be on a Resend-verified domain.
    inboxes: str = ""


class UnifiedChatTelegramConfig(BaseModel):
    bot_token: SecretStr = SecretStr("")
    webhook_secret: SecretStr = SecretStr("")
    # Public @handle of the platform Telegram bot. Operators must add this bot
    # to their group/channel before configuring a Telegram inbox, so it's
    # surfaced (non-sensitive) to the inbox settings UI.
    bot_username: str = ""


class UnifiedChatTwilioConfig(BaseModel):
    account_sid: str = ""
    auth_token: SecretStr = SecretStr("")
    phone_number: str = ""
    api_key_sid: str = ""
    api_key_secret: SecretStr = SecretStr("")
    voice_intelligence_service_sid: str = ""


class UnifiedChatEmailOAuthConfig(BaseModel):
    """Platform OAuth apps used to connect carrier mailboxes in one click.

    These are *platform-owned* app credentials (one Google Cloud OAuth client
    and one Azure app registration), not per-carrier secrets — the carrier
    only grants consent. When a provider's client id/secret is blank that
    provider's "Connect" button is hidden and operators fall back to the
    manual IMAP/SMTP form.

    ``microsoft_tenant`` is ``common`` so both Microsoft 365 work accounts and
    personal Outlook.com accounts can consent; set it to a directory id to
    restrict the integration to a single tenant.

    Both apps must register this exact redirect URI:
        <APP_API_BASE_URL>/api/v1/unifiedchat/inboxes/email-oauth/callback
    """

    google_client_id: str = ""
    google_client_secret: SecretStr = SecretStr("")
    microsoft_client_id: str = ""
    microsoft_client_secret: SecretStr = SecretStr("")
    microsoft_tenant: str = "common"


class UnifiedChatConfig(BaseModel):
    """UnifiedChat third-party channel credentials.

    Env vars (APP_ prefix + __ nested delimiter):
        APP_UNIFIEDCHAT__EMAIL_PROVIDER       — "agentmail" (default) | "resend"
        APP_UNIFIEDCHAT__AGENTMAIL__API_KEY
        APP_UNIFIEDCHAT__AGENTMAIL__INBOXES
        APP_UNIFIEDCHAT__RESEND__API_KEY
        APP_UNIFIEDCHAT__RESEND__WEBHOOK_SECRET
        APP_UNIFIEDCHAT__RESEND__INBOXES
        APP_UNIFIEDCHAT__TELEGRAM__BOT_TOKEN
        APP_UNIFIEDCHAT__TELEGRAM__WEBHOOK_SECRET
        APP_UNIFIEDCHAT__TELEGRAM__BOT_USERNAME
        APP_UNIFIEDCHAT__TWILIO__ACCOUNT_SID
        APP_UNIFIEDCHAT__TWILIO__AUTH_TOKEN
        APP_UNIFIEDCHAT__TWILIO__PHONE_NUMBER
        APP_UNIFIEDCHAT__TWILIO__API_KEY_SID
        APP_UNIFIEDCHAT__TWILIO__API_KEY_SECRET
        APP_UNIFIEDCHAT__EMAIL_OAUTH__GOOGLE_CLIENT_ID
        APP_UNIFIEDCHAT__EMAIL_OAUTH__GOOGLE_CLIENT_SECRET
        APP_UNIFIEDCHAT__EMAIL_OAUTH__MICROSOFT_CLIENT_ID
        APP_UNIFIEDCHAT__EMAIL_OAUTH__MICROSOFT_CLIENT_SECRET
        APP_UNIFIEDCHAT__EMAIL_OAUTH__MICROSOFT_TENANT

    ``email_provider`` selects which provider carries UnifiedChat email
    (send + receive). Custom carrier inboxes with their own SMTP config
    always send via SMTP regardless of this flag.
    """

    email_provider: Literal["agentmail", "resend"] = "agentmail"
    email_oauth: UnifiedChatEmailOAuthConfig = Field(
        default_factory=UnifiedChatEmailOAuthConfig
    )
    agentmail: UnifiedChatAgentMailConfig = Field(
        default_factory=UnifiedChatAgentMailConfig
    )
    resend: UnifiedChatResendConfig = Field(default_factory=UnifiedChatResendConfig)
    telegram: UnifiedChatTelegramConfig = Field(
        default_factory=UnifiedChatTelegramConfig
    )
    twilio: UnifiedChatTwilioConfig = Field(default_factory=UnifiedChatTwilioConfig)


# ------------------------------------------------------------------
# MVR provider config (nested models)
# ------------------------------------------------------------------
class TazWorksConfig(BaseModel):
    """TazWorks MVR API credentials.

    Env vars (APP_ prefix + __ nested delimiter):
        APP_TAZWORKS__API_TOKEN               — JWT bearer token
        APP_TAZWORKS__API_BASE_URL            — base URL (sandbox default)
        APP_TAZWORKS__CLIENT_GUID             — CRA client GUID (required in URL paths)
        APP_TAZWORKS__CLIENT_PRODUCT_GUID     — MVR product GUID from portal
        APP_TAZWORKS__DRUG_TEST_PRODUCT_GUID  — Drug test product GUID from portal
        APP_TAZWORKS__WEBHOOK_SECRET          — shared secret for postback URL verification

    All three GUIDs are obtained from https://developer.tazworks.com/
    Register your server's egress IP in the portal (IP allowlist required).
    """

    api_token: SecretStr = SecretStr("")
    api_base_url: str = "https://api-sandbox.instascreen.net"
    client_guid: str = ""  # CRA client identifier — required in URL paths
    client_product_guid: str = ""  # MVR product GUID — sent in order body
    drug_test_product_guid: str = ""  # Drug test product GUID from portal
    webhook_secret: SecretStr = SecretStr("")  # Shared secret for postback verification
    optional_searches: list[str] = Field(
        default_factory=lambda: ["INSTANT_DRIVING"],
        description=(
            "Search type strings to include as optionalSearches in the order. "
            "These are searches marked optional on the product that should "
            "still be ordered. Default: ['INSTANT_DRIVING'] (MVR). "
            "Env: APP_TAZWORKS__OPTIONAL_SEARCHES (JSON list of strings)."
        ),
    )


class AccuSourceConfig(BaseModel):
    """AccuSource webhook secret for the API process.

    OAuth and API hosts live in fleetmule-core ``AccuSourceConfig``
    (``APP_ACCUSOURCE__*``, including ``API_BASE_URL_*`` / ``TOKEN_URL_*``).
    ``extra="ignore"`` lets those env vars coexist here.
    """

    model_config = ConfigDict(extra="ignore")

    webhook_secret: SecretStr = SecretStr("")


# QuestEspConfig is defined once in fleetmule_core.settings and reused here.

# i3screen Ordering + Scheduling API credentials. Mirrored from
# fleetmule_core.settings so this process can boot against a core pin that does
# not yet export I3ScreenConfig. Field names match APP_I3SCREEN__* env vars.
# The Scheduling API reuses this login and adds no env vars of its own; only
# the host differs, and that is resolved in core.


class I3ScreenConfig(BaseModel):
    """i3screen Ordering + Scheduling API credentials (platform-wide).

    Env vars (APP_ prefix + __ nested delimiter):
        APP_I3SCREEN__ENVIRONMENT     — ``dev`` (default) or ``prod``
        APP_I3SCREEN__USERNAME
        APP_I3SCREEN__PASSWORD
        APP_I3SCREEN__ORG_ID
        APP_I3SCREEN__LOCATION_CODE
        APP_I3SCREEN__PACKAGE_CODE
        APP_I3SCREEN__WEBHOOK_USERNAME
        APP_I3SCREEN__WEBHOOK_PASSWORD
    """

    model_config = ConfigDict(extra="ignore")

    environment: str = ""
    username: str = ""
    password: SecretStr = SecretStr("")
    org_id: str = ""
    location_code: str = ""
    package_code: str = ""
    webhook_username: str = ""
    webhook_password: SecretStr = SecretStr("")

    def has_webhook_auth(self) -> bool:
        """True when inbound webhook Basic Auth is configured."""
        return bool(
            self.webhook_username.strip() and self.webhook_password.get_secret_value()
        )


# ------------------------------------------------------------------
# Clearinghouse config (nested model)
# ------------------------------------------------------------------
class FmcsaClearinghouseConfig(BaseModel):
    """FMCSA Clearinghouse credentials.

    Env vars (APP_ prefix + __ nested delimiter):
        APP_FMCSA_CLEARINGHOUSE__EMAIL        — Login.gov account email (browser automation)
        APP_FMCSA_CLEARINGHOUSE__PASSWORD     — Login.gov account password (browser automation)
        APP_FMCSA_CLEARINGHOUSE__TOTP_SECRET  — TOTP secret for Login.gov 2FA (browser automation)
    """

    email: str = ""
    password: SecretStr = SecretStr("")
    totp_secret: SecretStr = SecretStr("")


# ------------------------------------------------------------------
# PSP provider config (nested models)
# ------------------------------------------------------------------
class FmcsaPspConfig(BaseModel):
    """FMCSA PSP API credentials.

    Env vars (APP_ prefix + __ nested delimiter):
        APP_FMCSA_PSP__API_KEY      — PSP API key from psp.fmcsa.dot.gov
        APP_FMCSA_PSP__API_BASE_URL — base URL (production default)
    """

    api_key: SecretStr = SecretStr("")
    api_base_url: str = "https://www.psp.fmcsa.dot.gov/PspRestService"


class SearchMuleConfig(BaseModel):
    """SearchMule API credentials (SMS BASIC percentiles + carrier name search).

    Env vars (APP_ prefix + __ nested delimiter):
        APP_SEARCHMULE__API_BASE_URL — e.g. https://searchmule.io
        APP_SEARCHMULE__API_KEY      — sent as X-API-Key
    """

    api_base_url: str = "https://searchmule.io"
    api_key: SecretStr = SecretStr("")


# ------------------------------------------------------------------
# Prompt evolution config (nested model)
# ------------------------------------------------------------------
class PromptEvolutionConfig(BaseModel):
    """Daily prompt-evolution pass: GitHub App + Logfire read access.

    The pass runs only when both GitHub App fields are set — there is no
    separate enable flag, credential presence is the switch.

    Only credentials live here. The target repository and the analysis
    window are module constants in ``services.prompt_evolution.pipeline``
    and ``signals`` respectively — neither is safe to turn without also
    moving the detection thresholds, so exposing them as env vars would
    offer a knob that quietly breaks the loop (see their comments).

    Env vars (APP_ prefix + __ nested delimiter):
        APP_PROMPT_EVOLUTION__GITHUB_CLIENT_ID  — GitHub App client id able to
                                                  push branches + open PRs on
                                                  the agents repo
        APP_PROMPT_EVOLUTION__GITHUB_PRIVATE_KEY — the App's PEM private key.
                                                  Real newlines or escaped
                                                  ``\\n`` both work; see the
                                                  validator below for why.
        APP_PROMPT_EVOLUTION__LOGFIRE_READ_TOKEN — optional read token for
                                                  enriching bug candidates
                                                  with recent trace details
    """

    github_client_id: str = ""
    github_private_key: SecretStr = SecretStr("")
    logfire_read_token: SecretStr = SecretStr("")

    @field_validator("github_private_key", mode="before")
    @classmethod
    def _unescape_pem_newlines(cls, value: Any) -> Any:
        r"""Turn escaped ``\n`` sequences back into real newlines.

        A PEM key is multi-line, and the usual way to carry one in a single
        env var is to escape its newlines. ``.env`` files get unescaped by
        the dotenv loader, but a value injected straight into the container
        environment (ECS task definition, Secrets Manager) arrives with the
        backslashes intact — and a PEM whose newlines are two literal
        characters does not parse, failing at JWT-signing time with an
        opaque "could not parse the provided public key".

        Normalising here means both forms work and neither the deployment
        method nor the person pasting the key has to know the difference.
        """
        if isinstance(value, str) and "\\n" in value:
            return value.replace("\\n", "\n")
        return value

    @property
    def github_configured(self) -> bool:
        return bool(
            self.github_client_id and self.github_private_key.get_secret_value()
        )


# ------------------------------------------------------------------
# Permit portal config (nested model)
# ------------------------------------------------------------------
class PermitsConfig(BaseModel):
    """Permit-portal automation config.

    Env vars (APP_ prefix + __ nested delimiter):
        APP_PERMITS__HUT_REPLY_BASE          — base address OSCAR emails the HUT
                                               vehicle-list CSV to. Per-carrier
                                               plus-tags (``+hut-<carrierId>-<sig>``)
                                               are derived from this; must be an
                                               inbound-routed mailbox (defaults to
                                               the shared molly@ inbox).
        APP_PERMITS__HUT_EMAIL_TIMEOUT_HOURS — how long a NY fetch may wait for its
                                               vehicle-list CSV email (sitting
                                               ``in_progress``) before the beat
                                               sweeper fails it. OSCAR's guidance is
                                               "wait one business day", so the
                                               default spans a weekend (72h).
    """

    hut_reply_base: str = "molly@fleetmule.com"
    hut_email_timeout_hours: int = 72


# ------------------------------------------------------------------
# SMS provider config (nested models)
# ------------------------------------------------------------------
class AgentPhoneSmsConfig(BaseModel):
    """AgentPhone SMS API credentials.

    Env vars (APP_ prefix + __ nested delimiter):
        APP_AGENTPHONE_SMS__API_KEY        — Bearer token from AgentPhone dashboard
        APP_AGENTPHONE_SMS__AGENT_ID       — AgentPhone agent UUID
        APP_AGENTPHONE_SMS__PHONE_NUMBER   — E.164 phone number attached to the agent
        APP_AGENTPHONE_SMS__WEBHOOK_SECRET — HMAC secret for inbound webhook verification
                                             (fallback for manual setup; auto-discovered
                                             when webhook_url is set)
        APP_AGENTPHONE_SMS__WEBHOOK_URL    — Public URL for AgentPhone to POST inbound
                                             SMS events. When set, the service auto-registers
                                             via the SDK on startup and stores the returned
                                             secret. When empty, registration is skipped
                                             (dev mode).

    Only required when APP_SMS_DEFAULT_PROVIDER=agentphone.
    """

    api_key: SecretStr = SecretStr("")
    agent_id: str = ""
    phone_number: str = ""
    webhook_secret: SecretStr = SecretStr("")
    webhook_url: str = ""


# ------------------------------------------------------------------
# Third-party settings
# ------------------------------------------------------------------
class ThirdPartySettings(BaseSettings):
    # AWS
    AWS_ACCESS_KEY_ID: str = Field("", validation_alias="AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: SecretStr = Field(
        SecretStr(""), validation_alias="AWS_SECRET_ACCESS_KEY"
    )
    AWS_REGION: str = Field("us-west-2", validation_alias="AWS_REGION")
    AWS_S3_BUCKET_NAME: str = Field(
        "fleetmule-documents-dev", validation_alias="AWS_S3_BUCKET_NAME"
    )

    # Google OAuth2 Credentials
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: SecretStr = SecretStr("")

    # Email — global default inboxes (provider-agnostic fallbacks)
    email_default_provider: Literal["resend", "agentmail"] = "agentmail"
    email_inboxes: EmailInboxes = Field(
        default_factory=lambda: EmailInboxes(
            default="noreply@fleetmule.com",
            info="info@fleetmule.com",
            notifications="notifications@fleetmule.com",
        )
    )

    # Email providers
    resend: ResendConfig = Field(default_factory=ResendConfig)
    agentmail: AgentMailConfig = Field(default_factory=AgentMailConfig)

    # Telematics — Motive (OAuth app credentials; see MotiveConfig docstring)
    motive: MotiveConfig = Field(default_factory=MotiveConfig)

    # Permit portals (NY OSCAR HUT vehicle-list email routing + timeout)
    permits: PermitsConfig = Field(default_factory=PermitsConfig)

    # Prompt evolution — daily pass proposing global-prompt edits via PR
    prompt_evolution: PromptEvolutionConfig = Field(
        default_factory=PromptEvolutionConfig
    )

    # Compliance — FMCSA
    FMCSA_WEBKEY: SecretStr = SecretStr("")
    # Clearinghouse — browser automation credentials
    fmcsa_clearinghouse: FmcsaClearinghouseConfig = Field(
        default_factory=FmcsaClearinghouseConfig
    )
    # Master switch for the scheduled Clearinghouse consent poll. Disabled by
    # default: Login.gov fronts sign-in with reCAPTCHA that blocks the datacenter
    # IP, and repeated failed logins put the account into a multi-week lockout —
    # so the poll must stay OFF until a durable session/proxy solution is in
    # place and the account is unlocked. Enable via
    # APP_CLEARINGHOUSE_CONSENT_POLL_ENABLED=true once it is safe to resume.
    CLEARINGHOUSE_CONSENT_POLL_ENABLED: bool = False
    SOCRATA_APP_TOKEN: SecretStr = SecretStr(
        ""
    )  # Optional - higher rate limits with token

    # Background checks — Checkr (used for background screening)
    CHECKR_API_KEY: SecretStr = Field(SecretStr(""), validation_alias="CHECKR_API_KEY")
    # Checkr webhook HMAC secret — set to the value from the Checkr dashboard.
    # When empty, signature verification is skipped (dev mode) but a warning is logged.
    # Env var: CHECKR_WEBHOOK_SECRET (uses validation_alias, no APP_ prefix)
    CHECKR_WEBHOOK_SECRET: SecretStr = Field(
        SecretStr(""), validation_alias="CHECKR_WEBHOOK_SECRET"
    )

    # MVR screening — provider selection + per-provider config
    mvr_default_provider: Literal["tazworks"] = "tazworks"
    # Drug test screening — provider selection
    drug_test_default_provider: Literal["tazworks"] = "tazworks"
    tazworks: TazWorksConfig = Field(default_factory=TazWorksConfig)
    accusource: AccuSourceConfig = Field(default_factory=AccuSourceConfig)
    quest_esp: QuestEspConfig = Field(default_factory=QuestEspConfig)
    i3screen: I3ScreenConfig = Field(default_factory=I3ScreenConfig)

    # PSP screening — FMCSA Pre-Employment Screening Program
    psp_default_provider: Literal["fmcsa"] = "fmcsa"
    fmcsa_psp: FmcsaPspConfig = Field(default_factory=FmcsaPspConfig)

    # SearchMule — SMS BASIC percentiles (slow upstream; dedicated endpoint)
    searchmule: SearchMuleConfig = Field(default_factory=SearchMuleConfig)

    # SMS — Twilio
    TWILIO_ACCOUNT_SID: str = ""
    TWILIO_AUTH_TOKEN: SecretStr = SecretStr("")
    TWILIO_PHONE_NUMBER: str = ""
    # API Key auth (recommended) — leave empty to fall back to Account SID + Auth Token
    TWILIO_API_KEY_SID: str = ""
    TWILIO_API_KEY_SECRET: SecretStr = SecretStr("")

    # SMS — provider selection + per-provider config
    sms_default_provider: Literal["twilio", "agentphone"] = "twilio"
    agentphone_sms: AgentPhoneSmsConfig = Field(default_factory=AgentPhoneSmsConfig)

    # CAPTCHA solver — CapSolver API (used for Kentucky KYU reCAPTCHA bypass)
    CAPSOLVER_API_KEY: SecretStr = SecretStr("")

    # CAPTCHA solver — CaptchaSonic API (used for the California CTC SnapPay
    # hCaptcha on the past-due-fee payment flow)
    CAPTCHASONIC_API_KEY: SecretStr = SecretStr("")

    # Telegram
    TELEGRAM_BOT_TOKEN: SecretStr = Field(
        SecretStr(""), validation_alias="TELEGRAM_BOT_TOKEN"
    )
    TELEGRAM_HIRING_CHAT_ID: str = Field("", validation_alias="TELEGRAM_HIRING_CHAT_ID")
    # Bot username (without @) used to build "Connect Telegram" deep links:
    # https://t.me/<TELEGRAM_BOT_USERNAME>?start=<token>
    # Hardcoded default for now; override via env when the bot username changes.
    TELEGRAM_BOT_USERNAME: str = Field(
        "fleetmule_bot", validation_alias="TELEGRAM_BOT_USERNAME"
    )
    # Webhook secret for validating X-Telegram-Bot-Api-Secret-Token header
    TELEGRAM_WEBHOOK_SECRET: SecretStr = Field(
        SecretStr(""), validation_alias="TELEGRAM_WEBHOOK_SECRET"
    )

    # UnifiedChat — feature flag (APP_UNIFIEDCHAT_ENABLED) + grouped credentials
    UNIFIEDCHAT_ENABLED: bool = False
    unifiedchat: UnifiedChatConfig = Field(default_factory=UnifiedChatConfig)

    # Permit dev-alert fan-out — files/bumps a Linear issue for every
    # production permit failure, then pings developers in Slack + the infra
    # Telegram group. Master flag ships dark (default False): when off,
    # `permit_dev_alert_service.report_permit_failure` still files the
    # Linear issue (that path is independently gated by the existing
    # `LINEAR_PERMIT_FAILURE_ISSUES` flag and must keep working unmodified),
    # but skips the Slack/Telegram sends entirely — no network calls to
    # either channel. Flip on only after the webhook/bot secrets below are
    # populated.
    PERMIT_DEV_ALERTS_ENABLED: bool = False
    # Incoming webhook URL for the #fleetmule-infra Slack channel. Empty ⇒
    # the Slack sender is a silent no-op (not an error).
    SLACK_INFRA_WEBHOOK_URL: SecretStr | None = None
    # Bot token for the existing infra Telegram group (mirrors SSM
    # /fleetmule-platform-notifications/TELEGRAM_BOT_TOKEN — a *different*
    # bot from TELEGRAM_BOT_TOKEN above, which is the driver-facing bot).
    # Empty ⇒ the Telegram sender is a silent no-op.
    DEV_ALERT_TELEGRAM_BOT_TOKEN: SecretStr | None = None
    # Chat id for the infra Telegram group (mirrors SSM
    # /fleetmule-platform-notifications/TELEGRAM_CHAT_ID). Empty ⇒ no-op.
    DEV_ALERT_TELEGRAM_CHAT_ID: str | None = None

    # Permit portal synthetic health checks (R2) — every 6h, exercise each
    # live state permit portal with read-only reachability + login (+ an
    # optional deep list_vehicles check) using a real verified carrier
    # credential, to catch selector/DOM churn before a customer does. Master
    # flag ships dark (default False): no beat entry is registered and no
    # alerts are sent while off — see `PERMIT_HEALTH_CHECK_ENABLED` gate
    # around the beat schedule in `workers/celery_app.py`.
    PERMIT_HEALTH_CHECK_ENABLED: bool = False
    # CSV allowlist of portal keys (e.g. "kentucky,oregon") for gradual
    # rollout. Empty (default) means all live portals (every `PORTAL_REGISTRY`
    # entry whose capabilities include AUTHENTICATE).
    PERMIT_HEALTH_CHECK_PORTALS: str = ""
    # Enables the deep `list_vehicles` phase. In v1 this only ever runs for
    # Kentucky (the only HTTP-only portal) — a browser-driven vehicle list on
    # the other four costs minutes of solo-pool time plus CAPTCHA spend.
    PERMIT_HEALTH_CHECK_DEEP: bool = False

    # Carrier-owner monthly platform subscription — feature flag
    # (APP_SUBSCRIPTION_ENABLED). When off, the subscription/usage endpoints,
    # super-admin tier/discount management, the Stripe subscription webhook,
    # its startup auto-registration, the daily scan, and the onboarding
    # ``select_plan`` step are all disabled. Stripe balance top-ups are a
    # separate feature and are unaffected.
    SUBSCRIPTION_ENABLED: bool = False
