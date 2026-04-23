from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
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
    api_key: str = ""
    inboxes: EmailInboxes = Field(default_factory=EmailInboxes)


class AgentMailConfig(BaseModel):
    api_key: str = ""
    webhook_secret: str = ""
    inboxes: EmailInboxes = Field(default_factory=EmailInboxes)


# ------------------------------------------------------------------
# UnifiedChat provider config (nested models)
# ------------------------------------------------------------------
class UnifiedChatAgentMailConfig(BaseModel):
    api_key: str = ""
    inboxes: str = ""


class UnifiedChatTelegramConfig(BaseModel):
    bot_token: str = ""
    webhook_secret: str = ""


class UnifiedChatTwilioConfig(BaseModel):
    account_sid: str = ""
    auth_token: str = ""
    phone_number: str = ""
    api_key_sid: str = ""
    api_key_secret: str = ""


class UnifiedChatConfig(BaseModel):
    """UnifiedChat third-party channel credentials.

    Env vars (APP_ prefix + __ nested delimiter):
        APP_UNIFIEDCHAT__AGENTMAIL__API_KEY
        APP_UNIFIEDCHAT__AGENTMAIL__INBOXES
        APP_UNIFIEDCHAT__TELEGRAM__BOT_TOKEN
        APP_UNIFIEDCHAT__TELEGRAM__WEBHOOK_SECRET
        APP_UNIFIEDCHAT__TWILIO__ACCOUNT_SID
        APP_UNIFIEDCHAT__TWILIO__AUTH_TOKEN
        APP_UNIFIEDCHAT__TWILIO__PHONE_NUMBER
        APP_UNIFIEDCHAT__TWILIO__API_KEY_SID
        APP_UNIFIEDCHAT__TWILIO__API_KEY_SECRET
    """

    agentmail: UnifiedChatAgentMailConfig = Field(
        default_factory=UnifiedChatAgentMailConfig
    )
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
        APP_TAZWORKS__API_TOKEN           — JWT bearer token
        APP_TAZWORKS__API_BASE_URL        — base URL (sandbox default)
        APP_TAZWORKS__CLIENT_GUID         — CRA client GUID (required in URL paths)
        APP_TAZWORKS__CLIENT_PRODUCT_GUID — MVR product GUID from portal

    All three GUIDs are obtained from https://developer.tazworks.com/
    Register your server's egress IP in the portal (IP allowlist required).
    """

    api_token: str = ""
    api_base_url: str = "https://api-sandbox.instascreen.net"
    client_guid: str = ""  # CRA client identifier — required in URL paths
    client_product_guid: str = ""  # MVR product GUID — sent in order body
    optional_searches: list[str] = Field(
        default_factory=lambda: ["INSTANT_DRIVING"],
        description=(
            "Search type strings to include as optionalSearches in the order. "
            "These are searches marked optional on the product that should "
            "still be ordered. Default: ['INSTANT_DRIVING'] (MVR). "
            "Env: APP_TAZWORKS__OPTIONAL_SEARCHES (JSON list of strings)."
        ),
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
    password: str = ""
    totp_secret: str = ""


# ------------------------------------------------------------------
# PSP provider config (nested models)
# ------------------------------------------------------------------
class FmcsaPspConfig(BaseModel):
    """FMCSA PSP API credentials.

    Env vars (APP_ prefix + __ nested delimiter):
        APP_FMCSA_PSP__API_KEY      — PSP API key from psp.fmcsa.dot.gov
        APP_FMCSA_PSP__API_BASE_URL — base URL (production default)
    """

    api_key: str = ""
    api_base_url: str = "https://www.psp.fmcsa.dot.gov/PspRestService"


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

    api_key: str = ""
    agent_id: str = ""
    phone_number: str = ""
    webhook_secret: str = ""
    webhook_url: str = ""


# ------------------------------------------------------------------
# Third-party settings
# ------------------------------------------------------------------
class ThirdPartySettings(BaseSettings):
    # AWS
    AWS_ACCESS_KEY_ID: str = Field("", validation_alias="AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: str = Field("", validation_alias="AWS_SECRET_ACCESS_KEY")
    AWS_REGION: str = Field("us-west-2", validation_alias="AWS_REGION")
    AWS_S3_BUCKET_NAME: str = Field(
        "fleetmule-documents-dev", validation_alias="AWS_S3_BUCKET_NAME"
    )

    # Google OAuth2 Credentials
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""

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

    # Compliance — FMCSA
    FMCSA_WEBKEY: str = ""
    # Clearinghouse — browser automation credentials
    fmcsa_clearinghouse: FmcsaClearinghouseConfig = Field(
        default_factory=FmcsaClearinghouseConfig
    )
    SOCRATA_APP_TOKEN: str = ""  # Optional - higher rate limits with token

    # Background checks — Checkr (used for background screening)
    CHECKR_API_KEY: str = Field("", validation_alias="CHECKR_API_KEY")

    # MVR screening — provider selection + per-provider config
    mvr_default_provider: Literal["tazworks"] = "tazworks"
    tazworks: TazWorksConfig = Field(default_factory=TazWorksConfig)

    # PSP screening — FMCSA Pre-Employment Screening Program
    psp_default_provider: Literal["fmcsa"] = "fmcsa"
    fmcsa_psp: FmcsaPspConfig = Field(default_factory=FmcsaPspConfig)

    # SMS — Twilio
    TWILIO_ACCOUNT_SID: str = ""
    TWILIO_AUTH_TOKEN: str = ""
    TWILIO_PHONE_NUMBER: str = ""
    # API Key auth (recommended) — leave empty to fall back to Account SID + Auth Token
    TWILIO_API_KEY_SID: str = ""
    TWILIO_API_KEY_SECRET: str = ""

    # SMS — provider selection + per-provider config
    sms_default_provider: Literal["twilio", "agentphone"] = "twilio"
    agentphone_sms: AgentPhoneSmsConfig = Field(default_factory=AgentPhoneSmsConfig)

    # Telegram
    TELEGRAM_BOT_TOKEN: str = Field("", validation_alias="TELEGRAM_BOT_TOKEN")
    TELEGRAM_HIRING_CHAT_ID: str = Field("", validation_alias="TELEGRAM_HIRING_CHAT_ID")
    # Webhook secret for validating X-Telegram-Bot-Api-Secret-Token header
    TELEGRAM_WEBHOOK_SECRET: str = Field("", validation_alias="TELEGRAM_WEBHOOK_SECRET")

    # UnifiedChat — feature flag (APP_UNIFIEDCHAT_ENABLED) + grouped credentials
    UNIFIEDCHAT_ENABLED: bool = False
    unifiedchat: UnifiedChatConfig = Field(default_factory=UnifiedChatConfig)
