from datetime import datetime
from typing import Any, Literal

from fleetmule_core.models.carrier_integration import (
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from pydantic import ConfigDict, Field, model_validator
from sqlmodel import SQLModel


class CarrierIntegrationCreate(SQLModel):
    provider: TelematicsProvider
    # For Samsara/Datatruck this is the static API token. For QuickManage
    # this is the ``client_secret`` (the long-lived credential used to
    # mint short-lived JWTs via POST /auth/token).
    api_token: str = Field(min_length=1)
    region: IntegrationRegion = IntegrationRegion.us
    sync_interval_minutes: int = Field(default=60, ge=1, le=1440)
    # Datatruck-only: subdomain of the carrier's Datatruck instance
    # (e.g. "acme" for acme.datatruck.io). Required when provider=datatruck;
    # ignored for other providers.
    company_name: str | None = Field(default=None, max_length=100)
    # QuickManage-only: the carrier's ``client_id`` from the QuickManage
    # platform (paired with client_secret sent via ``api_token``). Required
    # when provider=quickmanage; ignored for other providers.
    quickmanage_client_id: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def _require_provider_specific_fields(self) -> "CarrierIntegrationCreate":
        if self.provider == TelematicsProvider.datatruck and not (
            self.company_name and self.company_name.strip()
        ):
            raise ValueError("company_name is required for Datatruck integrations")
        if self.provider == TelematicsProvider.quickmanage and not (
            self.quickmanage_client_id and self.quickmanage_client_id.strip()
        ):
            raise ValueError(
                "quickmanage_client_id is required for QuickManage integrations"
            )
        return self


class CarrierIntegrationUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    api_token: str | None = None
    region: IntegrationRegion | None = None
    sync_interval_minutes: int | None = Field(default=None, ge=1, le=1440)
    status: IntegrationStatus | None = None
    company_name: str | None = Field(default=None, max_length=100)
    quickmanage_client_id: str | None = Field(default=None, max_length=100)


class CarrierIntegrationRead(SQLModel):
    id: int
    client_id: int
    provider: TelematicsProvider
    region: IntegrationRegion
    status: IntegrationStatus
    sync_interval_minutes: int
    last_sync_at: datetime | None = None
    last_sync_error: str | None = None
    last_sync_summary: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # Sourced from settings.company_name; only meaningful for Datatruck.
    company_name: str | None = None
    # Sourced from settings.quickmanage_client_id; only meaningful for QuickManage.
    quickmanage_client_id: str | None = None
    # Whether a webhook is currently registered with the telematics provider
    # (Samsara or Motive). For Samsara, safety events arrive via
    # POST /webhooks/samsara/{token} instead of the interval poll.
    # For Motive, OAuth alone leaves it False (connected but inert).
    webhook_registered: bool | None = None
    last_webhook_at: datetime | None = None
    # Motive-only: the connected Motive company, for display.
    motive_company_name: str | None = None
    # Motive-only. Whether the carrier has Motive OAuth app credentials in
    # the credential vault. Populated by the list/get endpoints (it needs a
    # DB lookup), not by the settings projection below.
    credentials_saved: bool | None = None
    # Motive-only. Whether OAuth has completed (an access token exists).
    oauth_connected: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _project_settings(cls, data: Any) -> Any:
        # When constructed from a SQLModel row, lift provider-specific
        # settings onto the response object. Accepts both ORM objects and dicts.
        if hasattr(data, "settings"):
            settings = getattr(data, "settings", None) or {}
            settings_dict = settings if isinstance(settings, dict) else {}
            # Build a dict so we can inject extra fields without mutating the ORM.
            base = {
                f: getattr(data, f, None)
                for f in (
                    "id",
                    "client_id",
                    "provider",
                    "region",
                    "status",
                    "sync_interval_minutes",
                    "last_sync_at",
                    "last_sync_error",
                    "last_sync_summary",
                    "created_at",
                    "updated_at",
                    "last_webhook_at",
                )
            }
            base["company_name"] = settings_dict.get("company_name")
            base["quickmanage_client_id"] = settings_dict.get("quickmanage_client_id")
            # Samsara: webhook_registered derived from ORM attribute.
            # Motive: derived from settings JSON. Both are safe booleans.
            # NEVER project *_encrypted keys or motive_webhook_token — this
            # allow-list is what keeps credentials out of API responses.
            base["webhook_registered"] = bool(
                getattr(data, "samsara_webhook_id", None)
            ) or bool(settings_dict.get("motive_webhook_id"))
            base["motive_company_name"] = settings_dict.get("motive_company_name")
            base["oauth_connected"] = bool(
                settings_dict.get("motive_refresh_token_encrypted")
            )
            return base
        return data


class MotiveStatus(SQLModel):
    """Motive setup progress for a carrier, used to gate the connect UI."""

    #: Whether Motive OAuth app credentials exist in the credential vault.
    credentials_saved: bool
    #: Whether the carrier's Motive API key is stored. Independent of OAuth —
    #: the key is saved on entry even if webhook registration then fails.
    api_key_saved: bool = False
    #: Whether OAuth has completed (an access token exists).
    oauth_connected: bool
    #: Whether a webhook is registered — i.e. events will actually arrive.
    webhook_registered: bool
    #: Whether this deployment has APP_MOTIVE__REDIRECT_URI set.
    deployment_configured: bool
    #: The callback URL each carrier must whitelist in their own Motive app.
    redirect_uri: str | None = None


class MotiveAuthorizeUrl(SQLModel):
    """Step 2 of the Motive connect flow — the consent URL to redirect to."""

    authorize_url: str


class MotiveWebhookRegisterRequest(SQLModel):
    """Step 2 — the carrier's Motive API key.

    Motive's ``/v1/company_webhooks`` endpoints authenticate with an API key,
    not the OAuth token, so this is a second credential. Write-only: it is
    never returned by any endpoint.
    """

    api_key: str = Field(min_length=1, max_length=255)


class MotiveWebhookRegisterResult(SQLModel):
    """Outcome of webhook registration."""

    webhook_registered: bool
    webhook_id: str | None = None
    actions: list[str] = Field(default_factory=list)
    enabled: bool = True


class ValidateResult(SQLModel):
    valid: bool
    error: str | None = None
    # Samsara-only: per-scope probe results, keyed by "vehicles", "drivers",
    # "safety_events". Each value is tri-state: True (2xx), False (401/403 —
    # bad token or missing scope), or None (indeterminate — other HTTP error
    # or network failure; not a confirmed scope problem). None (the whole
    # field) for non-Samsara providers.
    scopes: dict[str, bool | None] | None = None
    # Samsara-only: human-readable names of missing/failed scopes (e.g.
    # "Read Safety Events & Scores"). Empty list when valid. None for
    # non-Samsara providers.
    missing_scopes: list[str] | None = None
    # Samsara-only: whether the carrier's Samsara org has zero driver profiles.
    # True  — connection is fine but the roster is confirmed empty. Samsara
    #         computes driver safety scores per driver, so with no drivers it
    #         produces none and no score can ever reach Fleetmule. This is a
    #         warning, NOT a scope problem — `valid` stays True and the fix is
    #         to add drivers in Samsara, not to edit token scopes.
    # False — at least one driver exists.
    # None  — unknown: the drivers probe failed/was indeterminate, or the
    #         pinned fleetmule-core predates the flag.
    driver_roster_empty: bool | None = None


class DatatruckSyncResult(SQLModel):
    """Result shape for Datatruck fleet sync. Mirrors the Samsara SyncResult
    fields the UI already understands, plus an errors list for partial
    failures."""

    fetched: int
    created: int
    updated: int
    errors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Integrations hub — aggregate connector-status endpoint
# ---------------------------------------------------------------------------

#: Every connector key the hub reports, in the order the frontend groups them
#: (telematics, screening, permits, FMCSA compliance, communication). Always
#: returned in full — a connector a carrier has never touched still gets a
#: ``not_connected``/``unavailable`` row rather than being omitted.
HUB_CONNECTOR_KEYS: list[str] = [
    # Telematics / TMS
    "samsara",
    "datatruck",
    "quickmanage",
    "motive",
    # Screening
    "mvrcheck",
    "accusource",
    "quest",
    "medstop",
    # Permit portals
    "permit_kentucky",
    "permit_oregon",
    "permit_new_mexico",
    "permit_new_york",
    "permit_california_ctc",
    # FMCSA compliance (all platform-managed, zero carrier-side config)
    "fmcsa",
    "psp",
    "clearinghouse",
    # Communication
    "telegram_molly",
    "inbox_email",
    "inbox_phone",
    "inbox_telegram",
]


class HubConnectorStatus(SQLModel):
    """One connector card's status, as reported by the integrations hub."""

    #: Machine key from ``HUB_CONNECTOR_KEYS``. The frontend owns labels,
    #: descriptions, and logos — this endpoint speaks only in keys.
    key: str
    status: Literal[
        "connected",
        "not_connected",
        "needs_attention",
        "auto_connected",
        "unavailable",
        "unknown",
    ]
    #: Short human-readable explanation (e.g. an error message, or "Add your
    #: USDOT number"). None when the status is self-explanatory.
    detail: str | None = None
    last_activity_at: datetime | None = None
    #: Booleans/strings only — never a secret, token, or ``*_encrypted``
    #: value. Every producer in ``integrations_hub_service`` is responsible
    #: for keeping this allow-listed.
    meta: dict[str, Any] | None = None


class HubStatusRead(SQLModel):
    """Response for ``GET .../integrations/hub-status``."""

    connectors: list[HubConnectorStatus]
    generated_at: datetime
