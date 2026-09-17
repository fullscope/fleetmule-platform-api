"""Aggregate connector-status computation for the Integrations hub.

``collect_hub_status`` is the single entry point the endpoint calls. It
always returns all ``HUB_CONNECTOR_KEYS`` exactly once, and never raises: any
individual check that throws is caught, logged, and reported as
``status="unknown"`` for the keys it was responsible for — one bad check must
never 500 the whole hub.

Every DB access here is a cheap, targeted select on one ``AsyncSession``, run
sequentially (no ``asyncio.gather``) so nothing tries to use the same
connection concurrently. No check in this module makes an outbound HTTP call
to a third-party API — this endpoint reports presence/health from local state
only, never live vendor calls (that's what the per-connector ``validate``
endpoints are for).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import structlog
from fleetmule_core.integrations.fmcsa.fmcsa_socrata_service import (
    get_socrata_service,
)
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationProvider,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.permit import PermitType
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.services import motive_credential_service
from fleetmule_core.services.provider_defaults import resolve_default_providers
from fleetmule_core.services.screening_credential_service import (
    SCREENING_SPECS,
    missing_fields,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.schemas.integration import (
    HUB_CONNECTOR_KEYS,
    HubConnectorStatus,
    HubStatusRead,
)
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    CHANNEL_PHONE,
    CHANNEL_TELEGRAM,
    PHONE_PROVIDER_RINGCENTRAL,
    get_channel_config,
    get_phone_provider,
    has_email_oauth,
)
from src.settings.settings import get_settings

logger = structlog.get_logger(__name__)

#: Whether the pinned ``fleetmule-core`` carries the screening-account vault
#: (ticket 1-3's core release, mounted behind the same window as
#: ``_PORTAL_LOGIN_IN_CORE`` in ``src/api/v1/api.py``). ``_starpoint_status``
#: reports ``not_connected`` rather than importing a module that is not there
#: yet — a carrier cannot have selected "starpoint" as its MVR provider at a
#: pin whose ``provider_defaults`` does not offer it either, so this is never
#: reached with a non-empty ``selected_for`` in that window anyway, but the
#: guard is what makes that true by construction rather than by accident.
_SCREENING_ACCOUNTS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.screening_account_service")
    is not None
)

# Permit hub keys, in the order they appear on ``HUB_CONNECTOR_KEYS``.
_PERMIT_KEY_BY_TYPE: dict[PermitType, str] = {
    PermitType.kentucky: "permit_kentucky",
    PermitType.oregon: "permit_oregon",
    PermitType.new_mexico: "permit_new_mexico",
    PermitType.new_york: "permit_new_york",
    PermitType.california_ctc: "permit_california_ctc",
}


# ---------------------------------------------------------------------------
# Degradation wrapper
# ---------------------------------------------------------------------------


async def _safe(
    key: str, fn: Callable[[], Awaitable[HubConnectorStatus]]
) -> HubConnectorStatus:
    """Run one connector check; on any exception, report it as ``unknown``."""
    try:
        return await fn()
    except Exception:
        logger.warning("integrations_hub_check_failed", key=key, exc_info=True)
        return HubConnectorStatus(key=key, status="unknown")


async def _safe_many(
    keys: list[str], fn: Callable[[], Awaitable[list[HubConnectorStatus]]]
) -> list[HubConnectorStatus]:
    """Like ``_safe``, for a check that produces several connectors at once."""
    try:
        return await fn()
    except Exception:
        logger.warning("integrations_hub_check_failed", keys=keys, exc_info=True)
        return [HubConnectorStatus(key=k, status="unknown") for k in keys]


def _max_dt(*values: datetime | None) -> datetime | None:
    present = [v for v in values if v is not None]
    return max(present) if present else None


# ---------------------------------------------------------------------------
# Telematics / TMS (samsara, datatruck, quickmanage, motive)
# ---------------------------------------------------------------------------


async def _load_integrations(
    db: AsyncSession, client_id: int
) -> dict[TelematicsProvider, CarrierIntegration]:
    result = await db.exec(
        select(CarrierIntegration).where(CarrierIntegration.client_id == client_id)
    )
    return {row.provider: row for row in result.all()}


async def _generic_telematics_status(
    key: str,
    row: CarrierIntegration | None,
    *,
    is_samsara: bool = False,
) -> HubConnectorStatus:
    if row is None:
        return HubConnectorStatus(key=key, status="not_connected")

    last_activity = _max_dt(row.last_sync_at, row.last_webhook_at)
    meta: dict[str, Any] | None = None
    if is_samsara:
        meta = {"webhook_registered": row.samsara_webhook_id is not None}

    if row.status == IntegrationStatus.active:
        return HubConnectorStatus(
            key=key, status="connected", last_activity_at=last_activity, meta=meta
        )
    if row.status == IntegrationStatus.error:
        return HubConnectorStatus(
            key=key,
            status="needs_attention",
            detail=row.last_sync_error,
            last_activity_at=last_activity,
            meta=meta,
        )
    # inactive
    return HubConnectorStatus(
        key=key,
        status="needs_attention",
        detail="Integration paused",
        last_activity_at=last_activity,
        meta=meta,
    )


async def _motive_status(
    db: AsyncSession, client_id: int, row: CarrierIntegration | None
) -> HubConnectorStatus:
    if row is None:
        return HubConnectorStatus(
            key="motive",
            status="not_connected",
            meta={"deployment_configured": True, "credentials_saved": False},
        )

    from fleetmule_core.db.encryption import get_encryption_service

    encryption_svc = get_encryption_service()
    api_key_saved = bool(motive_credential_service.get_api_key(row, encryption_svc))
    from src.services.motive_compat import is_webhook_registered

    webhook_registered = bool(is_webhook_registered(row))

    meta = {
        "deployment_configured": True,
        "credentials_saved": api_key_saved,
        "api_key_saved": api_key_saved,
        "oauth_connected": api_key_saved,
        "webhook_registered": webhook_registered,
    }

    if not api_key_saved:
        return HubConnectorStatus(
            key="motive",
            status="not_connected",
            detail="Add your Motive API key",
            meta=meta,
        )
    if not webhook_registered:
        return HubConnectorStatus(
            key="motive",
            status="needs_attention",
            detail="API key saved — register the webhook to receive events",
            meta=meta,
        )

    last_activity = _max_dt(row.last_sync_at, row.last_webhook_at)
    return HubConnectorStatus(
        key="motive", status="connected", last_activity_at=last_activity, meta=meta
    )


# ---------------------------------------------------------------------------
# Screening (mvrcheck/tazworks, accusource, quest, medstop)
# ---------------------------------------------------------------------------


def _screening_selection(carrier_settings: dict | None) -> dict[str, str]:
    return dict(resolve_default_providers(carrier_settings))


async def _mvrcheck_status(carrier_settings: dict | None) -> HubConnectorStatus:
    """TazWorks (MVRCheck.com) — platform env credentials, zero carrier config.

    Ready the moment ``APP_TAZWORKS__*`` is set on the deployment, regardless
    of whether this carrier has selected it for MVR — the selection only
    changes ``meta.selected_for`` for display.
    """
    selection = _screening_selection(carrier_settings)
    selected_for = [k for k in ("mvr",) if selection.get(k) == "tazworks"]
    meta = {"selected_for": selected_for}

    tazworks = get_settings().tazworks
    env_configured = bool(
        tazworks.api_token.get_secret_value().strip()
        and tazworks.client_guid.strip()
        and tazworks.client_product_guid.strip()
    )
    if env_configured:
        return HubConnectorStatus(
            key="mvrcheck",
            status="auto_connected",
            detail="Platform managed — ready to use",
            meta=meta,
        )
    if selected_for:
        return HubConnectorStatus(
            key="mvrcheck",
            status="needs_attention",
            detail="TazWorks is not configured on this platform",
            meta=meta,
        )
    return HubConnectorStatus(key="mvrcheck", status="not_connected", meta=meta)


def _screening_vendor_status(
    carrier_settings: dict | None,
    integration: CarrierIntegration | None,
    *,
    key: str,
    provider: IntegrationProvider,
    roles: tuple[str, ...],
) -> HubConnectorStatus:
    """Status for one carrier-configured screening vendor.

    **Credential state and vendor selection are separate facts.** These
    producers used to return ``not_connected`` whenever the vendor was not the
    carrier's active choice in ``default_providers``, which made "credentials
    saved but another vendor is selected" indistinguishable from "nothing
    configured" — so a carrier who entered AccuSource credentials and then
    switched their MVR vendor saw the card flip back to "Connect", as though
    the credentials had been discarded. Selection stays in ``meta.selected_for``
    for the section summary to render; the status reports whether this vendor
    is usable.
    """
    selection = _screening_selection(carrier_settings)
    # The enum values are the spellings persisted in default_providers, so the
    # selection key is the provider itself rather than a second parameter that
    # can only ever disagree with it by mistake.
    selected_for = [r for r in roles if selection.get(r) == provider.value]
    meta: dict = {"selected_for": selected_for}
    spec = SCREENING_SPECS[provider]

    if integration is None:
        # Selected but unconfigured is a live problem — orders for that role
        # will fail — so it stays actionable. Merely unselected is not.
        if selected_for:
            return HubConnectorStatus(
                key=key,
                status="needs_attention",
                detail=(
                    f"{spec.label} is selected for "
                    f"{', '.join(selected_for)} but has no credentials yet"
                ),
                meta=meta,
            )
        return HubConnectorStatus(key=key, status="not_connected", meta=meta)

    if integration.status == IntegrationStatus.inactive:
        # The row map this reads is deliberately unfiltered, so paused rows
        # arrive here. Reporting one as "connected" would say a switched-off
        # vendor is usable; ``_generic_telematics_status`` says the same thing
        # for the telematics family.
        return HubConnectorStatus(
            key=key,
            status="needs_attention",
            detail=f"{spec.label} is paused",
            meta=meta,
        )

    gaps = missing_fields(integration)
    if gaps:
        labels = [
            (spec.field_by_name(name).label if spec.field_by_name(name) else name)
            for name in gaps
        ]
        return HubConnectorStatus(
            key=key,
            status="needs_attention",
            detail=f"{spec.label} is missing: {', '.join(labels)}",
            meta=meta,
        )

    if integration.status == IntegrationStatus.error:
        return HubConnectorStatus(
            key=key,
            status="needs_attention",
            detail=integration.last_sync_error or f"{spec.label} reported an error",
            meta=meta,
        )

    return HubConnectorStatus(key=key, status="connected", meta=meta)


async def _accusource_status(
    carrier_settings: dict | None, integration: CarrierIntegration | None
) -> HubConnectorStatus:
    """AccuSource — per-carrier OAuth app, never auto-connected."""
    return _screening_vendor_status(
        carrier_settings,
        integration,
        key="accusource",
        provider=IntegrationProvider.accusource,
        roles=("mvr", "drug_test"),
    )


def _quest_platform_configured() -> bool:
    """Whether the platform-wide Quest TPA SOAP login is set.

    Read from settings directly, the way ``_mvrcheck_status`` reads TazWorks,
    rather than by calling the resolver: the resolver answers both halves at
    once and this has to distinguish them.
    """
    cfg = getattr(get_settings(), "quest_esp", None)
    if cfg is None:
        return False
    username = (getattr(cfg, "USERNAME", "") or "").strip()
    password = getattr(cfg, "PASSWORD", "") or ""
    if hasattr(password, "get_secret_value"):
        password = password.get_secret_value()
    return bool(username and str(password).strip())


async def _quest_status(
    carrier_settings: dict | None, integration: CarrierIntegration | None
) -> HubConnectorStatus:
    """Quest ESP — platform TPA login plus this carrier's lab account.

    The platform half is checked **first**: when ``APP_QUEST_ESP__*`` is unset
    no carrier's configuration can make Quest work, so telling them their own
    Lab Account is missing sends them to fix the wrong thing.
    """
    selection = _screening_selection(carrier_settings)
    selected_for = [
        r for r in ("mvr", "drug_test") if selection.get(r) == IntegrationProvider.quest
    ]
    meta: dict = {"selected_for": selected_for}

    if not _quest_platform_configured():
        if integration is None and not selected_for:
            return HubConnectorStatus(key="quest", status="not_connected", meta=meta)
        return HubConnectorStatus(
            key="quest",
            status="needs_attention",
            detail="Quest ESP is not configured on this platform",
            meta=meta,
        )

    return _screening_vendor_status(
        carrier_settings,
        integration,
        key="quest",
        provider=IntegrationProvider.quest,
        roles=("mvr", "drug_test"),
    )


async def _medstop_status(
    carrier_settings: dict | None, integration: CarrierIntegration | None
) -> HubConnectorStatus:
    """MedStop — per-carrier portal login, never auto-connected."""
    return _screening_vendor_status(
        carrier_settings,
        integration,
        key="medstop",
        provider=IntegrationProvider.medstop,
        roles=("drug_test",),
    )


async def _starpoint_status(
    db: AsyncSession, client_id: int, carrier_settings: dict | None
) -> HubConnectorStatus:
    """StarPoint — carrier-vaulted login, never auto-connected (like MedStop)."""
    selection = _screening_selection(carrier_settings)
    selected_for = [k for k in ("mvr",) if selection.get(k) == "starpoint"]
    meta = {"selected_for": selected_for}

    if not selected_for or not _SCREENING_ACCOUNTS_IN_CORE:
        return HubConnectorStatus(key="starpoint", status="not_connected", meta=meta)

    from fleetmule_core.models.carrier_screening_account import ScreeningAccountStatus
    from fleetmule_core.services.screening_account_service import (
        get_screening_account,
        screening_account_configured_from_row,
    )

    # One read of the row, not two: screening_account_configured() re-fetches
    # internally, and this caller needs the row's own fields (status,
    # last_error) regardless, so fetch once and replicate its "configured"
    # check (row exists, not disabled, and complete) over the same instance.
    account = await get_screening_account(db, client_id, "starpoint")
    configured = (
        account is not None
        and account.status != ScreeningAccountStatus.disabled
        and screening_account_configured_from_row(account)
    )
    if not configured:
        return HubConnectorStatus(
            key="starpoint",
            status="needs_attention",
            detail=(
                "No Starpoint account for this carrier. Add your customer "
                "number, username and password under Settings → "
                "Integrations → Screening."
            ),
            meta=meta,
        )

    if account.status == ScreeningAccountStatus.verified:
        return HubConnectorStatus(key="starpoint", status="connected", meta=meta)

    detail = account.last_error or (
        "Test the Starpoint login under Settings → Integrations → Screening."
    )
    return HubConnectorStatus(
        key="starpoint", status="needs_attention", detail=detail, meta=meta
    )


# ---------------------------------------------------------------------------
# Permit portals
# ---------------------------------------------------------------------------


async def _load_permit_configs(
    db: AsyncSession, client_id: int
) -> dict[PermitType, CarrierPermitConfig]:
    result = await db.exec(
        select(CarrierPermitConfig).where(CarrierPermitConfig.client_id == client_id)
    )
    return {row.permit_type: row for row in result.all()}


async def _permit_status(
    key: str, row: CarrierPermitConfig | None
) -> HubConnectorStatus:
    if row is None:
        return HubConnectorStatus(key=key, status="not_connected")

    if not row.is_active:
        return HubConnectorStatus(
            key=key,
            status="not_connected",
            meta={"configured": True, "active": False},
        )

    if row.credential_id and row.credential_verified and not row.last_sync_error:
        return HubConnectorStatus(
            key=key,
            status="connected",
            last_activity_at=row.last_sync_at,
            meta={"configured": True, "verified": True},
        )

    detail = row.last_sync_error or "Verify portal credentials"
    return HubConnectorStatus(
        key=key,
        status="needs_attention",
        detail=detail,
        last_activity_at=row.last_sync_at,
        meta={"configured": True, "verified": row.credential_verified},
    )


# ---------------------------------------------------------------------------
# FMCSA compliance (auto-connected, platform-managed)
# ---------------------------------------------------------------------------


async def _fmcsa_status(db: AsyncSession, client: Carrier) -> HubConnectorStatus:
    usdot = (client.usdot_number or "").strip()
    if not usdot:
        return HubConnectorStatus(
            key="fmcsa", status="not_connected", detail="Add your USDOT number"
        )

    logs = await get_socrata_service().get_sync_status(client.id, db)
    last_activity: datetime | None = None
    for log in logs:
        raw = log.get("last_synced_at")
        if not raw:
            continue
        try:
            parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            continue
        if last_activity is None or parsed > last_activity:
            last_activity = parsed

    return HubConnectorStatus(
        key="fmcsa", status="auto_connected", last_activity_at=last_activity
    )


async def _psp_status() -> HubConnectorStatus:
    """FMCSA PSP — platform API key, no carrier-side config."""
    cfg = get_settings().fmcsa_psp
    if cfg.api_key.get_secret_value().strip():
        return HubConnectorStatus(key="psp", status="auto_connected")
    return HubConnectorStatus(
        key="psp", status="not_connected", detail="Not enabled on this deployment"
    )


async def _clearinghouse_status() -> HubConnectorStatus:
    """FMCSA Clearinghouse — platform Login.gov credentials, no carrier config."""
    cfg = get_settings().fmcsa_clearinghouse
    configured = bool(
        cfg.email.strip()
        and cfg.password.get_secret_value().strip()
        and cfg.totp_secret.get_secret_value().strip()
    )
    if configured:
        return HubConnectorStatus(key="clearinghouse", status="auto_connected")
    return HubConnectorStatus(
        key="clearinghouse",
        status="not_connected",
        detail="Not enabled on this deployment",
    )


# ---------------------------------------------------------------------------
# Communication (Molly Telegram bot, UnifiedChat inboxes)
# ---------------------------------------------------------------------------


async def _telegram_molly_status(
    db: AsyncSession, client_id: int
) -> HubConnectorStatus:
    group_result = await db.exec(
        select(BotAllowedGroup.id)
        .where(
            BotAllowedGroup.client_id == client_id,
            BotAllowedGroup.is_active.is_(True),
        )
        .limit(1)
    )
    if group_result.first() is not None:
        return HubConnectorStatus(key="telegram_molly", status="connected")

    dm_result = await db.exec(
        select(BotAllowedDM.id)
        .where(
            BotAllowedDM.client_id == client_id,
            BotAllowedDM.is_active.is_(True),
        )
        .limit(1)
    )
    if dm_result.first() is not None:
        return HubConnectorStatus(key="telegram_molly", status="connected")

    return HubConnectorStatus(key="telegram_molly", status="not_connected")


def _email_channel_configured(inbox: UcInbox) -> bool:
    if has_email_oauth(inbox):
        return True
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    return bool(cfg.get("smtp_password_encrypted"))


def _phone_channel_configured(inbox: UcInbox) -> bool:
    cfg = get_channel_config(inbox, CHANNEL_PHONE)
    if get_phone_provider(inbox) == PHONE_PROVIDER_RINGCENTRAL:
        return bool(
            cfg.get("ringcentral_client_secret_encrypted")
            or cfg.get("ringcentral_jwt_encrypted")
        )
    return bool(
        cfg.get("twilio_auth_token_encrypted")
        or cfg.get("twilio_api_key_secret_encrypted")
    )


def _telegram_channel_configured(inbox: UcInbox) -> bool:
    cfg = get_channel_config(inbox, CHANNEL_TELEGRAM)
    return bool(cfg.get("bot_token_encrypted"))


def _channel_uses_system_default(inbox: UcInbox, channel: str) -> bool:
    attrs = inbox.additional_attributes or {}
    defaults = (attrs.get("channel_defaults") or {}).get(channel) or {}
    return bool(defaults.get("use_system_default"))


def _inbox_channel_status(
    key: str,
    channel: str,
    inboxes: list[UcInbox],
    configured_fn: Callable[[UcInbox], bool],
) -> HubConnectorStatus:
    if any(configured_fn(inbox) for inbox in inboxes):
        return HubConnectorStatus(key=key, status="connected")
    if any(_channel_uses_system_default(inbox, channel) for inbox in inboxes):
        return HubConnectorStatus(key=key, status="auto_connected")
    return HubConnectorStatus(key=key, status="not_connected")


async def _inbox_statuses(db: AsyncSession, client_id: int) -> list[HubConnectorStatus]:
    settings = get_settings()
    if not settings.UNIFIEDCHAT_ENABLED:
        return [
            HubConnectorStatus(key="inbox_email", status="unavailable"),
            HubConnectorStatus(key="inbox_phone", status="unavailable"),
            HubConnectorStatus(key="inbox_telegram", status="unavailable"),
        ]

    result = await db.exec(
        select(UcInbox).where(
            UcInbox.type == UcInboxType.custom, UcInbox.carrier_id == client_id
        )
    )
    inboxes = list(result.all())

    return [
        _inbox_channel_status(
            "inbox_email", "email", inboxes, _email_channel_configured
        ),
        _inbox_channel_status(
            "inbox_phone", "phone", inboxes, _phone_channel_configured
        ),
        _inbox_channel_status(
            "inbox_telegram", "telegram", inboxes, _telegram_channel_configured
        ),
    ]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


async def collect_hub_status(db: AsyncSession, client: Carrier) -> HubStatusRead:
    """Compute the status of every connector in ``HUB_CONNECTOR_KEYS`` for
    one carrier.

    Runs ~9 cheap, targeted selects sequentially on ``db`` — never
    concurrently (no ``asyncio.gather``) — and never makes an outbound HTTP
    call. Always returns every key in ``HUB_CONNECTOR_KEYS`` exactly once;
    a check that raises reports ``unknown`` for its key(s) rather than
    failing the whole request.
    """
    connectors: list[HubConnectorStatus] = []

    integrations_by_provider = await _load_integrations(db, client.id)

    connectors.append(
        await _safe(
            "samsara",
            lambda: _generic_telematics_status(
                "samsara",
                integrations_by_provider.get(TelematicsProvider.samsara),
                is_samsara=True,
            ),
        )
    )
    connectors.append(
        await _safe(
            "datatruck",
            lambda: _generic_telematics_status(
                "datatruck", integrations_by_provider.get(TelematicsProvider.datatruck)
            ),
        )
    )
    connectors.append(
        await _safe(
            "quickmanage",
            lambda: _generic_telematics_status(
                "quickmanage",
                integrations_by_provider.get(TelematicsProvider.quickmanage),
            ),
        )
    )
    connectors.append(
        await _safe(
            "motive",
            lambda: _motive_status(
                db, client.id, integrations_by_provider.get(TelematicsProvider.motive)
            ),
        )
    )

    connectors.append(
        await _safe("mvrcheck", lambda: _mvrcheck_status(client.settings))
    )
    # These rows are already in ``integrations_by_provider`` — ``_load_integrations``
    # selects every carrier_integrations row and is not provider-filtered — so
    # passing them in saves three round-trips per hub request.
    connectors.append(
        await _safe(
            "accusource",
            lambda: _accusource_status(
                client.settings,
                integrations_by_provider.get(IntegrationProvider.accusource),
            ),
        )
    )
    connectors.append(
        await _safe(
            "quest",
            lambda: _quest_status(
                client.settings,
                integrations_by_provider.get(IntegrationProvider.quest),
            ),
        )
    )
    connectors.append(
        await _safe(
            "medstop",
            lambda: _medstop_status(
                client.settings,
                integrations_by_provider.get(IntegrationProvider.medstop),
            ),
        )
    )
    connectors.append(
        await _safe(
            "starpoint", lambda: _starpoint_status(db, client.id, client.settings)
        )
    )

    permit_rows = await _load_permit_configs(db, client.id)
    for permit_type, permit_key in _PERMIT_KEY_BY_TYPE.items():
        connectors.append(
            await _safe(
                permit_key,
                lambda permit_type=permit_type, permit_key=permit_key: _permit_status(
                    permit_key, permit_rows.get(permit_type)
                ),
            )
        )

    connectors.append(await _safe("fmcsa", lambda: _fmcsa_status(db, client)))
    connectors.append(await _safe("psp", _psp_status))
    connectors.append(await _safe("clearinghouse", _clearinghouse_status))

    connectors.append(
        await _safe("telegram_molly", lambda: _telegram_molly_status(db, client.id))
    )

    connectors.extend(
        await _safe_many(
            ["inbox_email", "inbox_phone", "inbox_telegram"],
            lambda: _inbox_statuses(db, client.id),
        )
    )

    seen = {c.key for c in connectors}
    missing = [k for k in HUB_CONNECTOR_KEYS if k not in seen]
    if missing:  # pragma: no cover — defensive; every key above is populated
        logger.warning("integrations_hub_missing_keys", keys=missing)
        connectors.extend(HubConnectorStatus(key=k, status="unknown") for k in missing)

    return HubStatusRead(connectors=connectors, generated_at=datetime.now(UTC))
