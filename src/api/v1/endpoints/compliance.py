import asyncio
import functools
import inspect
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.exceptions import Conflict as DomainConflict
from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.integrations.fmcsa import (
    INSPECTION_FACILITY_MAP,
    decode_crash_condition,
    get_socrata_service,
)
from fleetmule_core.integrations.fmcsa.fmcsa_service import get_fmcsa_service
from fleetmule_core.models.carrier import Alert, AlertSeverity, AlertStatus
from fleetmule_core.models.dispute import Dispute, DisputeStatus, Lawyer
from fleetmule_core.models.document import EntityDocument, EntityType
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.fmcsa import (
    FmcsaCarrierProfile,
    FmcsaCrash,
    FmcsaInspection,
    FmcsaInsurance,
    FmcsaViolation,
    ViolationType,
)
from fleetmule_core.services import compliance_service, fleet_service
from fleetmule_core.services.basic_measure_service import (
    compute_inspection_total_severity_weight,
)
from fleetmule_core.services.basics_history_window import (
    DEFAULT_HISTORY_MONTHS,
    MAX_HISTORY_MONTHS,
)
from fleetmule_core.services.compliance_service import (
    AlertAcknowledgmentError,
    DocumentSlotCounts,
    generate_client_alerts,
    summarize_document_status,
)
from fleetmule_core.services.sms_clean_rate import (
    DEFAULT_WINDOW_DAYS,
    compute_sms_clean_stats,
    window_cutoff,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.compliance import (
    ACK_RULES_IN_CORE,
    AlertAcknowledge,
    AlertAcknowledgmentRead,
    AlertBulkAcknowledge,
    AlertBulkAcknowledgeResponse,
    AlertComment,
    AlertGenerateResponse,
    AlertRead,
    AlertReopen,
    AlertSummary,
    BasicCsaTrend,
    BasicMeasureHistoryPoint,
    BasicPercentileScore,
    BasicPredictionAssumptions,
    BasicPredictionMonth,
    BasicPredictionResponse,
    BasicsByVinResponse,
    BasicsMeasureHistoryResponse,
    BasicsTrajectoryPoint,
    BasicsTrajectoryResponse,
    BasicTrendWindow,
    CarrierProfileRead,
    CarrierSafetyOverview,
    ComplianceBasicsPercentilesResponse,
    ComplianceBasicsResponse,
    CrashRead,
    CsaTrendResponse,
    DocumentSlotCountsRead,
    DocumentStatusSummary,
    InspectionCsaImpact,
    InspectionDriverAssign,
    InspectionDriverSuggestionDecision,
    InspectionDriverSuggestionDecisionResult,
    InspectionDriverSuggestionRead,
    InspectionKpiStats,
    InspectionLinkAcknowledgement,
    InspectionLinkAcknowledgementResult,
    InspectionRead,
    InspectionUpdate,
    InspectionVehicleAssign,
    InsuranceRecordRead,
    LinkingResultRead,
    ManualInspectionCreate,
    OutOfServiceTier,
    SyncResponse,
    SyncStatusRead,
    VinBasicImpactItem,
    ViolationRead,
    ViolationWithBasic,
)

logger = structlog.get_logger(__name__)

# FMCSA records grow without bound — a long-lived carrier accumulates thousands
# of inspections and tens of thousands of violations. These routes return a
# plain array (no page envelope, because the web app reads them directly), so
# the bound has to live on the query itself: without it every row is
# materialised into memory and serialised on every call.
LIST_LIMIT_DEFAULT = 500
LIST_LIMIT_MAX = 2000

router = APIRouter()
alerts_router = APIRouter()
#: Mounted without an ``agent:*`` tag (``api.py``): acknowledging an inspection
#: takes it out of the "not yet linked" warning, which is a person's call.
inspection_ack_router = APIRouter()

#: Whether the ``fleetmule-core`` pin carries the acknowledgement columns and
#: service. Until it does, the acknowledgement routes answer 503 and every
#: inspection reads as not acknowledged. Delete with the pin bump past the
#: release carrying ``set_inspection_link_acknowledgement``.
INSPECTION_LINK_ACK_IN_CORE = hasattr(
    fleet_service, "set_inspection_link_acknowledgement"
)

#: Whether the ``fleetmule-core`` pin carries suggested drivers for inspections
#: (``fmcsa_inspection_driver_suggestions`` and its services). Until it does,
#: the suggestion routes answer 503 and every inspection lists none. Delete it,
#: and ``requires_inspection_driver_suggestions_core`` in ``tests/conftest.py``,
#: with the pin bump past the release carrying
#: ``decide_inspection_driver_suggestions`` — the same commit makes the
#: ``fmcsa_inspection_driver_suggestions`` exclusion in
#: ``services/molly_query/catalog/exposure.py`` unconditional and regenerates
#: ``docs/molly-query/COLUMN-REVIEW.md``, which gains that table.
INSPECTION_DRIVER_SUGGESTIONS_IN_CORE = hasattr(
    fleet_service, "decide_inspection_driver_suggestions"
)


# ---------- FMCSA basics TTL cache ----------


@dataclass
class _CachedBasics:
    data: "ComplianceBasicsResponse"
    expires_at: float  # time.monotonic() deadline
    shape_version: int = 1


# DOT|client_id|include_adjusted|dispute_version → cached response; single-process.
_basics_cache: dict[str, _CachedBasics] = {}
_BASICS_CACHE_TTL_SECONDS: int = 30 * 60  # 30 minutes; cleared on Sync
# Bump when BASIC response enrichment shape changes (forces rebuild).
_BASICS_CACHE_SHAPE_VERSION: int = 4  # dispute-adjusted fields + composite cache key
# Per-DOT locks prevent stampede on cold cache misses.
_basics_locks: dict[str, asyncio.Lock] = {}


def _basics_lock_for(dot: str) -> asyncio.Lock:
    lock = _basics_locks.get(dot)
    if lock is None:
        lock = asyncio.Lock()
        _basics_locks[dot] = lock
    return lock


def _basics_cache_key(
    dot: str,
    client_id: int,
    include_adjusted: bool,
    dispute_version: str,
) -> str:
    return f"{dot}|{client_id}|{int(include_adjusted)}|{dispute_version}"


def _parse_basics_cache_key(key: str) -> tuple[str, str, str, str] | None:
    parts = key.split("|")
    if len(parts) != 4:
        return None
    return parts[0], parts[1], parts[2], parts[3]


def invalidate_basics_cache(
    *, usdot_number: str | None = None, client_id: int | None = None
) -> None:
    """Drop in-process BASIC cache entries for a carrier (all flags/versions)."""
    if not usdot_number and client_id is None:
        return
    stale: list[str] = []
    for key in _basics_cache:
        parsed = _parse_basics_cache_key(key)
        if parsed is None:
            # Legacy DOT-only keys from shape_version < 4.
            if usdot_number and key == usdot_number:
                stale.append(key)
            continue
        k_dot, k_cid, _flag, _ver = parsed
        if usdot_number and k_dot == usdot_number:
            stale.append(key)
        elif client_id is not None and k_cid == str(client_id):
            stale.append(key)
    for key in stale:
        _basics_cache.pop(key, None)


def _get_fresh_basics_cache(key: str, now: float) -> ComplianceBasicsResponse | None:
    cached = _basics_cache.get(key)
    if cached is None or cached.expires_at <= now:
        return None
    if cached.shape_version != _BASICS_CACHE_SHAPE_VERSION:
        _basics_cache.pop(key, None)
        return None
    return cached.data


def _stale_basics_cache(
    dot: str, client_id: int, include_adjusted: bool
) -> _CachedBasics | None:
    """Best-effort fallback when FMCSA is unreachable.

    Only a same-flag entry is eligible. Serving an adjusted payload to a
    caller that opted out (or the reverse) would break the include_adjusted
    contract. A different dispute_version of the same flag is fine.
    """
    flag = str(int(include_adjusted))
    candidates: list[_CachedBasics] = []
    for key, cached in _basics_cache.items():
        parsed = _parse_basics_cache_key(key)
        if parsed is None:
            continue
        k_dot, k_cid, k_flag, _ver = parsed
        if k_dot == dot and k_cid == str(client_id) and k_flag == flag:
            candidates.append(cached)
    if not candidates:
        return None
    return max(candidates, key=lambda cached: cached.expires_at)


def _supports_include_dispute_adjustments(fn: Any) -> bool:
    """Return True when callable accepts include_dispute_adjustments kwarg."""
    try:
        return "include_dispute_adjustments" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _attach_include_dispute_adjustments(
    kwargs: dict[str, Any],
    fn: Any,
    *,
    include_adjusted: bool,
    client_id: int,
    unsupported_log_event: str,
) -> dict[str, Any]:
    """Pass ``include_dispute_adjustments`` only when the pinned core supports it.

    Merge-order guard: fleetmule-api can land before a core pin bump. Calling
    ``resolve_basic_scores(..., include_dispute_adjustments=...)`` against an
    older core raises ``TypeError`` and the broad handler turns that into a 502
    for every ``/basics`` caller — including the default ``include_adjusted=
    false`` path. Skip the kwarg when unsupported so today's callers stay up.
    """
    if _supports_include_dispute_adjustments(fn):
        kwargs["include_dispute_adjustments"] = include_adjusted
    elif include_adjusted:
        logger.warning(unsupported_log_event, client_id=client_id)
    return kwargs


def _drop_superseded_basics_cache_entries(
    *,
    dot: str,
    client_id: int,
    include_adjusted: bool,
) -> None:
    """Drop same-flag siblings before storing a fresher dispute_version entry."""
    cache_prefix = _basics_cache_key(dot, client_id, include_adjusted, "")
    stale_keys = [key for key in _basics_cache if key.startswith(cache_prefix)]
    for key in stale_keys:
        _basics_cache.pop(key, None)


async def _dispute_adjustment_cache_version(db: AsyncSession, client_id: int) -> str:
    """Cheap invalidation token: resolved-dispute count + latest timestamp."""
    try:
        result = await db.execute(
            select(
                func.count(Dispute.id),
                func.max(Dispute.resolved_at),
                func.max(Dispute.updated_at),
            ).where(
                Dispute.client_id == client_id,
                Dispute.status == DisputeStatus.resolved,
                Dispute.resolution.is_not(None),
            )
        )
        count, resolved_at, updated_at = result.one()
        stamp = updated_at or resolved_at
        iso = stamp.isoformat() if stamp is not None else "0"
        return f"{int(count or 0)}:{iso}"
    except Exception:
        await db.rollback()
        logger.warning(
            "basics_dispute_version_failed",
            client_id=client_id,
            exc_info=True,
        )
        return "0"


@functools.cache
def _sms_profile_available() -> bool:
    """Whether the pinned ``fleetmule-core`` has the SearchMule SMS profile client.

    It arrives in three merges — the core change and its release tag, then a
    pin bump here, then this code — and nothing enforces that order: this
    repo's test job is disabled, so a branch that lands before the pin bump
    gets a green tick. Without this check, every carrier USDOT change would 500
    *after* committing, and every FMCSA sync would silently skip its CarrierOK
    and carrier refresh, both on an ``ImportError`` from cache invalidation.

    Imports the *submodule*, not a name from the package: a missing name raises
    plain ``ImportError``, which the narrow catch below would not see. And
    ``ModuleNotFoundError`` only, as in ``domain_event_relay._outbox_available``
    — a module that is there and fails to import is a broken release, and must
    propagate rather than be relabelled "not yet". Cached, because Python does
    not cache a missing module and this runs on every sync.
    """
    try:
        import fleetmule_core.integrations.searchmule.sms_profile  # noqa: F401
    except ModuleNotFoundError:
        logger.warning("searchmule_sms_profile_not_in_pinned_core")
        return False
    return True


def invalidate_basics_caches(*dot_numbers: str) -> None:
    """Drop in-process BASIC / SMS Output / SearchMule caches for these USDOTs."""
    from fleetmule_core.integrations.fmcsa.fmcsa_sms_output_service import (
        clear_sms_output_cache,
    )
    from fleetmule_core.integrations.searchmule import (
        clear_basics_history_cache,
        clear_basics_percentiles_cache,
    )

    clear_sms_profile_cache = None
    if _sms_profile_available():
        from fleetmule_core.integrations.searchmule.sms_profile import (
            clear_sms_profile_cache,
        )

    seen: set[str] = set()
    for raw in dot_numbers:
        dot = (raw or "").strip()
        if not dot or dot in seen:
            continue
        seen.add(dot)
        # Keys are dot|client_id|flag|version now; this also drops legacy DOT keys.
        invalidate_basics_cache(usdot_number=dot)
        clear_sms_output_cache(dot)
        clear_basics_percentiles_cache(dot)
        # Held for 30 minutes like the percentile cache, so a sync that skips
        # it leaves the History tab showing pre-sync numbers while every other
        # tab has moved. Same for the Trajectory tab's SMS profile.
        clear_basics_history_cache(dot)
        if clear_sms_profile_cache is not None:
            clear_sms_profile_cache(dot)


async def _with_carrierok_sms_overlay(
    db: AsyncSession,
    dot: str,
    response: ComplianceBasicsResponse,
) -> ComplianceBasicsResponse:
    """Overlay cached CarrierOK measures/percentiles/ISS; enqueue a lazy refresh.

    Peer group, inspections, and violations on ``basic_scores`` are unchanged.
    The in-process FMCSA cache is *not* mutated — overlay is applied per request
    so a background refresh is visible without waiting for the 30m TTL.
    """
    from fleetmule_core.services.carrierok_sms_service import (
        enqueue_refresh_if_needed,
        get_snapshot_record,
        is_carrierok_enabled,
        overlay_carrierok_basics,
        snapshot_from_record,
    )

    if not is_carrierok_enabled():
        return response

    record = await get_snapshot_record(db, dot)
    await enqueue_refresh_if_needed(db, dot, record)
    parsed = snapshot_from_record(record)
    if parsed is None:
        return response

    overlaid_scores = overlay_carrierok_basics(response.basic_scores, parsed)
    overview = response.carrier_overview
    iss_update: dict[str, object] = {}
    if parsed.iss_value is not None:
        iss_update["iss_score"] = parsed.iss_value
    if parsed.iss_recommendation is not None:
        iss_update["iss_recommendation"] = parsed.iss_recommendation
    if parsed.iss_recommendation_reason is not None:
        iss_update["iss_recommendation_reason"] = parsed.iss_recommendation_reason
    # The threshold is a published FMCSA constant, so it ships whenever the
    # vendor gave us any ISS value at all — the UI needs it to draw the bar.
    if parsed.iss_numeric is not None:
        iss_update["iss_numeric"] = parsed.iss_numeric
        iss_update["iss_threshold"] = parsed.iss_threshold
        iss_update["iss_band"] = parsed.iss_band_key
        iss_update["iss_band_label"] = parsed.iss_band_label
        iss_update["iss_band_meaning"] = parsed.iss_band_meaning
        iss_update["iss_exceeds_threshold"] = parsed.iss_exceeds_threshold
    if overview is None and iss_update:
        overview = CarrierSafetyOverview(**iss_update)
    elif overview is not None and iss_update:
        overview = overview.model_copy(update=iss_update)
    oos_tiers = [
        OutOfServiceTier(
            tier_key=row.tier_key,
            label=row.label,
            rate=row.rate,
            national_average=row.national_average,
            above_national_average=row.above_national_average,
            oos_count=row.oos_count,
            inspection_count=row.inspection_count,
        )
        for row in parsed.oos.values()
    ]

    update: dict[str, object] = {
        "basic_scores": overlaid_scores,
        "carrier_overview": overview,
        "source": "mixed",
        "sms_snapshot_date": parsed.snapshot_date,
    }
    # Leave the FMCSA-derived tiers in place when CarrierOK reported none,
    # rather than blanking a card that currently has data.
    if oos_tiers:
        update["oos_tiers"] = oos_tiers
    return response.model_copy(update=update)


# ---------- Alerts ----------

# Alerts carry two independent "type" axes: `entity_type` (which side of the
# fleet the alert is about — driver / vehicle / company) and `category` (the
# specific check: "cdl" or "doc:<Document Type>"). `category` is an open set,
# since required-document types are configured per carrier.
ALERT_ENTITY_TYPES = ("driver", "vehicle", "carrier")

# Alphabetical order on entity_type would read "carrier, driver, vehicle",
# which is not how an operator thinks about a fleet. Rank explicitly so
# ?sort_by=type groups drivers, then vehicles, then company-level alerts.
_ENTITY_TYPE_RANK = sa.case(
    (Alert.entity_type == "driver", 0),
    (Alert.entity_type == "vehicle", 1),
    (Alert.entity_type == "carrier", 2),
    else_=3,
)

_SEVERITY_RANK = sa.case(
    (Alert.severity == AlertSeverity.critical, 0),
    (Alert.severity == AlertSeverity.warning, 1),
    (Alert.severity == AlertSeverity.info, 2),
    else_=3,
)


async def _get_alert_or_404(db: AsyncSession, alert_id: int, client_id: int) -> Alert:
    """Load an alert, enforcing carrier scope (404 rather than 403 cross-tenant)."""
    result = await db.exec(
        select(Alert).where(Alert.id == alert_id, Alert.client_id == client_id)
    )
    alert = result.one_or_none()
    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found"
        )
    return alert


async def _alert_reads(
    db: AsyncSession, client_id: int, alerts: list[Alert]
) -> list[AlertRead]:
    """``AlertRead`` for each alert, carrying its newest noted acknowledgment.

    One query for the whole list: a returning alert shows that acknowledgment
    and offers its note back (``reacknowledge_alert``).
    """
    last = (
        await compliance_service.latest_acknowledgments(
            db, client_id=client_id, alert_ids=[a.id for a in alerts]
        )
        if ACK_RULES_IN_CORE
        else {}
    )
    reads = []
    for alert in alerts:
        read = AlertRead.model_validate(alert, from_attributes=True)
        entry = last.get(alert.id)
        if entry is not None:
            read.last_acknowledgment = AlertAcknowledgmentRead.model_validate(
                entry, from_attributes=True
            )
        reads.append(read)
    return reads


async def _alert_read(db: AsyncSession, alert: Alert) -> AlertRead:
    return (await _alert_reads(db, alert.client_id, [alert]))[0]


# list_alerts has no operation_id and no ``agent:*`` tag on purpose: the
# compliance specialist already has a direct (Tier-1) ``list_alerts`` /
# ``get_alert`` tool that returns the alert ids the write operations below
# need (``reopen_alert``, ``acknowledge_alerts_bulk``, ``add_alert_comment``).
# A manifest operation of the same name would shadow it (CA-01).
@alerts_router.get(
    "/alerts",
    response_model=FleetPage[AlertRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
)
async def list_alerts(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    status_filter: AlertStatus | None = None,
    severity: AlertSeverity | None = None,
    category: str | None = None,
    entity_type: str | None = Query(
        None,
        description="Filter by alert type: driver, vehicle, or carrier (company-level).",
    ),
) -> Any:
    """List alerts for a client, with optional filters.

    Default ordering is severity (critical → warning → info) then newest
    first, so the most urgent alerts always appear on page 1 even when
    there are thousands.  Callers can override via ``?sort_by=created_at``
    to get pure chronological order, or ``?sort_by=type`` to group by
    driver / vehicle / company-level with severity as the tiebreaker.

    Filtering by ``entity_type`` must happen here rather than in the client:
    the response is paginated, so a client-side type filter would only ever
    see the alerts that happened to land on the current page.
    """
    stmt = select(Alert).where(Alert.client_id == client.id)

    if status_filter is not None:
        stmt = stmt.where(Alert.status == status_filter)
    if severity is not None:
        stmt = stmt.where(Alert.severity == severity)
    if category is not None:
        stmt = stmt.where(Alert.category == category)
    if entity_type is not None:
        if entity_type not in ALERT_ENTITY_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=("entity_type must be one of: " + ", ".join(ALERT_ENTITY_TYPES)),
            )
        stmt = stmt.where(Alert.entity_type == entity_type)

    if sort.sort_by == "type":
        # Type-first, but still severity-ordered inside each type band —
        # a critical driver alert outranks an informational one.
        direction = (
            _ENTITY_TYPE_RANK.asc()
            if sort.sort_order == "asc"
            else _ENTITY_TYPE_RANK.desc()
        )
        stmt = stmt.order_by(direction, _SEVERITY_RANK.asc(), Alert.created_at.desc())
    elif sort.sort_by:
        # Explicit caller-requested sort — honour it as before.
        stmt = apply_sorting(
            stmt,
            sort,
            allowed_columns={
                "created_at": Alert.created_at,
                "severity": Alert.severity,
                "category": Alert.category,
                "entity_type": Alert.entity_type,
                "entity_name": Alert.entity_name,
                "acknowledged_at": Alert.acknowledged_at,
            },
            default_column=Alert.created_at,
        )
    else:
        # Default: severity rank (critical=0, warning=1, info=2, NULL=3)
        # then newest first within each severity band.
        stmt = stmt.order_by(_SEVERITY_RANK.asc(), Alert.created_at.desc())

    async def transform(items: list[Alert]) -> list[AlertRead]:
        return await _alert_reads(db, client.id, items)

    return await paginate(db, stmt, transformer=transform)


@alerts_router.get(
    "/alerts/categories",
    response_model=list[str],
    tags=["agent:compliance"],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="list_alert_categories",
    openapi_extra=agent_brief(
        "Lists the distinct compliance alert categories in use (e.g. 'doc:<Document Type>') for one status. Categories only, not alerts; counts: get_alerts_summary.",
        params={
            "status_filter": "Alert status to take categories from: active (default), acknowledged, resolved or dismissed.",
        },
    ),
)
async def list_alert_categories(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    status_filter: AlertStatus | None = AlertStatus.active,
) -> Any:
    """Distinct alert categories currently in use by this carrier.

    Categories are an open set (``doc:<Document Type>`` follows the carrier's
    own required-documents configuration), so the category filter dropdown has
    to be built from the data rather than a hardcoded list.
    """
    stmt = select(Alert.category).where(Alert.client_id == client.id).distinct()
    if status_filter is not None:
        stmt = stmt.where(Alert.status == status_filter)
    result = await db.exec(stmt)
    return sorted(c for c in result.all() if c)


@alerts_router.post(
    "/alerts/generate",
    response_model=AlertGenerateResponse,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
)
async def trigger_alert_generation(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Manually trigger a compliance scan for this client."""
    counts = await generate_client_alerts(client.id, db)
    await db.commit()
    return AlertGenerateResponse(**counts)


@alerts_router.get(
    "/alerts/summary",
    response_model=AlertSummary,
    tags=["agent:compliance"],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_alerts_summary",
    openapi_extra=agent_brief(
        "Counts the carrier's ACTIVE compliance alerts by severity and by driver/vehicle/carrier, plus how many are acknowledged. Counts only, not the alerts themselves.",
    ),
)
async def alerts_summary(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get alert counts by severity and type for the dashboard widget and tabs.

    Severity counts and ``total`` cover active alerts only — acknowledged
    alerts are deliberately excluded from "needs attention" surfaces, and are
    reported separately in ``acknowledged`` so the tab badge stays accurate.
    """
    stmt = (
        select(Alert.severity, func.count())
        .where(Alert.client_id == client.id, Alert.status == AlertStatus.active)
        .group_by(Alert.severity)
    )
    result = await db.execute(stmt)
    rows = result.all()

    counts = {row[0]: row[1] for row in rows}
    total = sum(counts.values())

    type_stmt = (
        select(Alert.entity_type, func.count())
        .where(Alert.client_id == client.id, Alert.status == AlertStatus.active)
        .group_by(Alert.entity_type)
    )
    type_rows = (await db.execute(type_stmt)).all()
    by_entity_type = {(row[0] or "other"): row[1] for row in type_rows}

    ack_stmt = (
        select(func.count())
        .select_from(Alert)
        .where(
            Alert.client_id == client.id,
            Alert.status == AlertStatus.acknowledged,
        )
    )
    acknowledged = (await db.execute(ack_stmt)).scalar_one()

    return AlertSummary(
        total=total,
        critical=counts.get(AlertSeverity.critical, 0),
        warning=counts.get(AlertSeverity.warning, 0),
        info=counts.get(AlertSeverity.info, 0),
        acknowledged=acknowledged,
        by_entity_type=by_entity_type,
    )


def _slot_counts_read(counts: DocumentSlotCounts) -> DocumentSlotCountsRead:
    return DocumentSlotCountsRead(
        ok=counts.ok,
        missing=counts.missing,
        expired=counts.expired,
        required_slots=counts.required_slots,
        active_units=counts.active_units,
        ok_percent=counts.ok_percent,
    )


# On alerts_router (mounted without agent:compliance) so Molly does not
# inherit this expensive fleet-wide scan as a tool. Do not move to `router`.
@alerts_router.get(
    "/documents/summary",
    response_model=DocumentStatusSummary,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="get_document_status_summary",
)
async def document_status_summary(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Fleet-wide required-document slot counts for the Documents analytics page.

    Same presence/expiry rules as the Alerts scan (active drivers and vehicles,
    Main-folder required types, rejected rows ignored). Read-only — does not
    expire documents or write alerts. Gated on ``documents.view`` so anyone
    who can open the Documents tab can open Analytics. Intentionally not an
    agent tool: the scan is expensive and the UI only fetches it on click.
    """
    snapshot = await summarize_document_status(db, client)
    return DocumentStatusSummary(
        carrier_name=snapshot.carrier_name,
        drivers=_slot_counts_read(snapshot.drivers),
        vehicles=_slot_counts_read(snapshot.vehicles),
    )


# ---------- Alert acknowledgment ----------
#
# Acknowledging records who saw an alert and why — a note is required — without
# claiming the underlying condition is fixed. It moves the alert out of
# `active` for seven days (fm-core's `ACKNOWLEDGMENT_HIDE_DAYS`), or until the
# scan finds it got worse; every active-alert surface already filters on
# `status == active`, so the alert drops out of the alerts list, the "needs
# attention" card, the severity summary and the scheduled compliance report
# without those call sites changing. An expired dispatch-blocking item is the
# exception: acknowledging records that the fleet manager was informed and the
# alert stays active (`AlertRead.dispatch_blocking`).
#
# Gated on `compliance.alerts.acknowledge` rather than `compliance.manage`:
# driver_ops and fleet_manager own the driver and vehicle alerts respectively
# but do not hold `compliance.manage`, and they are exactly who should be
# clearing these.


@alerts_router.post(
    "/alerts/{alert_id}/acknowledge",
    response_model=AlertRead,
    dependencies=[Depends(require_carrier_permission("compliance.alerts.acknowledge"))],
    operation_id="acknowledge_alert",
)
async def acknowledge_alert(
    alert_id: int,
    body: AlertAcknowledge,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Acknowledge an active alert with the reason in ``note``.

    Hides it for seven days, unless it is an expired dispatch-blocking item:
    that stays active, with the acknowledgment recorded as the fleet manager
    informed.
    """
    alert = await _get_alert_or_404(db, alert_id, client.id)
    try:
        alert = await compliance_service.acknowledge_alert(
            db, alert=alert, actor=current_user, note=body.note
        )
    except AlertAcknowledgmentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    await db.commit()
    await db.refresh(alert)
    return await _alert_read(db, alert)


# Untagged, like `acknowledge_alert`: the one click copies a note somebody else
# wrote under the clicker's name, which is a person's call on a note they can
# see. Molly acknowledges with the user's own words through her own tool.
@alerts_router.post(
    "/alerts/{alert_id}/reacknowledge",
    response_model=AlertRead,
    dependencies=[Depends(require_carrier_permission("compliance.alerts.acknowledge"))],
    operation_id="reacknowledge_alert",
)
async def reacknowledge_alert(
    alert_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Acknowledge an alert again with its last acknowledgment's note.

    The acknowledgment is the caller's and dated now; the note keeps the date
    it was first written. 409 when the alert is already acknowledged, resolved,
    or has no earlier note to reuse.
    """
    if not ACK_RULES_IN_CORE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Re-acknowledging is not available yet",
        )
    alert = await _get_alert_or_404(db, alert_id, client.id)
    try:
        alert = await compliance_service.reacknowledge_alert(
            db, alert=alert, actor=current_user
        )
    except AlertAcknowledgmentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    await db.commit()
    await db.refresh(alert)
    return await _alert_read(db, alert)


@alerts_router.post(
    "/alerts/{alert_id}/reopen",
    response_model=AlertRead,
    tags=["agent:compliance"],
    dependencies=[Depends(require_carrier_permission("compliance.alerts.acknowledge"))],
    operation_id="reopen_alert",
    openapi_extra=agent_action(
        "acknowledge_alert",
        brief="Undoes an acknowledgment: returns the alert to the active list with an optional note; only for acknowledged alerts. Sends nothing. Not for resolved alerts.",
        params={
            "alert_id": "Id of the acknowledged compliance alert to reopen.",
            "note": "Optional reason for reopening, max 2000 chars.",
        },
    ),
)
async def reopen_alert(
    alert_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    # Defaulted because every field is optional, so a bare call is a valid
    # one; required, a bare call was a 422 naming only the body.
    body: AlertReopen = AlertReopen(),
) -> Any:
    """Undo an acknowledgment, returning the alert to the active list."""
    alert = await _get_alert_or_404(db, alert_id, client.id)
    try:
        alert = await compliance_service.reopen_alert(
            db, alert=alert, actor=current_user, note=body.note
        )
    except AlertAcknowledgmentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    await db.commit()
    await db.refresh(alert)
    return await _alert_read(db, alert)


@alerts_router.post(
    "/alerts/acknowledge-bulk",
    response_model=AlertBulkAcknowledgeResponse,
    tags=["agent:compliance"],
    dependencies=[Depends(require_carrier_permission("compliance.alerts.acknowledge"))],
    operation_id="acknowledge_alerts_bulk",
    openapi_extra=agent_action(
        "acknowledge_alert",
        brief="Acknowledges up to 200 active compliance alerts at once with one shared note (required); no messages. Skipped ones are reported back. reopen_alert undoes one.",
        params={
            "alert_ids": "Ids of the alerts to acknowledge, 1-200 integers. Alerts already acknowledged, resolved or unknown are skipped and listed in the result.",
            "note": "Required reason shared by every alert, e.g. 'Reviewed with driver, renewal in progress'. Max 2000 chars.",
        },
    ),
)
async def acknowledge_alerts_bulk(
    body: AlertBulkAcknowledge,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Acknowledge many alerts at once with a shared, required note.

    Alerts that are not in an acknowledgeable state (already acknowledged, or
    resolved by a scan that ran since the list was fetched) are reported in
    ``skipped`` instead of failing the whole batch. IDs belonging to another
    carrier are skipped the same way — they are never touched. Each
    acknowledged alert's ``status`` says whether it was hidden: one still
    ``active`` was recorded without being hidden, because it is expired and
    blocks dispatch.
    """
    result = await db.exec(
        select(Alert).where(
            Alert.id.in_(body.alert_ids),
            Alert.client_id == client.id,
        )
    )
    found = list(result.all())
    found_ids = {a.id for a in found}

    acknowledged, skipped = await compliance_service.acknowledge_alerts_bulk(
        db, alerts=found, actor=current_user, note=body.note
    )
    skipped.extend(
        {"alert_id": missing, "reason": "Alert not found"}
        for missing in body.alert_ids
        if missing not in found_ids
    )
    await db.commit()

    return AlertBulkAcknowledgeResponse(
        acknowledged=await _alert_reads(db, client.id, acknowledged),
        skipped=skipped,
    )


@alerts_router.get(
    "/alerts/{alert_id}/acknowledgments",
    response_model=list[AlertAcknowledgmentRead],
    tags=["agent:compliance"],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_alert_acknowledgments",
    openapi_extra=agent_brief(
        "Shows the history of one compliance alert: acknowledgments, reopens and comments, oldest first, with who and when. Alert counts: get_alerts_summary.",
        params={
            "alert_id": "Id of the compliance alert.",
        },
    ),
)
async def get_alert_acknowledgments(
    alert_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Full acknowledge / reopen / comment history for an alert, oldest first."""
    await _get_alert_or_404(db, alert_id, client.id)
    return await compliance_service.list_alert_acknowledgments(db, alert_id=alert_id)


@alerts_router.post(
    "/alerts/{alert_id}/comments",
    response_model=AlertAcknowledgmentRead,
    status_code=status.HTTP_201_CREATED,
    tags=["agent:compliance"],
    dependencies=[Depends(require_carrier_permission("compliance.alerts.acknowledge"))],
    operation_id="add_alert_comment",
    openapi_extra=agent_action(
        "add_note",
        brief="Adds a note to one compliance alert's history without changing its status; sends nothing. Not for clearing it: acknowledge. A comment cannot be edited.",
        params={
            "alert_id": "Id of the compliance alert to comment on.",
            "note": "Comment text, 1-2000 chars.",
        },
    ),
)
async def add_alert_comment(
    alert_id: int,
    body: AlertComment,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Add a comment to an alert's history without changing its status."""
    alert = await _get_alert_or_404(db, alert_id, client.id)
    entry = await compliance_service.add_alert_comment(
        db, alert=alert, actor=current_user, note=body.note
    )
    await db.commit()
    await db.refresh(entry)
    return entry


# ---------- FMCSA Compliance Data ----------


@router.get(
    "/basics",
    response_model=ComplianceBasicsResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_basic_scores",
    openapi_extra=agent_brief(
        "Carrier's current FMCSA SMS BASIC scores plus inspection, OOS and crash totals (cached 30 min). Percentiles: get_basic_percentiles. Needs a DOT number.",
    ),
)
async def get_basic_scores(
    current_user: CurrentUser,
    client: ClientDep,
    db: AsyncSessionDep,
    include_adjusted: bool = Query(
        False,
        description=(
            "Include dispute-adjusted measures from resolved DataQs. "
            "Off by default so existing callers keep today's numbers."
        ),
    ),
) -> Any:
    """Get BASIC scores for this client from FMCSA SMS.

    Results are cached in-process for 30 minutes — FMCSA data changes at most
    daily, so this eliminates the cold-path cost for repeat callers.
    Stale cache is returned as a fallback when FMCSA is unreachable.

    Cold path: QCMobile + SMS Output fetch in parallel, then local BASIC
    measures from synced inspections. Per-DOT singleflight avoids stampedes.
    """
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    dot = client.usdot_number
    dispute_version = (
        await _dispute_adjustment_cache_version(db, client.id)
        if include_adjusted
        else "0"
    )
    cache_key = _basics_cache_key(dot, client.id, include_adjusted, dispute_version)
    now = time.monotonic()

    hit = _get_fresh_basics_cache(cache_key, now)
    if hit is not None:
        return await _with_carrierok_sms_overlay(db, dot, hit)

    async with _basics_lock_for(dot):
        # Another waiter may have filled the cache while we awaited the lock.
        now = time.monotonic()
        hit = _get_fresh_basics_cache(cache_key, now)
        if hit is not None:
            return await _with_carrierok_sms_overlay(db, dot, hit)

        stale = _stale_basics_cache(dot, client.id, include_adjusted)
        try:
            from fleetmule_core.integrations.fmcsa.fmcsa_sms_output_service import (
                fetch_sms_output_scores,
            )
            from fleetmule_core.models.fmcsa import FmcsaCarrierProfile
            from fleetmule_core.services.basic_scores_service import (
                resolve_basic_scores,
            )

            fmcsa_service = get_fmcsa_service()

            # QCMobile (often cached 1h) + SMS Output (30m TTL) in parallel.
            # Do not share the DB session across concurrent awaits.
            carrier_res, sms_res = await asyncio.gather(
                fmcsa_service.get_carrier_by_dot(dot),
                fetch_sms_output_scores(dot, is_passenger_carrier=False),
                return_exceptions=True,
            )

            if isinstance(carrier_res, BaseException):
                if stale:
                    logger.warning(
                        "fmcsa_fetch_failed_returning_stale",
                        dot=dot,
                        error=str(carrier_res),
                    )
                    return await _with_carrierok_sms_overlay(db, dot, stale.data)
                logger.error("Failed to fetch BASIC scores", error=str(carrier_res))
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Failed to fetch data from FMCSA",
                ) from carrier_res

            carrier = carrier_res
            sms_scores: list = []
            if isinstance(sms_res, BaseException):
                logger.warning(
                    "sms_output_parallel_fetch_failed",
                    dot=dot,
                    error=str(sms_res),
                )
            else:
                sms_scores = sms_res

            # Passenger carriers use a different SMS Output dataset.
            if carrier.is_passenger_carrier:
                try:
                    sms_scores = await fetch_sms_output_scores(
                        dot, is_passenger_carrier=True
                    )
                except Exception as exc:
                    logger.warning(
                        "sms_output_passenger_fetch_failed",
                        dot=dot,
                        error=str(exc),
                    )
                    sms_scores = []

            profile_result = await db.execute(
                select(FmcsaCarrierProfile).where(
                    FmcsaCarrierProfile.client_id == client.id
                )
            )
            profile = profile_result.scalar_one_or_none()

            pu = carrier.total_power_units
            if pu is None and profile is not None:
                pu = profile.total_power_units
            mileage = carrier.mcs150_mileage
            if mileage is None and profile is not None:
                mileage = profile.mcs150_mileage

            resolve_kwargs = _attach_include_dispute_adjustments(
                {
                    "db": db,
                    "client_id": client.id,
                    "dot_number": dot,
                    "qcmobile_basics": carrier.basics,
                    "is_passenger_carrier": carrier.is_passenger_carrier or False,
                    "fmcsa_service": fmcsa_service,
                    "total_power_units": pu,
                    "mcs150_mileage": mileage,
                    "sms_scores": sms_scores,
                },
                resolve_basic_scores,
                include_adjusted=include_adjusted,
                client_id=client.id,
                unsupported_log_event=(
                    "adjusted_basics_requested_but_core_does_not_support_it"
                ),
            )

            basic_scores, source = await resolve_basic_scores(**resolve_kwargs)

            carrier_overview = CarrierSafetyOverview(
                safety_rating=carrier.safety_rating,
                safety_rating_date=carrier.safety_rating_date,
                entity_status=carrier.entity_status,
                authority_status=carrier.authority_status,
                operation_classification=carrier.operation_classification,
                total_drivers=carrier.total_drivers,
                total_power_units=carrier.total_power_units,
                iss_score=carrier.iss_score,
                mcs150_date=carrier.mcs150_date,
                mcs150_mileage=carrier.mcs150_mileage,
                mcs150_outdated=carrier.mcs150_outdated,
                out_of_service_date=carrier.out_of_service_date,
                driver_oos_rate_national_average=carrier.driver_oos_rate_national_average,
                vehicle_oos_rate_national_average=carrier.vehicle_oos_rate_national_average,
            )
            response = ComplianceBasicsResponse(
                basic_scores=basic_scores,
                inspections_total=carrier.inspections_total,
                inspections_vehicle_oos_rate=carrier.inspections_vehicle_oos_rate,
                inspections_driver_oos_rate=carrier.inspections_driver_oos_rate,
                crashes_total=carrier.crashes_total,
                crashes_fatal=carrier.crashes_fatal,
                crashes_injury=carrier.crashes_injury,
                crashes_tow=carrier.crashes_tow,
                carrier_overview=carrier_overview,
                source=source,
            )

            _drop_superseded_basics_cache_entries(
                dot=dot,
                client_id=client.id,
                include_adjusted=include_adjusted,
            )
            _basics_cache[cache_key] = _CachedBasics(
                data=response,
                expires_at=time.monotonic() + _BASICS_CACHE_TTL_SECONDS,
                shape_version=_BASICS_CACHE_SHAPE_VERSION,
            )
            return await _with_carrierok_sms_overlay(db, dot, response)
        except HTTPException:
            raise
        except Exception as e:
            if stale:
                logger.warning(
                    "fmcsa_fetch_failed_returning_stale", dot=dot, error=str(e)
                )
                return await _with_carrierok_sms_overlay(db, dot, stale.data)
            logger.error("Failed to fetch BASIC scores", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to fetch data from FMCSA",
            ) from e


@router.get(
    "/basics/percentiles",
    response_model=ComplianceBasicsPercentilesResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_basic_percentiles",
    openapi_extra=agent_brief(
        "Current SMS BASIC percentiles with FMCSA intervention thresholds and whether each is exceeded. Percentiles only; measures over time: get_basics_measure_history.",
    ),
)
async def get_basic_percentiles(
    current_user: CurrentUser,
    client: ClientDep,
    db: AsyncSessionDep,
) -> ComplianceBasicsPercentilesResponse:
    """SMS BASIC percentiles + intervention thresholds.

    Prefer a persisted CarrierOK snapshot when one exists. SearchMule remains
    the fallback. CarrierOK HTTP is never on this path — a miss enqueues a
    background refresh.
    """
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    from fleetmule_core.integrations.searchmule import fetch_basics_percentiles
    from fleetmule_core.services.carrierok_sms_service import (
        basics_percentiles_from_snapshot,
        enqueue_refresh_if_needed,
        get_snapshot_record,
        is_carrierok_enabled,
        snapshot_from_record,
    )

    if is_carrierok_enabled():
        record = await get_snapshot_record(db, client.usdot_number)
        await enqueue_refresh_if_needed(db, client.usdot_number, record)
        parsed = snapshot_from_record(record)
        if parsed is not None:
            cok_result = basics_percentiles_from_snapshot(parsed)
            if cok_result.basics:
                return ComplianceBasicsPercentilesResponse(
                    basics=[
                        BasicPercentileScore(
                            category=item.label,
                            category_key=item.category_key,
                            percentile=item.percentile,
                            threshold=item.threshold,
                            exceeds_threshold=item.exceeds_threshold,
                        )
                        for item in cok_result.basics
                    ],
                    source=cok_result.source,
                    snapshot_month=cok_result.snapshot_month,
                    available=True,
                )

    result = await fetch_basics_percentiles(client.usdot_number)
    if result is None or not result.basics:
        return ComplianceBasicsPercentilesResponse(
            available=False,
            source=None if result is None else result.source,
            snapshot_month=None if result is None else result.snapshot_month,
        )

    return ComplianceBasicsPercentilesResponse(
        basics=[
            BasicPercentileScore(
                category=item.label,
                category_key=item.category_key,
                percentile=item.percentile,
                threshold=item.threshold,
                exceeds_threshold=item.exceeds_threshold,
            )
            for item in result.basics
        ],
        source=result.source,
        snapshot_month=result.snapshot_month,
        available=True,
    )


@router.post(
    "/basics/predict",
    response_model=BasicPredictionResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="predict_basic_scores",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="DEPRECATED: projects BASIC measures N months ahead assuming one clean inspection a month. Prefer get_basics_trajectory. Computes only; saves nothing.",
        params={
            "months_ahead": "Months to project, 0-24 (default 12).",
        },
    ),
    deprecated=True,
)
async def predict_basic_scores(
    current_user: CurrentUser,
    client: ClientDep,
    db: AsyncSessionDep,
    months_ahead: int = 12,
    include_adjusted: bool = Query(
        False,
        description=(
            "Include dispute-adjusted series from resolved DataQs alongside "
            "the current trajectory."
        ),
    ),
) -> BasicPredictionResponse:
    """Project local SMS BASIC measures for the next N months.

    **Deprecated** — use GET /basics/trajectory. Kept for one release while
    web main and the fleetmule-agents manifest (predict_basic_scores) still
    call it; removed, with core's project_basic_measures_monthly, once both
    have moved.

    Assumptions:
    - No new violations
    - Power units / mileage unchanged
    - One clean Level-1 inspection each future month (driver + vehicle relevant)

    Uses local SMS Methodology equations (not published SMS Output percentiles).
    Computation can take a few seconds; intended to be user-triggered.
    """
    if months_ahead < 0 or months_ahead > 24:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="months_ahead must be between 0 and 24",
        )

    from fleetmule_core.services.basic_measure_service import (
        project_basic_measures_monthly,
    )

    profile_result = await db.execute(
        select(FmcsaCarrierProfile).where(FmcsaCarrierProfile.client_id == client.id)
    )
    profile = profile_result.scalar_one_or_none()
    pu = profile.total_power_units if profile is not None else None
    mileage = profile.mcs150_mileage if profile is not None else None

    try:
        predict_kwargs = _attach_include_dispute_adjustments(
            {
                "db": db,
                "client_id": client.id,
                "months_ahead": months_ahead,
                "total_power_units": pu,
                "mcs150_mileage": mileage,
                "dot_number": client.usdot_number,
            },
            project_basic_measures_monthly,
            include_adjusted=include_adjusted,
            client_id=client.id,
            unsupported_log_event=(
                "adjusted_prediction_requested_but_core_does_not_support_it"
            ),
        )
        projections = await project_basic_measures_monthly(**predict_kwargs)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(
            "basic_prediction_failed",
            client_id=client.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute BASIC score prediction",
        ) from exc

    return BasicPredictionResponse(
        carrier_id=client.id,
        computed_at=datetime.now(UTC),
        assumptions=BasicPredictionAssumptions(
            no_new_violations=True,
            power_units_unchanged=True,
            clean_level1_inspection_per_month=True,
            months_ahead=months_ahead,
        ),
        months=[
            BasicPredictionMonth(
                offset_months=p.offset_months,
                snap_date=p.snap_date,
                basics=p.basics,
            )
            for p in projections
        ],
    )


@router.get(
    "/basics/trajectory",
    response_model=BasicsTrajectoryResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_basics_trajectory",
    openapi_extra=agent_brief(
        "Projects the SMS BASIC measures for the next 12 monthly releases assuming no new inspections or crashes. Measures, not percentiles. May be unavailable (503).",
    ),
)
async def get_basics_trajectory(
    current_user: CurrentUser,
    client: ClientDep,
) -> BasicsTrajectoryResponse:
    """Projected SMS BASIC *measures* for the next 12 monthly releases.

    From SearchMule's SMS profile, assuming no new inspections or crashes. The
    first point is the current release; each later one is a projected release
    date. Measures only — projected percentiles are estimates and are not
    returned.

    Answers 503 when SearchMule cannot be reached, is unconfigured, answers
    with an error payload, or the pinned core predates the client — unlike ``/basics/history``, which
    degrades a failure to an empty 200, because this tab has no second source
    and offers a retry instead. A DOT SearchMule has no profile for is a 200
    with ``available`` false.
    """
    # Stripped: a whitespace-only DOT passes a bare truthiness check, and the
    # client strips it to nothing — a 503 for what is a configuration problem.
    usdot_number = (client.usdot_number or "").strip()
    if not usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    result = None
    if _sms_profile_available():
        from fleetmule_core.integrations.searchmule.sms_profile import (
            fetch_basics_trajectory,
        )

        result = await fetch_basics_trajectory(usdot_number)
    if result is None:
        # Unconfigured, the upstream failed, or the pinned core predates the
        # client — not "this carrier has no trajectory", which is a 200 with
        # ``available`` false below. Deliberately unlike ``/basics/history``,
        # which degrades a failure to that empty 200: the Trajectory tab has no
        # second source to fall back on, so it offers a retry instead.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="BASIC trajectory is temporarily unavailable",
        )

    if not result.available:
        return BasicsTrajectoryResponse(carrier_id=client.id)

    return BasicsTrajectoryResponse(
        carrier_id=client.id,
        snapshot_date=result.snapshot_date,
        assumption=result.assumption,
        points=[
            BasicsTrajectoryPoint(
                snapshot_date=point.snapshot_date,
                projected=point.snapshot_date != result.snapshot_date,
                measures=point.measures,
            )
            for point in result.points
        ],
        available=True,
    )


@router.get(
    "/basics/by-vin",
    response_model=BasicsByVinResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_basics_by_vin",
    openapi_extra=agent_brief(
        "Each VIN's contribution (severity points per BASIC) to the carrier's current 24-month BASIC measures. Shows which trucks hurt the score, not the score itself.",
    ),
)
async def get_basics_by_vin(
    current_user: CurrentUser,
    client: ClientDep,
    db: AsyncSessionDep,
) -> BasicsByVinResponse:
    """CAB-style per-VIN BASIC impact (weighted severity contribution).

    Returns SMS numerator points per VIN × BASIC for the current 24-month
    window — not full BASIC measures.
    """
    from fleetmule_core.services.basic_measure_service import (
        compute_basic_impacts_by_vin,
    )

    snap_date = datetime.now(UTC).date()
    try:
        rows = await compute_basic_impacts_by_vin(
            db,
            client_id=client.id,
            snap_date=snap_date,
            dot_number=client.usdot_number,
        )
    except Exception as exc:
        logger.error(
            "basics_by_vin_failed",
            client_id=client.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute per-VIN BASIC impacts",
        ) from exc

    return BasicsByVinResponse(
        carrier_id=client.id,
        snap_date=snap_date,
        window_months=24,
        vins=[
            VinBasicImpactItem(
                vin=r.vin,
                vehicle_id=r.vehicle_id,
                impacts=r.impacts,
                total=r.total,
                inspection_count=r.inspection_count,
            )
            for r in rows
        ],
    )


@router.get(
    "/basics/history",
    response_model=BasicsMeasureHistoryResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_basics_measure_history",
    openapi_extra=agent_brief(
        "Monthly SMS BASIC measures (not percentiles), oldest first, for trend charts. Future projection: get_basics_trajectory. Current scores: get_basic_scores.",
        params={
            "months": "Calendar months of history to return, ending at the newest month available.",
        },
    ),
)
async def get_basics_measure_history(
    current_user: CurrentUser,
    client: ClientDep,
    db: AsyncSessionDep,
    months: int = Query(
        DEFAULT_HISTORY_MONTHS,
        ge=1,
        le=MAX_HISTORY_MONTHS,
        description="Calendar months of history to return, ending at the "
        "newest month the answering source reported.",
    ),
) -> BasicsMeasureHistoryResponse:
    """Monthly SMS BASIC *measures*, oldest first.

    Prefers the persisted CarrierOK snapshot (FMCSA-published, never fetched
    over HTTP on this path — a miss enqueues a background refresh). Falls back
    to SearchMule's computed monthly snapshots, the same precedence
    ``/basics/percentiles`` uses. ``provenance`` says which answered, and the
    two are never spliced together.

    Measures only: neither source gives a percentile for every month.
    """
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    from fleetmule_core.services.basics_history_service import (
        get_basic_measure_history,
    )

    history = await get_basic_measure_history(
        db,
        dot_number=client.usdot_number,
        months=months,
    )
    if not history.points:
        # Echo the source that came back empty, as ``/basics/percentiles``
        # does — "which upstream said nothing" is the first question asked
        # when a carrier's History tab is blank.
        return BasicsMeasureHistoryResponse(
            carrier_id=client.id,
            window_months=months,
            source=history.source,
        )

    return BasicsMeasureHistoryResponse(
        carrier_id=client.id,
        window_months=months,
        points=[
            BasicMeasureHistoryPoint(
                period=point.period,
                snapshot_date=point.snapshot_date,
                measures=point.measures,
            )
            for point in history.points
        ],
        source=history.source,
        provenance=history.provenance,
        available=True,
    )


def _inspection_document_exprs():
    """EXISTS + COUNT subqueries for documents attached to an inspection."""
    docs_for_inspection = (
        EntityDocument.entity_type == EntityType.inspection,
        EntityDocument.entity_id == FmcsaInspection.id,
    )
    has_documents_expr = (
        select(1)
        .select_from(EntityDocument)
        .where(*docs_for_inspection)
        .exists()
        .label("has_documents")
    )
    document_count_expr = (
        select(func.count())
        .select_from(EntityDocument)
        .where(*docs_for_inspection)
        .correlate(FmcsaInspection)
        .scalar_subquery()
        .label("document_count")
    )
    return has_documents_expr, document_count_expr


# Active disputes outrank terminal ones when picking a list-row primary.
_ACTIVE_DISPUTE_STATUSES: frozenset[DisputeStatus] = frozenset(
    {
        DisputeStatus.open,
        DisputeStatus.under_review,
        DisputeStatus.awaiting_response,
        DisputeStatus.escalated,
    }
)


@dataclass(frozen=True, slots=True)
class InspectionDisputeSummary:
    """Denormalized primary-dispute fields stamped onto InspectionRead."""

    dispute_id: int
    status: DisputeStatus
    opened_at: datetime
    due_date: date | None
    lawyer_name: str | None
    dispute_count: int


async def _inspection_dispute_map(
    db: AsyncSession,
    client_id: int,
    insp_ids: list[int],
) -> dict[int, InspectionDisputeSummary]:
    """Batch-load the primary dispute for each inspection.

    Scoped by ``Dispute.client_id`` so a foreign tenant's row cannot leak
    onto this carrier's list. When several disputes share an inspection,
    an active status wins; among that pool, newest ``opened_at`` (then id)
    wins. ``has_dispute`` on the read model is derived from this map.
    """
    if not insp_ids:
        return {}

    result = await db.execute(
        select(Dispute, Lawyer.name)
        .select_from(Dispute)
        .outerjoin(Lawyer, Dispute.lawyer_id == Lawyer.id)
        .where(
            Dispute.client_id == client_id,
            Dispute.inspection_id.in_(insp_ids),
        )
        .order_by(Dispute.opened_at.desc(), Dispute.id.desc())
    )

    grouped: dict[int, list[tuple[Dispute, str | None]]] = {}
    for dispute, lawyer_name in result.all():
        if dispute.inspection_id is None:
            continue
        grouped.setdefault(dispute.inspection_id, []).append((dispute, lawyer_name))

    out: dict[int, InspectionDisputeSummary] = {}
    for insp_id, items in grouped.items():
        active = [item for item in items if item[0].status in _ACTIVE_DISPUTE_STATUSES]
        primary, lawyer_name = (active or items)[0]
        if primary.id is None:
            continue
        out[insp_id] = InspectionDisputeSummary(
            dispute_id=primary.id,
            status=primary.status,
            opened_at=primary.opened_at,
            due_date=primary.due_date,
            lawyer_name=lawyer_name,
            dispute_count=len(items),
        )
    return out


def _apply_dispute_summary(
    data: InspectionRead, summary: InspectionDisputeSummary | None
) -> None:
    if summary is None:
        data.has_dispute = False
        data.dispute_id = None
        data.dispute_status = None
        data.dispute_opened_at = None
        data.dispute_due_date = None
        data.dispute_lawyer_name = None
        data.dispute_count = 0
        return
    data.has_dispute = True
    data.dispute_id = summary.dispute_id
    data.dispute_status = summary.status
    data.dispute_opened_at = summary.opened_at
    data.dispute_due_date = summary.due_date
    data.dispute_lawyer_name = summary.lawyer_name
    data.dispute_count = summary.dispute_count


async def _driver_suggestions(
    db: AsyncSessionDep,
    client_id: int,
    inspection_ids: list[int] | None = None,
) -> list[InspectionDriverSuggestionRead]:
    """Pending suggested drivers, newest inspection first; none before the pin."""
    if not INSPECTION_DRIVER_SUGGESTIONS_IN_CORE:
        return []
    if inspection_ids is not None and not inspection_ids:
        return []
    views = await fleet_service.list_pending_driver_suggestions(
        db, client_id=client_id, inspection_ids=inspection_ids
    )
    return [
        InspectionDriverSuggestionRead(
            id=v.id,
            inspection_id=v.inspection_id,
            driver_id=v.driver_id,
            driver_name=f"{v.driver_first_name or ''} {v.driver_last_name or ''}".strip(),
            source=v.source,
            vehicle_id=v.vehicle_id,
            vehicle_unit_number=v.vehicle_unit_number,
            assignment_role=v.assignment_role,
            assignment_start=v.assignment_start,
            assignment_end=v.assignment_end,
            created_at=v.created_at,
        )
        for v in views
    ]


async def _attach_driver_suggestions(
    db: AsyncSessionDep, client_id: int, reads: list[InspectionRead]
) -> None:
    """Fill ``driver_suggestions`` on the reads that have no driver."""
    unlinked = [r.id for r in reads if r.driver_id is None and r.id is not None]
    by_inspection: dict[int, list[InspectionDriverSuggestionRead]] = {}
    for suggestion in await _driver_suggestions(db, client_id, unlinked):
        by_inspection.setdefault(suggestion.inspection_id, []).append(suggestion)
    for read in reads:
        read.driver_suggestions = by_inspection.get(read.id, [])


def _enrich_inspection(
    insp: FmcsaInspection,
    first_name: str | None = None,
    last_name: str | None = None,
    unit_number: str | None = None,
    *,
    has_documents: bool = False,
    document_count: int = 0,
    dispute: InspectionDisputeSummary | None = None,
) -> InspectionRead:
    """Build an enriched InspectionRead from a model + optional JOIN columns."""
    data = InspectionRead.model_validate(insp, from_attributes=True)
    if insp.raw_payload:
        data.license_number = insp.raw_payload.get("license_number")
        data.license_state = insp.raw_payload.get("license_state")
        data.unit_type_desc = insp.raw_payload.get(
            "unit_type_desc"
        ) or insp.raw_payload.get("unit_type_description")
        tw = insp.raw_payload.get("time_weight")
        if tw is not None:
            try:
                data.time_weight = float(tw)
            except (ValueError, TypeError):
                logger.debug("compliance_value_parse_failed", exc_info=True)
        data.county_code_state = insp.raw_payload.get("county_code_state")

        # Location & context
        data.location_desc = insp.raw_payload.get("location_desc")
        data.shipper_name = insp.raw_payload.get("shipper_name")

        # Facility type - decode F/R to Fixed/Roadside
        facility_code = insp.raw_payload.get("insp_facility")
        if facility_code:
            data.insp_facility = INSPECTION_FACILITY_MAP.get(
                facility_code, facility_code
            )

        # Boolean flags
        data.post_acc_ind = insp.raw_payload.get("post_acc_ind") == "Y"
        data.traffic_enf = insp.raw_payload.get("traffic_enf") == "Y"

        # Timing
        data.insp_start_time = insp.raw_payload.get("insp_start_time")
        data.insp_end_time = insp.raw_payload.get("insp_end_time")

        # Vehicle weight
        gcvw = insp.raw_payload.get("gross_comb_veh_wt")
        if gcvw is not None:
            try:
                data.gross_comb_veh_wt = int(gcvw)
            except (ValueError, TypeError):
                logger.debug("compliance_value_parse_failed", exc_info=True)

        # Unit 2 (trailer) details
        data.unit_type_desc2 = insp.raw_payload.get("unit_type_desc2")
        data.unit_make2 = insp.raw_payload.get("unit_make2")
        data.unit_license2 = insp.raw_payload.get("unit_license2")
        data.unit_license_state2 = insp.raw_payload.get("unit_license_state2")
        data.unit_decal_number = insp.raw_payload.get("unit_decal_number")

        # Per-BASIC violation breakdowns (from SMS Input dataset)
        for field in (
            "unsafe_viol",
            "fatigued_viol",
            "dr_fitness_viol",
            "subt_alcohol_viol",
            "vh_maint_viol",
            "hm_viol",
        ):
            val = insp.raw_payload.get(field)
            if val is not None:
                try:
                    setattr(data, field, int(val))
                except (ValueError, TypeError):
                    logger.debug("compliance_value_parse_failed", exc_info=True)

    # Denormalized driver/vehicle names from JOIN
    data.driver_name = f"{first_name} {last_name}".strip() if first_name else None
    data.vehicle_unit_number = unit_number
    data.has_documents = has_documents
    data.document_count = document_count
    _apply_dispute_summary(data, dispute)

    return data


@router.get(
    "/inspections/stats",
    response_model=InspectionKpiStats,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_inspection_kpi_stats",
    openapi_extra=agent_brief(
        "Inspection KPIs for a trailing window (default 2 years): inspection count, clean count and rate, out-of-service count. Optionally for one driver or vehicle.",
        params={
            "driver_id": "Only this Fleetmule driver's inspections; find the id with list_drivers.",
            "vehicle_id": "Only this Fleetmule vehicle's inspections; find the id with list_vehicles.",
            "window_days": "Trailing window in days, 1-3650 (default 730 = 2 years).",
        },
    ),
)
async def get_inspection_kpi_stats(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int | None = None,
    vehicle_id: int | None = None,
    window_days: int = Query(DEFAULT_WINDOW_DAYS, ge=1, le=3650),
) -> InspectionKpiStats:
    """Trailing-window inspection KPIs (count, clean rate, OOS count).

    Clean rate uses exact SMS Appendix A BASIC matching — not ``viol_total``
    and not the progressive lookup used by CSA / BASIC measure scoring.
    History list endpoints are unchanged and may still return older rows.
    """
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    as_of = datetime.now(UTC).date()
    cutoff = window_cutoff(as_of, days=window_days)

    stmt = select(FmcsaInspection).where(
        FmcsaInspection.client_id == client.id,
        FmcsaInspection.inspection_date >= cutoff,
    )
    if driver_id is not None:
        stmt = stmt.where(FmcsaInspection.driver_id == driver_id)
    if vehicle_id is not None:
        stmt = stmt.where(FmcsaInspection.vehicle_id == vehicle_id)

    result = await db.execute(stmt)
    inspections = list(result.scalars().all())
    insp_ids = [insp.id for insp in inspections if insp.id is not None]

    viol_map: dict[int, list[str | None]] = {iid: [] for iid in insp_ids}
    if insp_ids:
        viol_result = await db.execute(
            select(FmcsaViolation.inspection_id, FmcsaViolation.violation_code).where(
                FmcsaViolation.inspection_id.in_(insp_ids)
            )
        )
        for insp_id, code in viol_result.all():
            viol_map.setdefault(int(insp_id), []).append(code)

    payload = [
        {
            "id": insp.id,
            "total_violations_count": insp.total_violations_count or 0,
            "oos_total": insp.oos_total or 0,
            "oos_vehicle": bool(insp.oos_vehicle),
            "oos_driver": bool(insp.oos_driver),
        }
        for insp in inspections
        if insp.id is not None
    ]
    stats = compute_sms_clean_stats(payload, viol_map)
    return InspectionKpiStats(
        window_days=window_days,
        as_of=as_of,
        cutoff_date=cutoff,
        inspections_total=stats.total,
        clean_count=stats.clean,
        clean_rate=stats.clean_rate,
        oos_count=stats.oos,
    )


@router.get(
    "/inspections",
    response_model=list[InspectionRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_inspections",
    openapi_extra=agent_brief(
        "Lists FMCSA inspections, newest first, with linked driver/vehicle, OOS flags, violation counts; filter by driver or vehicle. Totals: get_inspection_kpi_stats.",
        params={
            "driver_id": "Only inspections linked to this Fleetmule driver; find the id with list_drivers.",
            "vehicle_id": "Only inspections linked to this Fleetmule vehicle; find the id with list_vehicles.",
            "limit": "Page size, 1-2000 (default 500).",
            "offset": "Number of rows to skip, for paging (default 0).",
        },
    ),
)
async def get_inspections(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int | None = None,
    vehicle_id: int | None = None,
    limit: int = Query(LIST_LIMIT_DEFAULT, ge=1, le=LIST_LIMIT_MAX),
    offset: int = Query(0, ge=0),
) -> Any:
    """Get inspection records for this client, newest first."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    has_documents_expr, document_count_expr = _inspection_document_exprs()

    stmt = (
        select(
            FmcsaInspection,
            Driver.first_name,
            Driver.last_name,
            Vehicle.unit_number,
            has_documents_expr,
            document_count_expr,
        )
        .outerjoin(Driver, FmcsaInspection.driver_id == Driver.id)
        .outerjoin(Vehicle, FmcsaInspection.vehicle_id == Vehicle.id)
        .where(FmcsaInspection.client_id == client.id)
        # id breaks ties on inspection_date: several inspections routinely
        # share a date, and an unstable order would let a paged caller skip
        # or repeat rows across requests.
        .order_by(FmcsaInspection.inspection_date.desc(), FmcsaInspection.id.desc())
    )

    if driver_id is not None:
        stmt = stmt.where(FmcsaInspection.driver_id == driver_id)
    if vehicle_id is not None:
        stmt = stmt.where(FmcsaInspection.vehicle_id == vehicle_id)

    result = await db.execute(stmt.offset(offset).limit(limit))
    rows = result.all()

    inspections = [row[0] for row in rows]
    insp_ids = [insp.id for insp in inspections if insp.id is not None]
    viols_by_insp: dict[int, list[FmcsaViolation]] = {iid: [] for iid in insp_ids}
    if insp_ids:
        viol_result = await db.execute(
            select(FmcsaViolation).where(FmcsaViolation.inspection_id.in_(insp_ids))
        )
        for viol in viol_result.scalars().all():
            viols_by_insp.setdefault(viol.inspection_id, []).append(viol)

    dispute_map = await _inspection_dispute_map(db, client.id, insp_ids)

    snap_date = datetime.now(UTC).date()
    enriched: list[InspectionRead] = []
    for (
        insp,
        first_name,
        last_name,
        unit_number,
        has_documents,
        document_count,
    ) in rows:
        read = _enrich_inspection(
            insp,
            first_name,
            last_name,
            unit_number,
            has_documents=bool(has_documents),
            document_count=int(document_count or 0),
            dispute=dispute_map.get(insp.id) if insp.id is not None else None,
        )
        if insp.id is not None:
            read.total_severity_weight = compute_inspection_total_severity_weight(
                insp,
                viols_by_insp.get(insp.id, []),
                snap_date,
            )
        enriched.append(read)

    await _attach_driver_suggestions(db, client.id, enriched)
    return enriched


@router.post(
    "/inspections",
    response_model=InspectionRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="create_manual_inspection",
    openapi_extra=agent_action(
        "other",
        brief="Records a roadside inspection by hand (e.g. a paper report) with its violations; no messages. Refuses a duplicate report_number. No delete tool: confirm first.",
        params={
            "report_number": "The inspection report number from the paper or portal report. Must be new for this carrier; a duplicate (even from an FMCSA sync) is refused with 409.",
            "inspection_date": "Date of the inspection, ISO format YYYY-MM-DD.",
            "state": "Two-letter US state where the inspection happened, e.g. 'TX'.",
            "level": "FMCSA inspection level, integer 1-6 (1 = full driver and vehicle, 2 = walk-around, 3 = driver only).",
            "level_description": "Name of the level, e.g. 'Level 1 - Full'. Optional.",
            "vin": "VIN of the inspected power unit.",
            "vehicle_make": "Make of the inspected power unit, e.g. 'Freightliner'.",
            "vehicle_type": "Type of the inspected unit, e.g. 'Truck Tractor'.",
            "oos_vehicle": "True if the vehicle was placed out of service (default false).",
            "oos_driver": "True if the driver was placed out of service (default false).",
            "hazmat": "True if the inspection involved hazardous materials (default false).",
            "driver_id": "Fleetmule driver to link the inspection to; find it with list_drivers. Optional; linking triggers a driver score recompute.",
            "vehicle_id": "Fleetmule vehicle to link the inspection to; find it with list_vehicles. Optional.",
            "notes": "Free-text notes about the inspection.",
            "violations": "List of violations found. Each item: violation_code (required, e.g. '393.9'), violation_type ('driver' or 'vehicle', default vehicle), violation_description, oos_status (true if out of service), basic_category, severity (integer weight), citation_number, unit_number.",
        },
    ),
)
async def create_manual_inspection(
    body: ManualInspectionCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Create a manually-entered (non-FMCSA-synced) inspection record.

    ``report_number`` is the de-dup key: if an inspection with the same
    report_number already exists for this carrier (including one created by an
    FMCSA sync), returns 409 Conflict instead of creating a duplicate.
    """
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    # De-dup on report_number (scoped to this carrier).
    existing_result = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.client_id == client.id,
            FmcsaInspection.report_number == body.report_number,
        )
    )
    if existing_result.one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"An inspection with report number {body.report_number} "
                "already exists for this carrier"
            ),
        )

    # Validate any linked driver/vehicle belongs to this carrier (tenant guard).
    driver: Driver | None = None
    if body.driver_id is not None:
        driver_result = await db.exec(
            select(Driver).where(
                Driver.id == body.driver_id,
                Driver.client_id == client.id,
            )
        )
        driver = driver_result.one_or_none()
        if not driver:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Driver not found"
            )

    vehicle: Vehicle | None = None
    if body.vehicle_id is not None:
        vehicle_result = await db.exec(
            select(Vehicle).where(
                Vehicle.id == body.vehicle_id,
                Vehicle.client_id == client.id,
            )
        )
        vehicle = vehicle_result.one_or_none()
        if not vehicle:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Vehicle not found"
            )

    # Derive violation counts from the supplied violations.
    driver_count = sum(1 for v in body.violations if v.violation_type == "driver")
    vehicle_count = sum(1 for v in body.violations if v.violation_type == "vehicle")
    oos_total = sum(1 for v in body.violations if v.oos_status)

    linked = body.driver_id is not None or body.vehicle_id is not None
    inspection = FmcsaInspection(
        client_id=client.id,
        carrier_usdot=client.usdot_number,
        report_number=body.report_number,
        inspection_date=body.inspection_date,
        state=body.state,
        level=body.level,
        level_description=body.level_description,
        vin=body.vin,
        vehicle_make=body.vehicle_make,
        vehicle_type=body.vehicle_type,
        oos_vehicle=body.oos_vehicle,
        oos_driver=body.oos_driver,
        hazmat=body.hazmat,
        total_violations_count=len(body.violations),
        vehicle_violations_count=vehicle_count,
        driver_violations_count=driver_count,
        oos_total=oos_total,
        notes=body.notes,
        driver_id=body.driver_id,
        vehicle_id=body.vehicle_id,
        link_method="manual" if linked else None,
        linked_by_user_id=current_user.id if linked else None,
        linked_at=datetime.now(UTC) if linked else None,
        # Marks the record as manually entered so de-dup and CSA-impact can
        # distinguish it from FMCSA-synced inspections.
        raw_payload={"source": "manual"},
    )
    await inspection.save(db)

    # Persist any violations supplied with the inspection. ``sequence_no`` is
    # the enumerate index so the (inspection_id, violation_code, unit_code,
    # sequence_no) natural key stays unique even for repeated codes.
    for idx, v in enumerate(body.violations):
        violation = FmcsaViolation(
            inspection_id=inspection.id,
            violation_code=v.violation_code,
            violation_description=v.violation_description,
            violation_type=ViolationType(v.violation_type),
            oos_status=v.oos_status,
            basic_category=v.basic_category,
            severity=v.severity,
            citation_number=v.citation_number,
            unit_number=v.unit_number,
            sequence_no=idx,
        )
        await violation.save(db)

    # Opportunistic composite score recompute when linked to a driver on
    # creation, mirroring link_driver_to_inspection.
    if body.driver_id is not None:
        try:
            from src.utils.broker_dispatch import dispatch_off_request
            from src.workers.tasks.driver_scoring_sync import recompute_driver_score

            dispatch_off_request(
                "driver_score_recompute", recompute_driver_score.delay, body.driver_id
            )
        except Exception:
            logger.warning(
                "composite_score_recompute_dispatch_failed_after_manual_inspection",
                driver_id=body.driver_id,
                inspection_id=inspection.id,
                exc_info=True,
            )

    return _enrich_inspection(
        inspection,
        first_name=driver.first_name if driver else None,
        last_name=driver.last_name if driver else None,
        unit_number=vehicle.unit_number if vehicle else None,
    )


@router.get(
    "/inspections/{inspection_id}",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_inspection_detail",
    openapi_extra=agent_brief(
        "One inspection in full: date, state, level, OOS flags, linked driver/vehicle, violation counts, documents and dispute status. Many at once: get_inspections.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
        },
    ),
)
async def get_inspection_detail(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get a single inspection record with driver/vehicle denormalization."""
    has_documents_expr, document_count_expr = _inspection_document_exprs()
    stmt = (
        select(
            FmcsaInspection,
            Driver.first_name,
            Driver.last_name,
            Vehicle.unit_number,
            has_documents_expr,
            document_count_expr,
        )
        .outerjoin(Driver, FmcsaInspection.driver_id == Driver.id)
        .outerjoin(Vehicle, FmcsaInspection.vehicle_id == Vehicle.id)
        .where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    result = await db.execute(stmt)
    row = result.one_or_none()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )
    (
        insp,
        first_name,
        last_name,
        unit_number,
        has_documents,
        document_count,
    ) = row
    dispute_map = await _inspection_dispute_map(
        db, client.id, [insp.id] if insp.id is not None else []
    )
    read = _enrich_inspection(
        insp,
        first_name,
        last_name,
        unit_number,
        has_documents=bool(has_documents),
        document_count=int(document_count or 0),
        dispute=dispute_map.get(insp.id) if insp.id is not None else None,
    )
    await _attach_driver_suggestions(db, client.id, [read])
    return read


@router.patch(
    "/inspections/{inspection_id}",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="update_inspection",
    openapi_extra=agent_action(
        "other",
        brief="Changes the notes on an inspection record (replaces the whole text); nothing else is editable. Linking: link_driver_to_inspection. No messages.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
            "notes": "New notes text. Replaces the existing notes; send null to clear.",
        },
    ),
)
async def update_inspection(
    inspection_id: int,
    body: InspectionUpdate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Update inspection notes."""
    insp_result = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    inspection = insp_result.one_or_none()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )

    update_data = body.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(inspection, field, value)
    await inspection.save(db)

    # Re-query with JOINs to get denormalized names
    stmt = (
        select(
            FmcsaInspection,
            Driver.first_name,
            Driver.last_name,
            Vehicle.unit_number,
        )
        .outerjoin(Driver, FmcsaInspection.driver_id == Driver.id)
        .outerjoin(Vehicle, FmcsaInspection.vehicle_id == Vehicle.id)
        .where(FmcsaInspection.id == inspection_id)
    )
    result = await db.execute(stmt)
    row = result.one()
    insp, first_name, last_name, unit_number = row
    return _enrich_inspection(insp, first_name, last_name, unit_number)


@router.post(
    "/inspections/{inspection_id}/link-driver",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="link_driver_to_inspection",
    openapi_extra=agent_action(
        "link_record",
        brief="Links a driver to an inspection by hand (auto-linking never overwrites it) and recomputes the driver's score. unlink_driver_from_inspection undoes it.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
            "driver_id": "Fleetmule driver who was inspected; find the id with list_drivers.",
        },
    ),
)
async def link_driver_to_inspection(
    inspection_id: int,
    body: InspectionDriverAssign,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Manually assign a driver to an inspection."""
    insp_result = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    inspection = insp_result.one_or_none()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )

    driver_result = await db.exec(
        select(Driver).where(
            Driver.id == body.driver_id,
            Driver.client_id == client.id,
        )
    )
    driver = driver_result.one_or_none()
    if not driver:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Driver not found"
        )

    inspection.driver_id = body.driver_id
    inspection.link_method = "manual"
    inspection.linked_by_user_id = current_user.id
    inspection.linked_at = datetime.now(UTC)
    await inspection.save(db)

    # Opportunistic composite score recompute after inspection linked to a driver
    try:
        from src.utils.broker_dispatch import dispatch_off_request
        from src.workers.tasks.driver_scoring_sync import recompute_driver_score

        dispatch_off_request(
            "driver_score_recompute", recompute_driver_score.delay, body.driver_id
        )
    except Exception:
        logger.warning(
            "composite_score_recompute_dispatch_failed_after_inspection_link",
            driver_id=body.driver_id,
            inspection_id=inspection_id,
            exc_info=True,
        )

    return _enrich_inspection(
        inspection,
        first_name=driver.first_name,
        last_name=driver.last_name,
    )


@router.delete(
    "/inspections/{inspection_id}/link-driver",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="unlink_driver_from_inspection",
    openapi_extra=agent_action(
        "link_record",
        brief="Removes the driver link from an inspection (it stays) and recomputes that driver's score. link_driver_to_inspection re-links; relink_inspection auto-matches.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
        },
    ),
)
async def unlink_driver_from_inspection(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Unlink a driver from an inspection."""
    insp_result = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    inspection = insp_result.one_or_none()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )

    previously_linked_driver_id = inspection.driver_id

    inspection.driver_id = None
    if inspection.vehicle_id is None:
        inspection.link_method = None
        inspection.linked_by_user_id = None
        inspection.linked_at = None
    await inspection.save(db)

    # Opportunistic composite score recompute so the previously-linked driver's
    # roadside/overall score no longer reflects violations from an inspection
    # that is no longer attributed to them (SUP-119).
    if previously_linked_driver_id is not None:
        try:
            from src.utils.broker_dispatch import dispatch_off_request
            from src.workers.tasks.driver_scoring_sync import recompute_driver_score

            dispatch_off_request(
                "driver_score_recompute",
                recompute_driver_score.delay,
                previously_linked_driver_id,
            )
        except Exception:
            logger.warning(
                "composite_score_recompute_dispatch_failed_after_inspection_unlink",
                driver_id=previously_linked_driver_id,
                inspection_id=inspection_id,
                exc_info=True,
            )

    return _enrich_inspection(inspection)


@router.post(
    "/inspections/{inspection_id}/link-vehicle",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="link_vehicle_to_inspection",
    openapi_extra=agent_action(
        "link_record",
        brief="Links a vehicle to an inspection by hand (auto-linking never overwrites it). unlink_vehicle_from_inspection undoes it. Not for editing the inspection.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
            "vehicle_id": "Fleetmule vehicle that was inspected; find the id with list_vehicles.",
        },
    ),
)
async def link_vehicle_to_inspection(
    inspection_id: int,
    body: InspectionVehicleAssign,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Manually assign a vehicle to an inspection."""
    insp_result = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    inspection = insp_result.one_or_none()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )

    vehicle_result = await db.exec(
        select(Vehicle).where(
            Vehicle.id == body.vehicle_id,
            Vehicle.client_id == client.id,
        )
    )
    vehicle = vehicle_result.one_or_none()
    if not vehicle:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Vehicle not found"
        )

    inspection.vehicle_id = body.vehicle_id
    inspection.link_method = "manual"
    inspection.linked_by_user_id = current_user.id
    inspection.linked_at = datetime.now(UTC)
    await inspection.save(db)

    return _enrich_inspection(
        inspection,
        unit_number=vehicle.unit_number,
    )


@router.delete(
    "/inspections/{inspection_id}/link-vehicle",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="unlink_vehicle_from_inspection",
    openapi_extra=agent_action(
        "link_record",
        brief="Removes the vehicle link from an inspection (the inspection stays). link_vehicle_to_inspection re-links; relink_inspection auto-matches.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
        },
    ),
)
async def unlink_vehicle_from_inspection(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Unlink a vehicle from an inspection."""
    insp_result = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    inspection = insp_result.one_or_none()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )

    inspection.vehicle_id = None
    if inspection.driver_id is None:
        inspection.link_method = None
        inspection.linked_by_user_id = None
        inspection.linked_at = None
    await inspection.save(db)

    return _enrich_inspection(inspection)


@router.post(
    "/inspections/{inspection_id}/relink",
    response_model=LinkingResultRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="relink_inspection",
    openapi_extra=agent_action(
        "link_record",
        brief="Re-runs auto-matching of one inspection to a driver and vehicle (VIN, CDL, employment dates); manual links are kept. Manual link: link_driver_to_inspection.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
        },
    ),
)
async def relink_inspection(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Trigger auto-relinking for a specific inspection."""
    # Verify inspection belongs to client
    insp_result = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    inspection = insp_result.one_or_none()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )

    from fleetmule_core.services import fleet_service

    result = await fleet_service.link_inspections_for_client(
        db, client_id=client.id, inspection_ids=[inspection_id]
    )
    # The linker only flushes and get_db never commits.
    await db.commit()
    return result


async def _set_link_acknowledgement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: InspectionLinkAcknowledgement,
    *,
    acknowledged: bool,
) -> InspectionLinkAcknowledgementResult:
    if not INSPECTION_LINK_ACK_IN_CORE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Acknowledging inspections is not available yet.",
        )
    try:
        inspections = await fleet_service.set_inspection_link_acknowledgement(
            db,
            client_id=client.id,
            inspection_ids=body.inspection_ids,
            acknowledged=acknowledged,
            actor=current_user,
        )
    except DomainNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        ) from None
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from None
    # fleet_service leaves the commit to its caller and get_db never commits.
    # Today the service's audit write commits anyway; this does not rely on it.
    await db.commit()
    return InspectionLinkAcknowledgementResult(
        inspection_ids=[insp.id for insp in inspections],
        acknowledged=acknowledged,
    )


@inspection_ack_router.post(
    "/inspections/link-acknowledgements",
    response_model=InspectionLinkAcknowledgementResult,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="acknowledge_inspection_links",
)
async def acknowledge_inspection_links(
    body: InspectionLinkAcknowledgement,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Accept that these inspections will stay unlinked.

    The "not yet linked" warning stops counting them; they stay listed, and a
    driver or vehicle can still be linked to them. All-or-nothing: an id that
    is not one of this carrier's inspections is a 404 and nothing changes. An
    inspection already acknowledged keeps its first who and when.
    """
    return await _set_link_acknowledgement(
        db, current_user, client, body, acknowledged=True
    )


@inspection_ack_router.post(
    "/inspections/link-acknowledgements/clear",
    response_model=InspectionLinkAcknowledgementResult,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="clear_inspection_link_acknowledgements",
)
async def clear_inspection_link_acknowledgements(
    body: InspectionLinkAcknowledgement,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Undo an acknowledgement, so the warning counts these inspections again
    while they have no driver or vehicle. All-or-nothing, as acknowledging is.
    """
    return await _set_link_acknowledgement(
        db, current_user, client, body, acknowledged=False
    )


def _suggestions_unavailable() -> None:
    if not INSPECTION_DRIVER_SUGGESTIONS_IN_CORE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Suggested drivers are not available yet.",
        )


@inspection_ack_router.get(
    "/inspections/driver-suggestions",
    response_model=list[InspectionDriverSuggestionRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="list_inspection_driver_suggestions",
)
async def list_inspection_driver_suggestions(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Every driver suggested for one of this carrier's inspections and not yet
    approved or rejected, newest inspection first. Only inspections that still
    have no driver are included.
    """
    _suggestions_unavailable()
    return await _driver_suggestions(db, client.id)


async def _decide_driver_suggestions(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: InspectionDriverSuggestionDecision,
    *,
    approve: bool,
) -> InspectionDriverSuggestionDecisionResult:
    _suggestions_unavailable()
    try:
        suggestions = await fleet_service.decide_inspection_driver_suggestions(
            db,
            client_id=client.id,
            suggestion_ids=body.suggestion_ids,
            approve=approve,
            actor=current_user,
        )
    except DomainNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Suggestion not found"
        ) from None
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from None
    except DomainConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from None
    driver_ids = sorted({s.driver_id for s in suggestions})
    # fleet_service leaves the commit to its caller and get_db never commits.
    await db.commit()

    if approve:
        # An inspection newly linked to a driver moves their score, as a
        # manual link does.
        for driver_id in driver_ids:
            try:
                from src.utils.broker_dispatch import dispatch_off_request
                from src.workers.tasks.driver_scoring_sync import (
                    recompute_driver_score,
                )

                dispatch_off_request(
                    "driver_score_recompute", recompute_driver_score.delay, driver_id
                )
            except Exception:
                logger.warning(
                    "composite_score_recompute_dispatch_failed_after_suggestion",
                    driver_id=driver_id,
                    exc_info=True,
                )

    return InspectionDriverSuggestionDecisionResult(
        suggestion_ids=[s.id for s in suggestions],
        status="approved" if approve else "rejected",
    )


@inspection_ack_router.post(
    "/inspections/driver-suggestions/approve",
    response_model=InspectionDriverSuggestionDecisionResult,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="approve_inspection_driver_suggestions",
)
async def approve_inspection_driver_suggestions(
    body: InspectionDriverSuggestionDecision,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Link each suggested driver to their inspection.

    One driver per inspection; the inspection's other suggestions are set
    aside. All-or-nothing: an id that is not one of this carrier's suggestions
    is a 404, and one already rejected or set aside, or whose inspection has
    since got another driver, is a 409 — nothing changes in either case.
    Approving again is a no-op. Each driver's safety score is recomputed.
    """
    return await _decide_driver_suggestions(
        db, current_user, client, body, approve=True
    )


@inspection_ack_router.post(
    "/inspections/driver-suggestions/reject",
    response_model=InspectionDriverSuggestionDecisionResult,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="reject_inspection_driver_suggestions",
)
async def reject_inspection_driver_suggestions(
    body: InspectionDriverSuggestionDecision,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Decline suggested drivers; the linker never suggests that driver for
    that inspection again. All-or-nothing, as approving is.
    """
    return await _decide_driver_suggestions(
        db, current_user, client, body, approve=False
    )


@router.get(
    "/inspections/{inspection_id}/violations",
    response_model=list[ViolationRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_inspection_violations",
    openapi_extra=agent_brief(
        "Lists the violations of ONE inspection (code, description, type, OOS, BASIC, severity). All violations across inspections: get_violations.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
            "limit": "Page size, 1-2000 (default 500).",
            "offset": "Number of rows to skip, for paging (default 0).",
        },
    ),
)
async def get_inspection_violations(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    limit: int = Query(LIST_LIMIT_DEFAULT, ge=1, le=LIST_LIMIT_MAX),
    offset: int = Query(0, ge=0),
) -> Any:
    """Get violations for a specific inspection belonging to this client."""
    insp_result = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    inspection = insp_result.one_or_none()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )

    stmt = (
        select(FmcsaViolation)
        .where(FmcsaViolation.inspection_id == inspection_id)
        .order_by(FmcsaViolation.id)
    )
    result = await db.exec(stmt.offset(offset).limit(limit))
    return result.all()


@router.get(
    "/inspections/{inspection_id}/csa-impact",
    response_model=InspectionCsaImpact,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_inspection_csa_impact",
    openapi_extra=agent_brief(
        "For one inspection: its violations with BASIC category and out-of-service flag, the BASICs it affects, and the linked driver and vehicle.",
        params={
            "inspection_id": "Id of the FMCSA inspection record; find it with get_inspections.",
        },
    ),
)
async def get_inspection_csa_impact(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Which BASIC categories one inspection affects, and by how much.

    The linked driver and vehicle, every violation with its BASIC category and
    out-of-service flag, and the distinct BASICs touched — what the inspection
    detail sheet shows under "CSA impact".
    """
    stmt = (
        select(
            FmcsaInspection,
            Driver.first_name,
            Driver.last_name,
            Vehicle.unit_number,
        )
        .outerjoin(Driver, FmcsaInspection.driver_id == Driver.id)
        .outerjoin(Vehicle, FmcsaInspection.vehicle_id == Vehicle.id)
        .where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    row = (await db.execute(stmt)).one_or_none()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )
    insp, first_name, last_name, unit_number = row

    viol_result = await db.exec(
        select(FmcsaViolation).where(FmcsaViolation.inspection_id == inspection_id)
    )
    violations = viol_result.all()

    is_manual = bool(insp.raw_payload and insp.raw_payload.get("source") == "manual")

    viol_items: list[ViolationWithBasic] = [
        ViolationWithBasic(
            id=v.id,
            violation_code=v.violation_code,
            violation_description=v.violation_description,
            violation_type=v.violation_type,
            oos_status=v.oos_status,
            basic_category=v.basic_category,
            severity=v.severity,
            citation_number=v.citation_number,
            unit_number=v.unit_number,
        )
        for v in violations
    ]

    affected_basics = sorted({v.basic_category for v in viol_items if v.basic_category})
    oos_count = sum(1 for v in viol_items if v.oos_status)

    # Blank names are as absent as missing ones: the join returns "" for a
    # driver row with empty columns, and " ".strip() would make that an empty
    # string the sheet renders as a driver with no name rather than no driver.
    driver_name = f"{first_name or ''} {last_name or ''}".strip() or None

    return InspectionCsaImpact(
        inspection_id=insp.id,
        inspection_date=insp.inspection_date,
        report_number=insp.report_number,
        state=insp.state,
        oos_driver=insp.oos_driver,
        oos_vehicle=insp.oos_vehicle,
        driver_id=insp.driver_id,
        driver_name=driver_name,
        vehicle_id=insp.vehicle_id,
        vehicle_unit_number=unit_number,
        violations=viol_items,
        affected_basics=affected_basics,
        has_oos_violation=oos_count > 0,
        oos_violation_count=oos_count,
        is_manual=is_manual,
    )


@router.get(
    "/crashes",
    response_model=list[CrashRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_crashes",
    openapi_extra=agent_brief(
        "Lists the carrier's FMCSA crash records, newest first: date, state, fatalities, injuries, tow-away, hazmat, VIN. Not inspections (get_inspections).",
        params={
            "limit": "Page size, 1-2000 (default 500).",
            "offset": "Number of rows to skip, for paging (default 0).",
        },
    ),
)
async def get_crashes(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    limit: int = Query(LIST_LIMIT_DEFAULT, ge=1, le=LIST_LIMIT_MAX),
    offset: int = Query(0, ge=0),
) -> Any:
    """Get crash records for this client, newest first."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    stmt = (
        select(FmcsaCrash)
        .where(FmcsaCrash.client_id == client.id)
        # id breaks ties on crash_date, so paging stays stable.
        .order_by(FmcsaCrash.crash_date.desc(), FmcsaCrash.id.desc())
    )
    result = await db.exec(stmt.offset(offset).limit(limit))
    crashes = result.all()

    enriched: list[CrashRead] = []
    for crash in crashes:
        data = CrashRead.model_validate(crash, from_attributes=True)
        if crash.raw_payload:
            data.city = crash.raw_payload.get("city")

            # Decode numeric condition IDs to human-readable strings
            data.light_condition_decoded = decode_crash_condition(
                "light_condition_id", crash.raw_payload.get("light_condition_id")
            )
            data.weather_condition_decoded = decode_crash_condition(
                "weather_condition_id", crash.raw_payload.get("weather_condition_id")
            )
            data.road_surface_condition_decoded = decode_crash_condition(
                "road_surface_condition_id",
                crash.raw_payload.get("road_surface_condition_id"),
            )
            data.vehicle_configuration = decode_crash_condition(
                "vehicle_configuration_id",
                crash.raw_payload.get("vehicle_configuration_id"),
            )
            data.cargo_body_type = decode_crash_condition(
                "cargo_body_type_id", crash.raw_payload.get("cargo_body_type_id")
            )

            # Populate the backward-compatible fields too with decoded values
            data.light_condition = data.light_condition_decoded
            data.weather_condition = data.weather_condition_decoded
            data.road_surface_condition = data.road_surface_condition_decoded

            # Additional context
            data.report_time = crash.raw_payload.get("report_time")
            data.location = crash.raw_payload.get("location")
            data.agency = crash.raw_payload.get("agency")
            data.crash_event_seq_id_desc = crash.raw_payload.get(
                "crash_event_seq_id_desc"
            )
            data.truck_bus_ind = crash.raw_payload.get("truck_bus_ind")
            data.federal_recordable = crash.raw_payload.get("federal_recordable") == "Y"

            # Vehicles in accident
            veh_count = crash.raw_payload.get("vehicles_in_accident")
            if veh_count is not None:
                try:
                    data.vehicles_in_accident = int(veh_count)
                except (ValueError, TypeError):
                    logger.debug("compliance_value_parse_failed", exc_info=True)

            # Vehicle license (fix existing logic - actual Socrata field names)
            data.vehicle_license_number = crash.raw_payload.get(
                "vehicle_license_number"
            ) or crash.raw_payload.get("license_number")
            data.vehicle_license_state = (
                crash.raw_payload.get("vehicle_license_state")
                or crash.raw_payload.get("vehicle_lic_state")
                or crash.raw_payload.get("license_state")
            )

        enriched.append(data)

    return enriched


@router.get(
    "/violations",
    response_model=list[ViolationRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_violations",
    openapi_extra=agent_brief(
        "Lists the carrier's FMCSA violations across all inspections, newest first. Optional single-inspection filter. Source of the violation_id open_dispute needs.",
        params={
            "inspection_id": "Only violations of this inspection; find the id with get_inspections.",
            "limit": "Page size, 1-2000 (default 500).",
            "offset": "Number of rows to skip, for paging (default 0).",
        },
    ),
)
async def get_violations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    inspection_id: int | None = None,
    limit: int = Query(LIST_LIMIT_DEFAULT, ge=1, le=LIST_LIMIT_MAX),
    offset: int = Query(0, ge=0),
) -> Any:
    """Get violation records for this client, optionally filtered by inspection."""
    stmt = (
        select(FmcsaViolation)
        .join(
            FmcsaInspection,
            FmcsaViolation.inspection_id == FmcsaInspection.id,
        )
        .where(FmcsaInspection.client_id == client.id)
    )

    if inspection_id is not None:
        stmt = stmt.where(FmcsaViolation.inspection_id == inspection_id)

    # Newest first (id descending ≈ most recently synced): the default page has
    # to surface a large carrier's recent violations, not the oldest ones a
    # plain ascending sort would return once the limit bites.
    stmt = stmt.order_by(FmcsaViolation.id.desc())

    result = await db.exec(stmt.offset(offset).limit(limit))
    return result.all()


# ---------- #9 — CSA score prediction / time-weighted trend ----------

_TREND_WINDOW_MONTHS = (6, 9, 12)


def _compute_basic_trend(
    entries: list[tuple[FmcsaViolation, date]],
    window_months: int,
    today: date,
) -> BasicTrendWindow:
    """Time-weighted trend for one BASIC category over a look-back window.

    See ``BasicTrendWindow`` docstring in ``src/schemas/compliance.py`` for
    the algorithm spec.
    """
    window_days = window_months * 30
    half_window_days = window_days / 2

    raw_count = 0
    oos_count = 0
    first_half_sum = 0.0
    second_half_sum = 0.0

    for violation, inspection_date in entries:
        days_ago = (today - inspection_date).days
        if days_ago < 0 or days_ago > window_days:
            continue

        raw_count += 1
        if violation.oos_status:
            oos_count += 1

        effective_severity = (violation.severity or 1) + (
            2 if violation.oos_status else 0
        )
        weight = max(0.01, 1.0 - days_ago / window_days)
        contribution = effective_severity * weight

        if days_ago > half_window_days:
            first_half_sum += contribution
        else:
            second_half_sum += contribution

    weighted_score = (first_half_sum + second_half_sum) / window_months

    if first_half_sum == 0 and second_half_sum == 0:
        trend: str = "stable"
    elif first_half_sum == 0:
        trend = "worsening"
    else:
        ratio = second_half_sum / first_half_sum
        if ratio >= 1.10:
            trend = "worsening"
        elif ratio <= 0.90:
            trend = "improving"
        else:
            trend = "stable"

    slope = (second_half_sum - first_half_sum) / (window_months / 2)
    projected_score = weighted_score + slope * (window_months / 2)

    return BasicTrendWindow(
        window_months=window_months,
        weighted_score=round(weighted_score, 2),
        raw_violation_count=raw_count,
        oos_count=oos_count,
        trend=trend,  # type: ignore[arg-type]
        projected_score=round(projected_score, 2),
    )


@router.get(
    "/csa-trend",
    response_model=CsaTrendResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_csa_trend",
    openapi_extra=agent_brief(
        "Per-BASIC violation trend over 6, 9 and 12 months (improving/stable/worsening, projected score) from stored violations. Not official SMS scores.",
    ),
)
async def get_csa_trend(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Per-BASIC time-weighted CSA trend across 6/9/12-month windows.

    Computed on-the-fly from stored violations; returns an empty ``basics``
    list (200) when the carrier has no violations in range, rather than 404.
    """
    today = datetime.now(UTC).date()
    cutoff = today - timedelta(days=max(_TREND_WINDOW_MONTHS) * 30)

    stmt = (
        select(FmcsaViolation, FmcsaInspection.inspection_date)
        .join(FmcsaInspection, FmcsaViolation.inspection_id == FmcsaInspection.id)
        .where(
            FmcsaInspection.client_id == client.id,
            FmcsaInspection.inspection_date >= cutoff,
            FmcsaViolation.basic_category.is_not(None),
        )
    )
    result = await db.exec(stmt)

    by_category: dict[str, list[tuple[FmcsaViolation, date]]] = {}
    for violation, inspection_date in result.all():
        by_category.setdefault(violation.basic_category, []).append(
            (violation, inspection_date)
        )

    basics: list[BasicCsaTrend] = []
    for category in sorted(by_category):
        windows = [
            _compute_basic_trend(by_category[category], months, today)
            for months in _TREND_WINDOW_MONTHS
        ]
        if any(w.raw_violation_count > 0 for w in windows):
            basics.append(BasicCsaTrend(basic_category=category, windows=windows))

    return CsaTrendResponse(
        carrier_id=client.id,
        computed_at=datetime.now(UTC),
        basics=basics,
    )


@router.get(
    "/carrier-profile",
    response_model=CarrierProfileRead | None,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_carrier_profile",
    openapi_extra=agent_brief(
        "Carrier's cached FMCSA profile: legal/DBA name, officers, address, contacts. Empty if never synced. Another carrier: research_carrier_by_dot.",
    ),
)
async def get_carrier_profile(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get the FMCSA carrier profile for this client from the cached database."""
    result = await db.exec(
        select(FmcsaCarrierProfile).where(FmcsaCarrierProfile.client_id == client.id)
    )
    return result.one_or_none()


@router.get(
    "/insurance",
    response_model=list[InsuranceRecordRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_insurance_records",
    openapi_extra=agent_brief(
        "Lists the carrier's FMCSA insurance filings (BIPD, cargo, bond): insurer, policy no., coverage dates, amount. Cached FMCSA data, not policies on file.",
    ),
)
async def get_insurance_records(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get FMCSA insurance records for this client from the cached database."""
    result = await db.exec(
        select(FmcsaInsurance)
        .where(FmcsaInsurance.client_id == client.id)
        .order_by(FmcsaInsurance.coverage_type)
    )
    return result.all()


@router.get(
    "/sync-status",
    response_model=list[SyncStatusRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    operation_id="get_sync_status",
    openapi_extra=agent_brief(
        "Shows when each FMCSA data type (inspections, violations, crashes, profile, insurance) last synced, with counts and errors. To refresh: sync_compliance_data.",
    ),
)
async def get_sync_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get the FMCSA data sync status for this client."""
    service = get_socrata_service()
    try:
        raw_statuses = await service.get_sync_status(client.id, db)
    except Exception as exc:
        logger.warning(
            "fmcsa_get_sync_status_failed", client_id=client.id, error=str(exc)
        )
        return []
    return [SyncStatusRead(**s) for s in raw_statuses]


@router.post(
    "/sync",
    response_model=SyncResponse,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    operation_id="sync_compliance_data",
    openapi_extra=agent_action(
        "other",
        brief="Pulls fresh FMCSA inspections, violations, crashes, profile and insurance for the carrier's DOT; notifies fleet roles of new ones. Skips if synced <1h ago.",
        params={
            "refresh": "True to sync even when the last sync was under an hour ago (default false).",
        },
    ),
)
async def sync_compliance_data(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    refresh: bool = False,
) -> Any:
    """Trigger a full sync of FMCSA compliance data (inspections, violations, crashes)."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    service = get_socrata_service()

    # Check if we need to sync (skip if recently synced unless refresh=True)
    if not refresh:
        try:
            sync_statuses_raw = await service.get_sync_status(client.id, db)
        except Exception as exc:
            logger.warning(
                "fmcsa_get_sync_status_failed_pre_sync",
                client_id=client.id,
                error=str(exc),
            )
            sync_statuses_raw = []
        one_hour_ago = datetime.now(UTC) - timedelta(hours=1)
        if sync_statuses_raw and all(
            s.get("last_synced_at")
            and datetime.fromisoformat(s["last_synced_at"]) > one_hour_ago
            for s in sync_statuses_raw
            if s.get("status") == "success"
        ):
            return SyncResponse(
                status="cached",
                sync_statuses=[SyncStatusRead(**s) for s in sync_statuses_raw],
            )

    # Full sync: inspections -> violations -> crashes
    from fleetmule_core.services import fleet_service

    try:
        result = await service.sync_all(
            client.id,
            client.usdot_number,
            db,
            link_fn=fleet_service.link_inspections_for_client,
        )
    except Exception as exc:
        logger.error(
            "fmcsa_sync_all_failed",
            client_id=client.id,
            usdot_number=client.usdot_number,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail="FMCSA sync service encountered an error",
        ) from None

    # sync_all's last step links drivers and vehicles to inspections and only
    # flushes; get_db never commits, so without this the links are rolled
    # back when the request ends.
    await db.commit()

    # Notify fleet roles about newly-found inspections. Mirrors the same call
    # in the scheduled fmcsa_auto_sync task (automation_runner._handle_fmcsa_auto_sync)
    # so a manually-triggered sync notifies identically. Never fails the sync.
    new_insp_count = result.get("inspections", {}).get("records_created", 0)
    if new_insp_count > 0:
        try:
            from fleetmule_core.services.notification_service import (
                notify_fmcsa_inspections_synced,
            )

            await notify_fmcsa_inspections_synced(
                client_id=client.id,
                new_count=new_insp_count,
                db=db,
                inspection_ids=result.get("inspections", {}).get("created_ids", []),
            )
            await db.commit()
        except Exception as exc:
            logger.error(
                "fmcsa_inspections_synced_notify_failed",
                client_id=client.id,
                new_count=new_insp_count,
                error=str(exc),
            )

    # Also refresh FMCSA BASIC scores cache
    basics_result: dict | None = None
    try:
        # Drop in-process basics + SMS Output + SearchMule caches so next GET recomputes.
        invalidate_basics_cache(usdot_number=client.usdot_number, client_id=client.id)
        invalidate_basics_caches(client.usdot_number)
        from fleetmule_core.services.carrierok_sms_service import (
            enqueue_refresh_if_needed,
            get_snapshot_record,
            is_carrierok_enabled,
        )

        if is_carrierok_enabled():
            cok_record = await get_snapshot_record(db, client.usdot_number)
            await enqueue_refresh_if_needed(db, client.usdot_number, cok_record)
        get_fmcsa_service().cache = type(get_fmcsa_service().cache)(
            ttl_seconds=get_fmcsa_service().cache.ttl
        )
        carrier = await get_fmcsa_service().get_carrier_by_dot(client.usdot_number)
        basics_result = {
            "status": "synced",
            "inspections_total": carrier.inspections_total,
        }
    except Exception as e:
        logger.error("Failed to sync FMCSA basics", error=str(e))
        basics_result = {"status": "failed", "error": str(e)}

    # Get final sync statuses
    try:
        sync_statuses_raw = await service.get_sync_status(client.id, db)
    except Exception as exc:
        logger.warning(
            "fmcsa_get_sync_status_failed_post_sync",
            client_id=client.id,
            error=str(exc),
        )
        sync_statuses_raw = []

    overall_status = "synced"
    if result.get("errors") or any(
        "error" in v for v in result.values() if isinstance(v, dict)
    ):
        has_partial = any(
            k in result and isinstance(result[k], dict) and "error" not in result[k]
            for k in ("inspections", "crashes")
        )
        overall_status = "partial" if has_partial else "failed"

    return SyncResponse(
        status=overall_status,
        inspections=result.get("inspections"),
        violations=result.get("violations"),
        crashes=result.get("crashes"),
        basics=basics_result,
        carrier_profile=result.get("carrier_profile"),
        insurance=result.get("insurance"),
        sync_statuses=[SyncStatusRead(**s) for s in sync_statuses_raw],
    )
