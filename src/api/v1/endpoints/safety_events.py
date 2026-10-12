"""Safety events endpoints — per-carrier telematics safety data."""

import re
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    TelematicsProvider,
)
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState
from fleetmule_core.services import safety_event_service
from sqlmodel import and_, func, select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.safety_event import (
    DriverSafetyPeriodSummary,
    EvaluationResetRead,
    MediaUrlResponse,
    PeriodEventMetrics,
    SafetyEventRead,
    SafetyEventSummary,
    ScoreSnapshotRead,
)

router = APIRouter()
logger = structlog.get_logger(__name__)

# Mirrors _extract_unit_number in fleetmule_core.services.safety_event_service
_UNIT_PATTERN = re.compile(r"Unit[:\s]*\s*(\S+)", re.IGNORECASE)
_PREFIX_NUMBER_PATTERN = re.compile(r"(?:DT|TTL)[:\s]+(\d+)", re.IGNORECASE)


def _extract_unit(asset_name: str | None) -> str | None:
    if not asset_name:
        return None
    m = _UNIT_PATTERN.search(asset_name)
    if not m:
        m = _PREFIX_NUMBER_PATTERN.search(asset_name)
    if m:
        return m.group(1).strip().lstrip("0") or "0"
    return None


async def _enrich_events(
    db,
    events: list[SafetyEvent],
    client_id: int,
) -> list[dict]:
    """Batch-load driver names and vehicle IDs, merge into event dicts."""
    # --- Driver enrichment ---
    driver_ids = {e.driver_id for e in events if e.driver_id is not None}
    driver_map: dict[int, Driver] = {}
    if driver_ids:
        result = await db.exec(select(Driver).where(Driver.id.in_(list(driver_ids))))
        for d in result.all():
            driver_map[d.id] = d

    # --- Vehicle enrichment (unit_number -> Vehicle) ---
    unit_numbers = set()
    for ev in events:
        u = _extract_unit(ev.asset_name)
        if u:
            unit_numbers.add(u)

    vehicle_map: dict[str, Vehicle] = {}  # normalised unit_number -> Vehicle
    if unit_numbers:
        result = await db.exec(select(Vehicle).where(Vehicle.client_id == client_id))
        for v in result.all():
            if v.unit_number:
                normalised = str(v.unit_number).strip().lstrip("0") or "0"
                vehicle_map[normalised] = v

    enriched = []
    for ev in events:
        data = SafetyEventRead.model_validate(ev).model_dump()
        if ev.driver_id and ev.driver_id in driver_map:
            d = driver_map[ev.driver_id]
            data["driver_first_name"] = d.first_name
            data["driver_last_name"] = d.last_name
        unit = _extract_unit(ev.asset_name)
        if unit and unit in vehicle_map:
            v = vehicle_map[unit]
            data["vehicle_id"] = v.id
            data["vehicle_unit_number"] = v.unit_number
        enriched.append(data)
    return enriched


def _parse_bound(name: str, value: str) -> datetime:
    """``value`` as a datetime, or a 422 naming the parameter."""
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{name} must be an ISO 8601 date or datetime, e.g. 2026-10-01",
        ) from None


@router.get(
    "/",
    response_model=list[SafetyEventRead],
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="list_safety_events",
    openapi_extra=agent_brief(
        "Lists the carrier's telematics safety events (harsh braking, following distance...), newest first. Rows, not totals; for counts use get_safety_event_summary.",
        params={
            "driver_id": "Only this Fleetmule driver's events; find the id with list_drivers.",
            "integration_id": "Only events from this telematics integration; find it with list_integrations.",
            "behavior_labels": "Comma-separated telematics behavior labels, e.g. 'Following Distance,Harsh Braking'; an event matching any one is returned. Use labels seen in earlier results.",
            "event_state": "Only events in this review state: needs_review, reviewed, needs_coaching, coached, dismissed, needs_recognition, recognized, archived, manual_review or auto_dismissed.",
            "start_date": "Earliest event time, ISO 8601, e.g. '2026-09-01' or '2026-09-01T00:00:00Z'. No zone means UTC.",
            "end_date": "Latest event time, ISO 8601, same format as start_date. No zone means UTC.",
            "limit": "Page size, 1-1000 (default 100).",
            "offset": "Number of events to skip, for paging (default 0).",
        },
    ),
)
async def list_safety_events(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int | None = None,
    integration_id: int | None = None,
    behavior_labels: str | None = None,
    event_state: SafetyEventState | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List safety events for this carrier with optional filters.

    Query params:
    - driver_id: filter by FleetMule driver id
    - integration_id: filter by telematics integration
    - behavior_labels: comma-separated label list (event must match at least one)
    - event_state: SafetyEventState value
    - start_date: ISO-8601 lower bound for event_time
    - end_date: ISO-8601 upper bound for event_time
    - limit / offset: pagination

    Note: When filtering by behavior_labels, pagination counts may be approximate
    because label filtering is applied after database pagination. Use without
    behavior_labels filter for exact pagination.
    """
    parsed_labels = (
        [lbl.strip() for lbl in behavior_labels.split(",") if lbl.strip()]
        if behavior_labels
        else None
    )

    conditions = [SafetyEvent.client_id == client.id]
    if driver_id is not None:
        conditions.append(SafetyEvent.driver_id == driver_id)
    if integration_id is not None:
        conditions.append(SafetyEvent.integration_id == integration_id)

    if event_state is not None:
        conditions.append(SafetyEvent.event_state == event_state)

    if start_date is not None:
        start_dt = _parse_bound("start_date", start_date)
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=UTC)
        conditions.append(SafetyEvent.event_time >= start_dt)

    if end_date is not None:
        end_dt = _parse_bound("end_date", end_date)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=UTC)
        conditions.append(SafetyEvent.event_time <= end_dt)

    # When filtering by behavior_labels in Python, overfetch rows to compensate
    # for records that will be dropped. SQLite does not support JSON array
    # operators, so we cannot push this filter into SQL portably.
    fetch_limit = limit * 3 if parsed_labels else limit

    stmt = (
        select(SafetyEvent)
        .where(and_(*conditions))
        .order_by(SafetyEvent.event_time.desc())
        .limit(fetch_limit)
        .offset(offset)
    )
    result = await db.exec(stmt)
    events = list(result.all())

    if parsed_labels:
        label_set = set(parsed_labels)
        events = [e for e in events if label_set & set(e.behavior_labels or [])]
        events = events[:limit]  # Trim back to the originally requested limit

    return await _enrich_events(db, events, client.id)


@router.get(
    "/summary",
    response_model=SafetyEventSummary,
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="get_safety_event_summary",
    openapi_extra=agent_brief(
        "Counts safety events: total, awaiting review, per behavior, and latest time, for the carrier or one driver. For the rows use list_safety_events.",
        params={
            "driver_id": "Limit the counts to this Fleetmule driver; find the id with list_drivers. Omit for the whole carrier.",
        },
    ),
)
async def get_safety_event_summary(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int | None = None,
) -> Any:
    """Return aggregate safety-event stats for the carrier (or a specific driver)."""
    conditions = [SafetyEvent.client_id == client.id]
    if driver_id is not None:
        conditions.append(SafetyEvent.driver_id == driver_id)

    # Use SQL aggregation for scalar counts — avoids loading every row into memory.
    total_stmt = select(func.count()).select_from(SafetyEvent).where(and_(*conditions))
    total_events = (await db.exec(total_stmt)).one()

    review_conditions = conditions + [
        SafetyEvent.event_state == SafetyEventState.needs_review
    ]
    review_stmt = (
        select(func.count()).select_from(SafetyEvent).where(and_(*review_conditions))
    )
    needs_review_count = (await db.exec(review_stmt)).one()

    last_stmt = select(func.max(SafetyEvent.event_time)).where(and_(*conditions))
    last_event_time_raw = (await db.exec(last_stmt)).one()
    last_event_time = last_event_time_raw.isoformat() if last_event_time_raw else None

    # behavior_labels is a JSON array column — cannot aggregate portably in SQL.
    # Load a bounded set of rows to compute label distribution; the 10 000-row
    # cap prevents OOM on large carriers at the cost of a slightly approximate
    # count when there are more events than the cap.
    label_stmt = (
        select(SafetyEvent.behavior_labels).where(and_(*conditions)).limit(10000)
    )
    label_result = await db.exec(label_stmt)
    behavior_counts: dict[str, int] = {}
    for labels in label_result.all():
        for label in labels or []:
            behavior_counts[label] = behavior_counts.get(label, 0) + 1

    return SafetyEventSummary(
        total_events=total_events,
        needs_review_count=needs_review_count,
        behavior_counts=behavior_counts,
        last_event_time=last_event_time,
    )


@router.get(
    "/driver/{driver_id}",
    response_model=list[SafetyEventRead],
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="list_driver_safety_events",
    openapi_extra=agent_brief(
        "Lists one driver's telematics safety events, newest first; list_safety_events filtered to a driver. Window metrics: get_driver_safety_period_summary.",
        params={
            "driver_id": "Id of the Fleetmule driver; find it with list_drivers.",
            "behavior_labels": "Comma-separated telematics behavior labels, e.g. 'Following Distance,Harsh Braking'; an event matching any one is returned. Use labels seen in earlier results.",
            "event_state": "Only events in this review state: needs_review, reviewed, needs_coaching, coached, dismissed, needs_recognition, recognized, archived, manual_review or auto_dismissed.",
            "start_date": "Earliest event time, ISO 8601, e.g. '2026-09-01' or '2026-09-01T00:00:00Z'. No zone means UTC.",
            "end_date": "Latest event time, ISO 8601, same format as start_date. No zone means UTC.",
            "limit": "Page size, 1-1000 (default 100).",
            "offset": "Number of events to skip, for paging (default 0).",
        },
    ),
)
async def list_driver_safety_events(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    behavior_labels: str | None = None,
    event_state: SafetyEventState | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List safety events for a specific driver.

    Note: When filtering by behavior_labels, pagination counts may be approximate
    because label filtering is applied after database pagination. Use without
    behavior_labels filter for exact pagination.
    """
    parsed_labels = (
        [lbl.strip() for lbl in behavior_labels.split(",") if lbl.strip()]
        if behavior_labels
        else None
    )

    try:
        events = await safety_event_service.get_driver_safety_events(
            db,
            client_id=client.id,
            driver_id=driver_id,
            behavior_labels=parsed_labels,
            event_state=event_state.value if event_state else None,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await _enrich_events(db, events, client.id)


def _metrics_schema(raw: dict) -> PeriodEventMetrics:
    return PeriodEventMetrics(
        total_events=raw["total_events"],
        needs_review_count=raw["needs_review_count"],
        needs_coaching_count=raw["needs_coaching_count"],
        coached_count=raw["coached_count"],
        behavior_counts=raw["behavior_counts"],
        most_common_behavior=raw.get("most_common_behavior"),
        last_event_time=raw.get("last_event_time"),
    )


def _snapshot_schema(row) -> ScoreSnapshotRead | None:
    if row is None:
        return None
    return ScoreSnapshotRead.model_validate(row)


def _reset_schema(row) -> EvaluationResetRead | None:
    if row is None:
        return None
    return EvaluationResetRead.model_validate(row)


@router.get(
    "/driver/{driver_id}/period-summary",
    response_model=DriverSafetyPeriodSummary,
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="get_driver_safety_period_summary",
    openapi_extra=agent_brief(
        "One driver's safety-event metrics for a window (since coaching reset, this/last month, custom) with prior-period comparison and monthly score.",
        params={
            "driver_id": "Id of the Fleetmule driver; find it with list_drivers.",
            "start_date": "Window start, ISO 8601 date or datetime, e.g. '2026-09-01'. Required only when period is 'custom'; ignored otherwise.",
            "end_date": "Window end, ISO 8601, same format as start_date. Only used when period is 'custom'; defaults to now; must not be before start_date.",
        },
    ),
)
async def get_driver_safety_period_summary(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    period: str = Query(
        default="since_reset",
        pattern="^(since_reset|this_month|last_month|custom)$",
        description="Evaluation window: since_reset | this_month | last_month | custom",
    ),
    start_date: str | None = None,
    end_date: str | None = None,
    compare: bool = Query(
        default=True,
        description="Include prior-period metrics and score snapshots when available",
    ),
) -> Any:
    """Server-side period metrics for the Events tab (no 100-row client cap).

    Event coaching states (``coached``, ``needs_coaching``, …) are counted in
    place — coached events still contribute to ``total_events`` and the
    behavior breakdown. An evaluation reset only changes the window start;
    it never mutates provider coaching state.
    """
    from fleetmule_core.models.carrier_integration import TelematicsProvider
    from fleetmule_core.services import driver_safety_score_service as score_svc

    driver = await Driver.find(db, driver_id)
    if driver is None or driver.client_id != client.id:
        raise HTTPException(status_code=404, detail="Driver not found")

    try:
        start, end, label, latest_reset = await score_svc.resolve_period_window(
            db,
            client_id=client.id,
            driver_id=driver_id,
            period=period,
            start_date=start_date,
            end_date=end_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    current_raw = await score_svc.compute_event_period_metrics(
        db,
        client_id=client.id,
        driver_id=driver_id,
        start=start,
        end=end,
    )

    prior_metrics: PeriodEventMetrics | None = None
    prior_label: str | None = None
    score_current = None
    score_prior = None

    if compare:
        # Prior window: pre-reset span of equal length, or previous calendar month.
        if period == "since_reset" and latest_reset is not None:
            duration = end - start
            prior_end = start
            prior_start = prior_end - duration
            prior_label = "Before coaching reset"
        elif period == "last_month":
            # Compare last month to the month before it.
            from fleetmule_core.services.driver_safety_score_service import (
                previous_calendar_month_bounds,
            )

            prior_start_d, prior_end_d = previous_calendar_month_bounds(start.date())
            prior_start = datetime(
                prior_start_d.year, prior_start_d.month, prior_start_d.day, tzinfo=UTC
            )
            prior_end = datetime(
                prior_end_d.year,
                prior_end_d.month,
                prior_end_d.day,
                23,
                59,
                59,
                999000,
                tzinfo=UTC,
            )
            prior_label = prior_start_d.strftime("%B %Y")
        else:
            # this_month / custom / since_reset without reset → prior calendar month
            from fleetmule_core.services.driver_safety_score_service import (
                previous_calendar_month_bounds,
            )

            prior_start_d, prior_end_d = previous_calendar_month_bounds(end.date())
            prior_start = datetime(
                prior_start_d.year, prior_start_d.month, prior_start_d.day, tzinfo=UTC
            )
            prior_end = datetime(
                prior_end_d.year,
                prior_end_d.month,
                prior_end_d.day,
                23,
                59,
                59,
                999000,
                tzinfo=UTC,
            )
            prior_label = prior_start_d.strftime("%B %Y")

        prior_raw = await score_svc.compute_event_period_metrics(
            db,
            client_id=client.id,
            driver_id=driver_id,
            start=prior_start,
            end=prior_end,
        )
        prior_metrics = _metrics_schema(prior_raw)

        # Snapshot for the month containing each window's end (not its start).
        month_start = end.date().replace(day=1)
        score_current = _snapshot_schema(
            await score_svc.get_score_snapshot(
                db,
                driver_id=driver_id,
                provider=TelematicsProvider.samsara,
                period_start=month_start,
            )
        ) or _snapshot_schema(
            await score_svc.get_score_snapshot(
                db,
                driver_id=driver_id,
                provider=TelematicsProvider.motive,
                period_start=month_start,
            )
        )

        prior_month_start = prior_end.date().replace(day=1)
        score_prior = _snapshot_schema(
            await score_svc.get_score_snapshot(
                db,
                driver_id=driver_id,
                provider=TelematicsProvider.samsara,
                period_start=prior_month_start,
            )
        ) or _snapshot_schema(
            await score_svc.get_score_snapshot(
                db,
                driver_id=driver_id,
                provider=TelematicsProvider.motive,
                period_start=prior_month_start,
            )
        )

    return DriverSafetyPeriodSummary(
        period=period,
        period_label=label,
        start=start,
        end=end,
        current=_metrics_schema(current_raw),
        prior=prior_metrics,
        prior_label=prior_label,
        score_current=score_current,
        score_prior=score_prior,
        latest_reset=_reset_schema(latest_reset),
    )


@router.get(
    "/driver/{driver_id}/score-snapshots",
    response_model=list[ScoreSnapshotRead],
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="list_driver_score_snapshots",
    openapi_extra=agent_brief(
        "Lists a driver's stored monthly telematics safety scores (Samsara or Motive), newest month first. Score history, not events.",
        params={
            "driver_id": "Id of the Fleetmule driver; find it with list_drivers.",
            "limit": "How many monthly snapshots to return, 1-120 (default 24).",
        },
    ),
)
async def list_driver_score_snapshots(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    limit: int = Query(default=24, ge=1, le=120),
) -> Any:
    """List stored monthly telematics score snapshots for a driver."""
    from fleetmule_core.services import driver_safety_score_service as score_svc

    driver = await Driver.find(db, driver_id)
    if driver is None or driver.client_id != client.id:
        raise HTTPException(status_code=404, detail="Driver not found")

    rows = await score_svc.list_score_snapshots(
        db, client_id=client.id, driver_id=driver_id, limit=limit
    )
    return [ScoreSnapshotRead.model_validate(r) for r in rows]


@router.get(
    "/{event_id}/media-urls",
    response_model=MediaUrlResponse,
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="get_event_media_urls",
    openapi_extra=agent_brief(
        "Returns playable video links for one safety event; for Samsara it may re-fetch fresh links (they expire). Read-only; 404 if no footage.",
        params={
            "event_id": "Id of the safety event (the id field in list_safety_events results), not the telematics provider's id.",
        },
    ),
)
async def get_event_media_urls(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    event_id: int,
) -> Any:
    """Return fresh video URLs for a safety event, re-fetching from Samsara if stale.

    Cached for 30 minutes: if the event was updated within the last 30 minutes
    and already has media_urls, those are returned without contacting Samsara.
    Otherwise, the event is re-fetched from Samsara to get fresh presigned URLs.
    """
    event = await SafetyEvent.find(db, event_id)
    if event is None or event.client_id != client.id:
        raise HTTPException(status_code=404, detail="Safety event not found")

    # Motive delivers playable S3 links on the webhook payload itself
    # (`camera_media.downloadable_videos`), so its stored `media_urls` are
    # served as-is. There is no documented endpoint to re-mint them, so the
    # refresh path below must never run for Motive — a cache miss would
    # otherwise query Samsara with a Motive credential.
    _integration = await CarrierIntegration.find(db, event.integration_id)
    if _integration is not None and _integration.provider == TelematicsProvider.motive:
        playable = [
            url
            for url in (event.media_urls or [])
            if isinstance(url, str) and url.startswith(("http://", "https://"))
        ]
        if not playable:
            raise HTTPException(
                status_code=404,
                detail="No video footage available for this event",
            )
        return MediaUrlResponse(media_urls=playable, refreshed=False)

    # Cache check: return stored URLs if updated recently and media exists.
    # Normalise updated_at to UTC — SQLite returns naive datetimes.
    if event.updated_at is not None and event.media_urls:
        updated_at = event.updated_at
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=UTC)
        if (datetime.now(UTC) - updated_at).total_seconds() < 1800:
            return MediaUrlResponse(media_urls=event.media_urls, refreshed=False)

    integration = await CarrierIntegration.find(db, event.integration_id)
    if integration is None or integration.client_id != client.id:
        raise HTTPException(status_code=404, detail="Integration not found")

    try:
        fresh_urls = await safety_event_service.refresh_event_media_urls(
            db, event, integration, get_samsara_service(), get_encryption_service()
        )
    except Exception as exc:
        logger.error(
            "media_url_refresh_failed",
            event_id=event_id,
            error=str(exc),
            exc_info=True,
        )
        raise HTTPException(
            status_code=502,
            detail="Failed to refresh video URLs from Samsara",
        ) from exc

    if fresh_urls is None:
        raise HTTPException(
            status_code=404,
            detail="No video footage available for this event",
        )

    return MediaUrlResponse(media_urls=fresh_urls, refreshed=True)
