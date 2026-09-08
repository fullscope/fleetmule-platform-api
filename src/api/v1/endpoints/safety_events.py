"""Safety events endpoints — per-carrier telematics safety data."""

import re
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query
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

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.safety_event import (
    MediaUrlResponse,
    SafetyEventRead,
    SafetyEventSummary,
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


@router.get(
    "/",
    response_model=list[SafetyEventRead],
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="list_safety_events",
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

    state_str = event_state.value if event_state is not None else None

    if driver_id is not None:
        events = await safety_event_service.get_driver_safety_events(
            db,
            client_id=client.id,
            driver_id=driver_id,
            behavior_labels=parsed_labels,
            event_state=state_str,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            offset=offset,
        )
        # Filter here so this path stays compatible with fleetmule-core
        # v0.57.0, whose get_driver_safety_events has no integration_id kwarg.
        # Passing it through would 500 the existing driver-filtered list.
        if integration_id is not None:
            events = [e for e in events if e.integration_id == integration_id]
        return await _enrich_events(db, events, client.id)

    # General listing: filter by carrier, optionally by state/dates.
    conditions = [SafetyEvent.client_id == client.id]
    if integration_id is not None:
        conditions.append(SafetyEvent.integration_id == integration_id)

    if event_state is not None:
        conditions.append(SafetyEvent.event_state == event_state)

    if start_date is not None:
        start_dt = datetime.fromisoformat(start_date)
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=UTC)
        conditions.append(SafetyEvent.event_time >= start_dt)

    if end_date is not None:
        end_dt = datetime.fromisoformat(end_date)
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
    return await _enrich_events(db, events, client.id)


@router.get(
    "/{event_id}/media-urls",
    response_model=MediaUrlResponse,
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="get_event_media_urls",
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
        if not event.media_urls:
            raise HTTPException(
                status_code=404,
                detail="No video footage available for this event",
            )
        return MediaUrlResponse(media_urls=event.media_urls, refreshed=False)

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
