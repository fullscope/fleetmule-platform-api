import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.integrations.fmcsa import (
    INSPECTION_FACILITY_MAP,
    decode_crash_condition,
    get_socrata_service,
)
from fleetmule_core.integrations.fmcsa.fmcsa_service import get_fmcsa_service
from fleetmule_core.models.carrier import Alert, AlertSeverity, AlertStatus
from fleetmule_core.models.dispute import Dispute
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.fmcsa import (
    FmcsaCarrierProfile,
    FmcsaCrash,
    FmcsaInspection,
    FmcsaInsurance,
    FmcsaViolation,
    ViolationType,
)
from fleetmule_core.services.compliance_service import generate_client_alerts
from sqlalchemy.exc import IntegrityError
from sqlmodel import func, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.compliance import (
    AlertGenerateResponse,
    AlertRead,
    AlertSummary,
    BasicCsaTrend,
    BasicTrendWindow,
    CarrierProfileRead,
    CarrierSafetyOverview,
    ComplianceBasicsResponse,
    CrashRead,
    CsaTrendResponse,
    InspectionCsaImpact,
    InspectionDriverAssign,
    InspectionRead,
    InspectionUpdate,
    InspectionVehicleAssign,
    InsuranceRecordRead,
    LinkingResultRead,
    ManualInspectionCreate,
    SyncResponse,
    SyncStatusRead,
    ViolationRead,
    ViolationWithBasic,
)

logger = structlog.get_logger(__name__)

router = APIRouter()
alerts_router = APIRouter()


# ---------- FMCSA basics TTL cache ----------


@dataclass
class _CachedBasics:
    data: "ComplianceBasicsResponse"
    expires_at: float  # time.monotonic() deadline


# DOT number → cached response; single-process, no locking needed.
_basics_cache: dict[str, _CachedBasics] = {}
_BASICS_CACHE_TTL_SECONDS: int = 30 * 60  # 30 minutes


# ---------- Alerts ----------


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
) -> Any:
    """List alerts for a client, with optional filters."""
    stmt = select(Alert).where(Alert.client_id == client.id)

    if status_filter is not None:
        stmt = stmt.where(Alert.status == status_filter)
    if severity is not None:
        stmt = stmt.where(Alert.severity == severity)
    if category is not None:
        stmt = stmt.where(Alert.category == category)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Alert.created_at,
            "severity": Alert.severity,
            "category": Alert.category,
        },
        default_column=Alert.created_at,
    )
    try:
        return await paginate(db, stmt)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("list_alerts_failed", client_id=client.id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load alerts: {exc}",
        ) from exc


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


@alerts_router.post(
    "/alerts/{alert_id}/resolve",
    response_model=AlertRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
)
async def resolve_alert(
    alert_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Mark an alert as resolved."""
    alert = await Alert.find(db, alert_id)
    if alert is None or alert.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found"
        )

    alert.status = AlertStatus.resolved
    alert.resolved_at = datetime.now(UTC)
    alert.resolved_by = str(current_user.id)
    await alert.save(db)
    return alert


@alerts_router.post(
    "/alerts/{alert_id}/dismiss",
    response_model=AlertRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
)
async def dismiss_alert(
    alert_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Dismiss an alert."""
    alert = await Alert.find(db, alert_id)
    if alert is None or alert.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found"
        )

    alert.status = AlertStatus.dismissed
    alert.resolved_at = datetime.now(UTC)
    alert.resolved_by = str(current_user.id)
    await alert.save(db)
    return alert


@alerts_router.get(
    "/alerts/summary",
    response_model=AlertSummary,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
)
async def alerts_summary(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get alert counts by severity for the dashboard widget."""
    stmt = (
        select(Alert.severity, func.count())
        .where(Alert.client_id == client.id, Alert.status == AlertStatus.active)
        .group_by(Alert.severity)
    )
    result = await db.execute(stmt)
    rows = result.all()

    counts = {row[0]: row[1] for row in rows}
    total = sum(counts.values())

    return AlertSummary(
        total=total,
        critical=counts.get(AlertSeverity.critical, 0),
        warning=counts.get(AlertSeverity.warning, 0),
        info=counts.get(AlertSeverity.info, 0),
    )


# ---------- FMCSA Compliance Data ----------


@router.get(
    "/basics",
    response_model=ComplianceBasicsResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
)
async def get_basic_scores(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get BASIC scores for this client from FMCSA SMS.

    Results are cached in-process for 30 minutes — FMCSA data changes at most
    daily, so this eliminates the 1-1.3 s cold-path cost for repeat callers.
    Stale cache is returned as a fallback when FMCSA is unreachable.
    """
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    dot = client.usdot_number
    now = time.monotonic()

    # Return cached response if still fresh.
    cached = _basics_cache.get(dot)
    if cached and cached.expires_at > now:
        return cached.data

    try:
        carrier = await get_fmcsa_service().get_carrier_by_dot(dot)
        basic_scores = get_fmcsa_service().parse_basics_array(
            carrier.basics,
            is_passenger_carrier=carrier.is_passenger_carrier or False,
        )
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
        )

        # Store in cache for 30 minutes.
        _basics_cache[dot] = _CachedBasics(
            data=response,
            expires_at=now + _BASICS_CACHE_TTL_SECONDS,
        )
        return response
    except Exception as e:
        # On FMCSA failure return stale cache if we have one (graceful degradation).
        if cached:
            logger.warning("fmcsa_fetch_failed_returning_stale", dot=dot, error=str(e))
            return cached.data
        logger.error("Failed to fetch BASIC scores", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to fetch data from FMCSA",
        ) from e


def _enrich_inspection(
    insp: FmcsaInspection,
    first_name: str | None = None,
    last_name: str | None = None,
    unit_number: str | None = None,
    has_dispute: bool = False,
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
    data.has_dispute = has_dispute

    return data


@router.get(
    "/inspections",
    response_model=list[InspectionRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
)
async def get_inspections(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int | None = None,
    vehicle_id: int | None = None,
) -> Any:
    """Get inspection records for this client from the cached database."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    has_dispute_expr = (
        select(1)
        .select_from(Dispute)
        .join(FmcsaViolation, Dispute.violation_id == FmcsaViolation.id)
        .where(FmcsaViolation.inspection_id == FmcsaInspection.id)
        .exists()
        .label("has_dispute")
    )

    stmt = (
        select(
            FmcsaInspection,
            Driver.first_name,
            Driver.last_name,
            Vehicle.unit_number,
            has_dispute_expr,
        )
        .outerjoin(Driver, FmcsaInspection.driver_id == Driver.id)
        .outerjoin(Vehicle, FmcsaInspection.vehicle_id == Vehicle.id)
        .where(FmcsaInspection.client_id == client.id)
        .order_by(FmcsaInspection.inspection_date.desc())
    )

    if driver_id is not None:
        stmt = stmt.where(FmcsaInspection.driver_id == driver_id)
    if vehicle_id is not None:
        stmt = stmt.where(FmcsaInspection.vehicle_id == vehicle_id)

    result = await db.execute(stmt)
    rows = result.all()

    enriched: list[InspectionRead] = []
    for insp, first_name, last_name, unit_number, has_dispute in rows:
        enriched.append(
            _enrich_inspection(
                insp, first_name, last_name, unit_number, bool(has_dispute)
            )
        )

    return enriched


@router.get(
    "/inspections/{inspection_id}",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
)
async def get_inspection_detail(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get a single inspection record with driver/vehicle denormalization."""
    try:
        has_dispute_expr = (
            select(1)
            .select_from(Dispute)
            .join(FmcsaViolation, Dispute.violation_id == FmcsaViolation.id)
            .where(FmcsaViolation.inspection_id == FmcsaInspection.id)
            .exists()
            .label("has_dispute")
        )
        stmt = (
            select(
                FmcsaInspection,
                Driver.first_name,
                Driver.last_name,
                Vehicle.unit_number,
                has_dispute_expr,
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
        insp, first_name, last_name, unit_number, has_dispute = row
        return _enrich_inspection(
            insp, first_name, last_name, unit_number, bool(has_dispute)
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "get_inspection_detail_failed",
            inspection_id=inspection_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load inspection: {exc}",
        ) from exc


@router.patch(
    "/inspections/{inspection_id}",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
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
        from src.workers.tasks.driver_scoring_sync import recompute_driver_score

        recompute_driver_score.delay(body.driver_id)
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

    inspection.driver_id = None
    if inspection.vehicle_id is None:
        inspection.link_method = None
        inspection.linked_by_user_id = None
        inspection.linked_at = None
    await inspection.save(db)

    return _enrich_inspection(inspection)


@router.post(
    "/inspections/{inspection_id}/link-vehicle",
    response_model=InspectionRead,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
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

    return await fleet_service.link_inspections_for_client(
        db, client_id=client.id, inspection_ids=[inspection_id]
    )


@router.get(
    "/inspections/{inspection_id}/violations",
    response_model=list[ViolationRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
)
async def get_inspection_violations(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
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

    stmt = select(FmcsaViolation).where(FmcsaViolation.inspection_id == inspection_id)
    result = await db.exec(stmt)
    return result.all()


# ---------------------------------------------------------------------------
# #6 — Manual inspection entry
# ---------------------------------------------------------------------------


@router.post(
    "/inspections",
    response_model=InspectionRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.manage"))],
    tags=["agent:compliance"],
)
async def create_manual_inspection(
    body: ManualInspectionCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Create a manually-entered inspection record for this carrier.

    The record is flagged with ``raw_payload.source = "manual"`` so it is
    distinguishable from FMCSA-synced inspections.

    De-dup guard: ``report_number`` has a UNIQUE constraint on the
    ``fmcsa_inspections`` table (enforced by the existing schema).  If a
    later FMCSA sync attempts to import the same report number it will hit
    the same unique constraint and the sync code de-dupes via upsert/skip —
    meaning no duplicate is created.  If the caller tries to POST the same
    report_number twice, this endpoint returns 409 Conflict.

    Optionally accepts a list of ``violations`` to attach in the same
    request; violation counts are derived from that list automatically.
    """
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    # De-dup check: report_number has a table-wide UNIQUE constraint, so we
    # check globally (not just for this carrier) to guarantee a clean 409
    # instead of a 500 from an IntegrityError on cross-carrier duplicates.
    existing = await db.exec(
        select(FmcsaInspection).where(
            FmcsaInspection.report_number == body.report_number,
        )
    )
    if existing.one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Inspection with report_number '{body.report_number}' already exists",
        )

    # Validate driver belongs to this carrier (if supplied)
    driver: Driver | None = None
    if body.driver_id is not None:
        drv_result = await db.exec(
            select(Driver).where(
                Driver.id == body.driver_id,
                Driver.client_id == client.id,
            )
        )
        driver = drv_result.one_or_none()
        if not driver:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Driver not found",
            )

    # Validate vehicle belongs to this carrier (if supplied)
    vehicle: Vehicle | None = None
    if body.vehicle_id is not None:
        veh_result = await db.exec(
            select(Vehicle).where(
                Vehicle.id == body.vehicle_id,
                Vehicle.client_id == client.id,
            )
        )
        vehicle = veh_result.one_or_none()
        if not vehicle:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Vehicle not found",
            )

    total_viol = len(body.violations)
    driver_viol = sum(1 for v in body.violations if v.violation_type == "driver")
    vehicle_viol = sum(1 for v in body.violations if v.violation_type != "driver")
    oos_total = sum(1 for v in body.violations if v.oos_status)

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
        total_violations_count=total_viol,
        driver_violations_count=driver_viol,
        vehicle_violations_count=vehicle_viol,
        oos_total=oos_total,
        driver_id=body.driver_id,
        vehicle_id=body.vehicle_id,
        notes=body.notes,
        # Flag as manual via raw_payload so the field survives FMCSA-sync
        # upserts (the sync code merges raw_payload, not overwrites).
        raw_payload={"source": "manual"},
        # Link tracking — manual entry by the current user
        link_method="manual" if (body.driver_id or body.vehicle_id) else None,
        linked_by_user_id=current_user.id
        if (body.driver_id or body.vehicle_id)
        else None,
        linked_at=datetime.now(UTC) if (body.driver_id or body.vehicle_id) else None,
    )
    try:
        await inspection.save(db)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Inspection with report_number '{body.report_number}' already exists",
        ) from None

    # Create attached violations
    for v in body.violations:
        viol = FmcsaViolation(
            inspection_id=inspection.id,
            violation_code=v.violation_code,
            violation_description=v.violation_description,
            violation_type=ViolationType(v.violation_type),
            oos_status=v.oos_status,
            basic_category=v.basic_category,
            severity=v.severity,
            citation_number=v.citation_number,
            unit_number=v.unit_number,
        )
        await viol.save(db)

    logger.info(
        "manual_inspection_created",
        inspection_id=inspection.id,
        report_number=body.report_number,
        client_id=client.id,
        created_by=current_user.id,
    )

    return _enrich_inspection(
        inspection,
        first_name=driver.first_name if driver else None,
        last_name=driver.last_name if driver else None,
        unit_number=vehicle.unit_number if vehicle else None,
    )


# ---------------------------------------------------------------------------
# #8 — Inspection CSA impact detail
# ---------------------------------------------------------------------------


@router.get(
    "/inspections/{inspection_id}/csa-impact",
    response_model=InspectionCsaImpact,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    tags=["agent:compliance"],
)
async def get_inspection_csa_impact(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Return the CSA impact for a single inspection.

    Surfaces the linked driver, all violations with their BASIC categories
    and OOS indicators, and a list of distinct BASIC categories affected.
    The frontend can use this to show "this inspection affects BASIC X".
    """
    # Fetch inspection + driver/vehicle names via JOIN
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
    result = await db.execute(stmt)
    row = result.one_or_none()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )
    insp, first_name, last_name, unit_number = row

    # Fetch violations
    viol_result = await db.exec(
        select(FmcsaViolation).where(FmcsaViolation.inspection_id == inspection_id)
    )
    violations = viol_result.all()

    # Determine if this was manually entered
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

    driver_name = (
        f"{first_name} {last_name}".strip() if first_name or last_name else None
    )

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


# ---------------------------------------------------------------------------
# #9 — CSA score prediction (time-weighted, 6/9/12-month trend)
# ---------------------------------------------------------------------------

# Canonical BASIC category names used in violation.basic_category
_BASIC_CATEGORIES: list[str] = [
    "Unsafe Driving",
    "Hours-of-Service Compliance",
    "Driver Fitness",
    "Controlled Substances/Alcohol",
    "Vehicle Maintenance",
    "Hazardous Materials Compliance",
    "Crash Indicator",
]

# Look-back windows in months
_TREND_WINDOWS: list[int] = [6, 9, 12]


def _compute_basic_trend(
    violations: list[tuple[date, int | None, bool]],  # (inspection_date, severity, oos)
    reference_date: date,
    window_months: int,
) -> BasicTrendWindow:
    """Compute a time-weighted CSA score for one BASIC in one window.

    Algorithm (deterministic):
    1. Filter violations whose inspection_date falls within [reference_date -
       window_months, reference_date].
    2. For each violation, compute a linear recency weight:
         weight = max(0.01, 1.0 - days_ago / window_days)
       The most recent event has weight ~1.0; the oldest event in the window
       has weight ~0.01 (floored).
    3. Weighted score = sum(effective_severity * weight) where
       effective_severity = (severity or 1).  Normalised to a monthly rate:
         weighted_score = total_weight_sum / window_months
    4. Trend direction: split the window in half; compare first-half vs
       second-half weighted score.  If second-half is >=10% higher →
       "worsening"; <=10% lower → "improving"; else → "stable".
    5. Projection: linear extrapolation forward by window_months/2 months
       using the half-period slope.
    """
    window_days = window_months * 30  # approximate
    cutoff = reference_date - timedelta(days=window_days)

    windowed = [
        (d, sev, oos) for d, sev, oos in violations if cutoff <= d <= reference_date
    ]

    if not windowed:
        return BasicTrendWindow(
            window_months=window_months,
            weighted_score=0.0,
            raw_violation_count=0,
            oos_count=0,
            trend="stable",
            projected_score=0.0,
        )

    oos_count = sum(1 for _, _, oos in windowed if oos)

    # Weighted score
    total_weighted = 0.0
    half_days = window_days / 2
    first_half_w = 0.0
    second_half_w = 0.0

    for insp_date, sev, _oos in windowed:
        days_ago = (reference_date - insp_date).days
        weight = max(0.01, 1.0 - days_ago / window_days)
        effective_sev = sev if sev and sev > 0 else 1
        contribution = effective_sev * weight
        total_weighted += contribution
        if days_ago <= half_days:
            second_half_w += contribution
        else:
            first_half_w += contribution

    weighted_score = round(total_weighted / window_months, 4)

    # Trend direction
    if first_half_w == 0 and second_half_w == 0:
        trend = "stable"
    elif first_half_w == 0:
        trend = "worsening"
    elif second_half_w == 0:
        trend = "improving"
    else:
        ratio = second_half_w / first_half_w
        if ratio >= 1.10:
            trend = "worsening"
        elif ratio <= 0.90:
            trend = "improving"
        else:
            trend = "stable"

    # Projection: slope = (second_half - first_half) / half_months
    half_months = window_months / 2
    slope = (second_half_w - first_half_w) / half_months if half_months > 0 else 0.0
    projected = round(max(0.0, weighted_score + slope * half_months / window_months), 4)

    return BasicTrendWindow(
        window_months=window_months,
        weighted_score=weighted_score,
        raw_violation_count=len(windowed),
        oos_count=oos_count,
        trend=trend,
        projected_score=projected,
    )


@router.get(
    "/csa-trend",
    response_model=CsaTrendResponse,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
    tags=["agent:compliance"],
)
async def get_csa_trend(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Return time-weighted CSA/BASIC trend and projection over 6/9/12-month windows.

    Computed on-the-fly from the stored violation + inspection history.
    No ML model — pure deterministic time-weighted algorithm (see
    ``_compute_basic_trend`` docstring for the full spec).

    Each BASIC category that has at least one violation in any of the three
    windows is included in the response.  Categories with zero violations in
    all windows are omitted for brevity.
    """
    reference_date = datetime.now(UTC).date()
    max_window_days = max(_TREND_WINDOWS) * 30
    cutoff = reference_date - timedelta(days=max_window_days)

    # Fetch violations for this carrier within the maximum look-back window.
    # Pushing the date filter into SQL avoids pulling all historical rows into
    # Python when the table is large.
    stmt = (
        select(
            FmcsaViolation.basic_category,
            FmcsaInspection.inspection_date,
            FmcsaViolation.severity,
            FmcsaViolation.oos_status,
        )
        .join(FmcsaInspection, FmcsaViolation.inspection_id == FmcsaInspection.id)
        .where(
            FmcsaInspection.client_id == client.id,
            FmcsaInspection.inspection_date >= cutoff,
        )
    )
    result = await db.execute(stmt)
    rows = result.all()

    # Group by basic_category → list of (date, severity, oos)
    by_basic: dict[str, list[tuple[date, int | None, bool]]] = {}
    for basic_cat, insp_date, severity, oos_status in rows:
        # Normalise None basic_category to a sentinel
        key = basic_cat or "Unknown"
        by_basic.setdefault(key, []).append((insp_date, severity, bool(oos_status)))

    basics_out: list[BasicCsaTrend] = []
    for basic_cat, viol_list in by_basic.items():
        windows_out: list[BasicTrendWindow] = []
        for wm in _TREND_WINDOWS:
            windows_out.append(_compute_basic_trend(viol_list, reference_date, wm))

        basics_out.append(BasicCsaTrend(basic_category=basic_cat, windows=windows_out))

    # Sort deterministically by category name
    basics_out.sort(key=lambda b: b.basic_category)

    return CsaTrendResponse(
        carrier_id=client.id,
        computed_at=datetime.now(UTC),
        basics=basics_out,
    )


@router.get(
    "/crashes",
    response_model=list[CrashRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
)
async def get_crashes(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get crash records for this client from the cached database."""
    try:
        if not client.usdot_number:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Client has no DOT number configured",
            )

        stmt = (
            select(FmcsaCrash)
            .where(FmcsaCrash.client_id == client.id)
            .order_by(FmcsaCrash.crash_date.desc())
        )
        result = await db.exec(stmt)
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
                    "weather_condition_id",
                    crash.raw_payload.get("weather_condition_id"),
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
                data.federal_recordable = (
                    crash.raw_payload.get("federal_recordable") == "Y"
                )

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
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("get_crashes_failed", client_id=client.id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load crashes: {exc}",
        ) from exc


@router.get(
    "/violations",
    response_model=list[ViolationRead],
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
)
async def get_violations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    inspection_id: int | None = None,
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

    stmt = stmt.order_by(FmcsaViolation.id)

    result = await db.exec(stmt)
    return result.all()


@router.get(
    "/carrier-profile",
    response_model=CarrierProfileRead | None,
    dependencies=[Depends(require_carrier_permission("compliance.view"))],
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

    # Also refresh FMCSA BASIC scores cache
    basics_result: dict | None = None
    try:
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
