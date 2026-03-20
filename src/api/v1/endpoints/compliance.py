from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import func, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    require_permission,
)
from src.db.models.client import Alert, AlertCategory, AlertSeverity, AlertStatus
from src.db.models.fmcsa import FmcsaCrash, FmcsaInspection, FmcsaViolation
from src.db.models.rbac import PERMISSIONS
from src.schemas.compliance import (
    AlertGenerateResponse,
    AlertRead,
    AlertSummary,
    CarrierSafetyOverview,
    ComplianceBasicsResponse,
    CrashRead,
    InspectionRead,
    SyncResponse,
    SyncStatusRead,
    ViolationRead,
)
from src.services.compliance_service import generate_client_alerts
from src.services.fmcsa_service import fmcsa_service_instance
from src.services.fmcsa_socrata_service import get_socrata_service

logger = structlog.get_logger(__name__)

router = APIRouter()


@router.get(
    "/alerts",
    response_model=list[AlertRead],
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def list_alerts(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    status_filter: AlertStatus | None = None,
    severity: AlertSeverity | None = None,
    category: AlertCategory | None = None,
) -> Any:
    """List alerts for a client, with optional filters."""
    stmt = select(Alert).where(Alert.client_id == client.id)

    if status_filter is not None:
        stmt = stmt.where(Alert.status == status_filter)
    if severity is not None:
        stmt = stmt.where(Alert.severity == severity)
    if category is not None:
        stmt = stmt.where(Alert.category == category)

    stmt = stmt.order_by(Alert.created_at.desc())

    result = await db.execute(stmt)
    return result.scalars().all()


@router.post(
    "/alerts/generate",
    response_model=AlertGenerateResponse,
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_MANAGE))],
)
async def trigger_alert_generation(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Manually trigger a compliance scan for this client."""
    counts = await generate_client_alerts(client.id, db)
    return AlertGenerateResponse(**counts)


@router.post(
    "/alerts/{alert_id}/resolve",
    response_model=AlertRead,
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_MANAGE))],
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


@router.post(
    "/alerts/{alert_id}/dismiss",
    response_model=AlertRead,
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_MANAGE))],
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


@router.get(
    "/alerts/summary",
    response_model=AlertSummary,
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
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
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def get_basic_scores(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get BASIC scores for this client from FMCSA SMS."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    try:
        carrier = await fmcsa_service_instance.get_carrier_by_dot(client.usdot_number)
        basic_scores = fmcsa_service_instance.parse_basics_array(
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
        return ComplianceBasicsResponse(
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
    except Exception as e:
        logger.error("Failed to fetch BASIC scores", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to fetch data from FMCSA",
        ) from e


@router.get(
    "/inspections",
    response_model=list[InspectionRead],
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def get_inspections(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get inspection records for this client from the cached database."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    stmt = (
        select(FmcsaInspection)
        .where(FmcsaInspection.client_id == client.id)
        .order_by(FmcsaInspection.inspection_date.desc())
    )
    result = await db.execute(stmt)
    inspections = result.scalars().all()

    enriched: list[InspectionRead] = []
    for insp in inspections:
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
                    pass
            data.county_code_state = insp.raw_payload.get("county_code_state")
        enriched.append(data)

    return enriched


@router.get(
    "/inspections/{inspection_id}/violations",
    response_model=list[ViolationRead],
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def get_inspection_violations(
    inspection_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get violations for a specific inspection belonging to this client."""
    insp_result = await db.execute(
        select(FmcsaInspection).where(
            FmcsaInspection.id == inspection_id,
            FmcsaInspection.client_id == client.id,
        )
    )
    inspection = insp_result.scalar_one_or_none()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found"
        )

    stmt = select(FmcsaViolation).where(FmcsaViolation.inspection_id == inspection_id)
    result = await db.execute(stmt)
    return result.scalars().all()


@router.get(
    "/crashes",
    response_model=list[CrashRead],
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def get_crashes(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get crash records for this client from the cached database."""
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
    result = await db.execute(stmt)
    crashes = result.scalars().all()

    enriched: list[CrashRead] = []
    for crash in crashes:
        data = CrashRead.model_validate(crash, from_attributes=True)
        if crash.raw_payload:
            data.city = crash.raw_payload.get("city")
            data.light_condition = crash.raw_payload.get(
                "light_condition"
            ) or crash.raw_payload.get("light_cond")
            data.weather_condition = crash.raw_payload.get(
                "weather_condition"
            ) or crash.raw_payload.get("weather_cond")
            data.road_surface_condition = crash.raw_payload.get(
                "road_surface_condition"
            ) or crash.raw_payload.get("road_surface_cond")
            data.vehicle_license_number = crash.raw_payload.get(
                "vehicle_license_number"
            ) or crash.raw_payload.get("license_number")
            data.vehicle_license_state = crash.raw_payload.get(
                "vehicle_license_state"
            ) or crash.raw_payload.get("license_state")
        enriched.append(data)

    return enriched


@router.get(
    "/violations",
    response_model=list[ViolationRead],
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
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

    result = await db.execute(stmt)
    return result.scalars().all()


@router.get(
    "/sync-status",
    response_model=list[SyncStatusRead],
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def get_sync_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get the FMCSA data sync status for this client."""
    service = get_socrata_service()
    raw_statuses = await service.get_sync_status(client.id, db)
    return [SyncStatusRead(**s) for s in raw_statuses]


@router.post(
    "/sync",
    response_model=SyncResponse,
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_MANAGE))],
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
        sync_statuses_raw = await service.get_sync_status(client.id, db)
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
    result = await service.sync_all(client.id, client.usdot_number, db)

    # Also refresh FMCSA BASIC scores cache
    basics_result: dict | None = None
    try:
        fmcsa_service_instance.cache = type(fmcsa_service_instance.cache)(
            ttl_seconds=fmcsa_service_instance.cache.ttl
        )
        carrier = await fmcsa_service_instance.get_carrier_by_dot(client.usdot_number)
        basics_result = {
            "status": "synced",
            "inspections_total": carrier.inspections_total,
        }
    except Exception as e:
        logger.error("Failed to sync FMCSA basics", error=str(e))
        basics_result = {"status": "failed", "error": str(e)}

    # Get final sync statuses
    sync_statuses_raw = await service.get_sync_status(client.id, db)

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
        sync_statuses=[SyncStatusRead(**s) for s in sync_statuses_raw],
    )
