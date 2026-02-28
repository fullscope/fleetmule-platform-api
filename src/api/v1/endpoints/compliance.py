from datetime import UTC, datetime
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
from src.db.models.rbac import PERMISSIONS
from src.schemas.compliance import AlertGenerateResponse, AlertRead, AlertSummary
from src.services.compliance_service import generate_client_alerts
from src.services.fmcsa_service import fmcsa_service_instance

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
        carrier = await fmcsa_service_instance.get_carrier_by_dot(
            client.usdot_number
        )
        return {
            "basics": carrier.basics or {},
            "inspections_total": carrier.inspections_total,
            "inspections_vehicle_oos_rate": carrier.inspections_vehicle_oos_rate,
            "inspections_driver_oos_rate": carrier.inspections_driver_oos_rate,
            "crashes_total": carrier.crashes_total,
            "crashes_fatal": carrier.crashes_fatal,
            "crashes_injury": carrier.crashes_injury,
            "crashes_tow": carrier.crashes_tow,
            "safety_rating": carrier.safety_rating,
            "safety_rating_date": carrier.safety_rating_date,
        }
    except Exception as e:
        logger.error("Failed to fetch BASIC scores", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to fetch data from FMCSA",
        )


@router.get(
    "/inspections",
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def get_inspections(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get inspection records for this client. Currently sourced from FMCSA."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    # FMCSA public API does not expose individual inspection records
    return []


@router.get(
    "/crashes",
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def get_crashes(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get crash records for this client. Currently sourced from FMCSA."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    # FMCSA public API does not expose individual crash records
    return []


@router.get(
    "/violations",
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_VIEW))],
)
async def get_violations(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get violation records for this client. Currently sourced from FMCSA."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    # FMCSA public API does not expose individual violation records
    return []


@router.post(
    "/sync",
    dependencies=[Depends(require_permission(PERMISSIONS.COMPLIANCE_MANAGE))],
)
async def sync_compliance_data(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Trigger a refresh of FMCSA compliance data for this client."""
    if not client.usdot_number:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Client has no DOT number configured",
        )

    try:
        # Clear FMCSA cache for this DOT to force fresh fetch
        fmcsa_service_instance.cache = type(fmcsa_service_instance.cache)(
            ttl_seconds=fmcsa_service_instance.cache.ttl
        )

        carrier = await fmcsa_service_instance.get_carrier_by_dot(
            client.usdot_number
        )
        return {
            "status": "synced",
            "dot_number": carrier.dot_number,
            "legal_name": carrier.legal_name,
            "basics": carrier.basics or {},
            "inspections_total": carrier.inspections_total,
            "crashes_total": carrier.crashes_total,
        }
    except Exception as e:
        logger.error("Failed to sync FMCSA data", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to sync data from FMCSA",
        )
