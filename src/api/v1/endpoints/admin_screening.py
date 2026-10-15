"""Admin screening router — support actions on a driver's paid screenings.

Mounted at:
- ``POST /api/v1/admin/drivers/{driver_id}/psp/reopen`` — clear a PSP so it can
  be ordered again, optionally refunding its charge

A PSP is ordered once and a carrier cannot undo it, so an order placed on the
wrong CDL number (or left unusable) blocks the driver until support steps in.
This is that step.  It bypasses carrier membership checks and requires the
``super_admin`` system role.  It must NOT be exposed to MCP sub-agents.
"""

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Path, status
from fleetmule_core.models.driver import Driver
from fleetmule_core.services import hiring_service

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.schemas.admin import PspReopenRequest, PspReopenResult

log = structlog.get_logger()

router = APIRouter()


@router.post("/drivers/{driver_id}/psp/reopen", response_model=PspReopenResult)
async def reopen_psp(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    body: PspReopenRequest,
    driver_id: int = Path(...),
) -> Any:
    """Clear a driver's PSP so the carrier can order it again (super_admin only).

    With ``refund`` the charge for the order being cleared is credited back to
    the billing account that paid it — once; asking again refunds nothing.  The
    report already filed stays in the driver file.  Recorded in the driver's
    activity and the audit log.
    """
    driver = await Driver.find(db, driver_id)
    if driver is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Driver not found"
        )
    if driver.psp_ordered_at is None and driver.psp_status is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This driver has no PSP to re-open.",
        )

    refunded_cents = await hiring_service.reopen_psp_check(
        db,
        actor=current_user,
        candidate=driver,
        refund=body.refund,
        notes=body.notes,
    )
    log.info(
        "admin_psp_reopened",
        driver_id=driver.id,
        carrier_id=driver.client_id,
        user_id=current_user.id,
        refunded_cents=refunded_cents,
    )
    return PspReopenResult(driver_id=driver.id, refunded_cents=refunded_cents)
