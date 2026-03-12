from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Request
from sqlmodel import select

logger = structlog.get_logger()

from src.api.deps import AsyncSessionDep
from src.db.models.driver import Driver

router = APIRouter()


@router.post("/checkr")
async def checkr_webhook(
    request: Request,
    db: AsyncSessionDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Handle Checkr webhooks."""
    payload = await request.json()

    event_type = payload.get("type")
    obj = payload.get("data", {}).get("object", {})

    if event_type == "report.completed":
        # report.completed is the top-level report — maps to background check
        report_id = obj.get("id")
        if not report_id:
            return {"status": "received"}

        result = await db.execute(
            select(Driver).where(Driver.checkr_report_id == report_id)
        )
        driver = result.scalar_one_or_none()
        if not driver:
            return {"status": "received"}  # idempotent

        check_result = obj.get("result", "")  # clear / consider / suspended
        driver.checkr_background_status = check_result
        driver.checkr_background_result = check_result
        await driver.save(db)

        # In-app notification for background check result
        from src.services.notification_service import notify_screening_complete

        await notify_screening_complete(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            screening_type="Background Check",
            passed=check_result == "clear",
            db=db,
        )

        # Fire-and-forget SMS for background check result
        from src.services.sms_service import get_sms_service

        sms_service = get_sms_service()
        if sms_service.is_configured() and driver.phone:
            sms_type = (
                "background_passed" if check_result == "clear" else "background_failed"
            )
            background_tasks.add_task(
                sms_service.send_hiring_sms,
                driver,
                sms_type,
                {
                    "candidateName": f"{driver.first_name} {driver.last_name}",
                },
            )

    elif event_type == "motor_vehicle_report.completed":
        # MVR subreport completed — only update MVR fields
        parent_report_id = obj.get("report_id")
        if not parent_report_id:
            return {"status": "received"}

        result = await db.execute(
            select(Driver).where(Driver.checkr_report_id == parent_report_id)
        )
        driver = result.scalar_one_or_none()
        if not driver:
            return {"status": "received"}

        mvr_result = obj.get("result", "")
        driver.checkr_mvr_status = mvr_result
        driver.checkr_mvr_result = mvr_result
        await driver.save(db)

        # In-app notification for MVR result
        from src.services.notification_service import notify_screening_complete

        await notify_screening_complete(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            screening_type="MVR",
            passed=mvr_result == "clear",
            db=db,
        )

        # Fire-and-forget SMS for MVR result
        from src.services.sms_service import get_sms_service

        sms_service = get_sms_service()
        if sms_service.is_configured() and driver.phone:
            sms_type = "mvr_passed" if mvr_result == "clear" else "mvr_failed"
            background_tasks.add_task(
                sms_service.send_hiring_sms,
                driver,
                sms_type,
                {
                    "candidateName": f"{driver.first_name} {driver.last_name}",
                },
            )

    return {"status": "received"}


@router.post("/tazworks")
async def tazworks_webhook(
    request: Request,
    db: AsyncSessionDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """
    Handle TazWorks MVR order status postback (data postback).

    TazWorks sends a JSON postback when an order status changes (configured
    in the TazWorks portal under client postback settings).

    Expected JSON payload:
        {
          "orderGuid": "3d3429e3-...",
          "orderStatus": "complete",    # or "new", "pending", "internal-error", etc.
          "reportUrl": "https://..."    # optional — link to the report
        }

    TazWorks orderStatus values:
        new, pending, app-pending, app-ready, pending review,
        complete, internal-error, canceled, client message,
        dispatched qc, draft, end-user, pre-pull, qa review, archived

    Configure postback URL in TazWorks portal:  <base_url>/api/v1/webhooks/tazworks
    """
    payload = await request.json()
    logger.info("tazworks_webhook_received", payload=payload)

    # Support both flat postback format {"orderGuid", "orderStatus", "reportUrl"}
    # and nested format {"orderDetail": {"status", "reportUrl"}, ...}
    order_detail = payload.get("orderDetail") or {}

    order_guid: str = (
        payload.get("orderGuid")
        or order_detail.get("orderGuid")
        or ""
    ).strip()
    if not order_guid:
        return {"status": "received"}

    raw_status: str = (
        payload.get("orderStatus")
        or order_detail.get("status")
        or ""
    ).strip().lower()
    report_url: str | None = (
        payload.get("reportUrl")
        or order_detail.get("reportUrl")
        or None
    )

    # Normalize TazWorks orderStatus → our standard values
    # "complete" is terminal — everything else is still in-flight or errored
    STATUS_MAP: dict[str, str] = {
        "new": "pending",
        "pending": "pending",
        "app-pending": "pending",
        "app-ready": "pending",
        "dispatched qc": "pending",
        "draft": "pending",
        "end-user": "pending",
        "pre-pull": "pending",
        "pending review": "pending",
        "qa review": "pending",
        "client message": "pending",
        "archived": "pending",
        "complete": "clear",
        "internal-error": "error",
        "canceled": "cancelled",
    }
    normalized_status = STATUS_MAP.get(raw_status, "pending")
    is_complete = raw_status == "complete"

    result = await db.execute(select(Driver).where(Driver.mvr_order_id == order_guid))
    driver = result.scalar_one_or_none()
    if not driver:
        return {"status": "received"}  # idempotent — unknown order GUID

    driver.mvr_status = normalized_status
    # Derive mvr_result from normalized status
    if normalized_status == "clear":
        driver.mvr_result = "pass"
    elif normalized_status in ("error", "cancelled"):
        driver.mvr_result = None
    elif normalized_status != "pending":
        driver.mvr_result = "review"
    if report_url:
        driver.mvr_report_url = report_url
    if is_complete:
        driver.mvr_completed_at = datetime.now(UTC)
    await driver.save(db)

    if is_complete:
        passed = normalized_status == "clear"

        # In-app notification
        from src.services.notification_service import notify_screening_complete

        await notify_screening_complete(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            screening_type="MVR",
            passed=passed,
            db=db,
        )

        # Fire-and-forget SMS
        from src.services.sms_service import get_sms_service

        sms_service = get_sms_service()
        if sms_service.is_configured() and driver.phone:
            sms_type = "mvr_passed" if passed else "mvr_failed"
            background_tasks.add_task(
                sms_service.send_hiring_sms,
                driver,
                sms_type,
                {"candidateName": f"{driver.first_name} {driver.last_name}"},
            )

    return {"status": "received"}


@router.post("/resend")
async def resend_webhook(
    request: Request,
    db: AsyncSessionDep,
) -> Any:
    """Handle Resend email webhooks."""
    payload = await request.json()
    # Process event
    event_type = payload.get("type")
    print(f"Received Resend event: {event_type}")

    return {"status": "received"}
