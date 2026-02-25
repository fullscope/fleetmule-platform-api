from typing import Any

from fastapi import APIRouter, BackgroundTasks, Request, status
from sqlmodel import select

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
