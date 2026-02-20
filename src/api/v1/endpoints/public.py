from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.db.models.application import (
    ApplicationSection,
    ApplicationSignature,
)
from src.db.models.driver import Driver
from src.schemas.application import (
    ApplicationSectionUpdate,
    ApplicationSignatureCreate,
)

router = APIRouter()


@router.get("/apply/{token}")
async def get_application(
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Validate token and return application link."""
    result = await db.execute(select(Driver).where(Driver.application_token == token))
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    if driver.lifecycle_stage in {"terminated", "inactive"}:
        raise HTTPException(status_code=410, detail="Application link expired")

    if (
        driver.application_status == "submitted"
        or driver.application_status == "approved"
    ):
        raise HTTPException(status_code=400, detail="Application already submitted")

    return {
        "id": driver.id,
        "driver_id": driver.id,
        "token": driver.application_token,
        "status": driver.application_status,
        "progress_percentage": driver.application_progress,
    }


@router.post("/apply/{token}/section/{section_id}")
async def save_section(
    db: AsyncSessionDep,
    token: str,
    section_id: str,
    section_in: ApplicationSectionUpdate,
) -> Any:
    """Save progress on an application section."""
    result = await db.execute(select(Driver).where(Driver.application_token == token))
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    # Update or create section
    result = await db.execute(
        select(ApplicationSection).where(
            ApplicationSection.driver_id == driver.id,
            ApplicationSection.section_id == section_id,
        )
    )
    section = result.scalar_one_or_none()

    if not section:
        section = ApplicationSection(
            driver_id=driver.id,
            section_id=section_id,
            **section_in.model_dump(),
        )
    else:
        if section.is_locked:
            raise HTTPException(status_code=400, detail="Section is locked")
        section.data = section_in.data
        section.status = section_in.status if section_in.status else "incomplete"

    await section.save(db)

    # Recalculate progress (simplified)
    # TODO: Proper progress calculation logic
    driver.application_status = "in_progress"
    await driver.save(db)

    return {"status": "success"}


@router.post("/apply/{token}/sign")
async def sign_application(
    db: AsyncSessionDep,
    token: str,
    signature_in: ApplicationSignatureCreate,
) -> Any:
    """Submit final signature."""
    result = await db.execute(select(Driver).where(Driver.application_token == token))
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    # Save signature
    signature = ApplicationSignature(
        driver_id=driver.id,
        **signature_in.model_dump(),
        ip_address="127.0.0.1",  # TODO: capturing real IP from request
    )
    await signature.save(db)

    # Mark as completed
    driver.application_status = "submitted"
    driver.application_progress = 100
    await driver.save(db)

    # TODO: Trigger PDF generation task

    return {"status": "success"}
