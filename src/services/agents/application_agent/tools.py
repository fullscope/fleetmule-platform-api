"""Agent tools for the application assistant."""

from typing import Any

from pydantic_ai import RunContext
from sqlmodel import select

from src.db.models.candidate import CandidateActivity
from src.db.models.client import Activity, AlertSeverity
from src.db.models.driver import ApplicationStatus, Driver
from src.db.models.driver_application import (
    Accident,
    AddressHistory,
    EmploymentHistory,
    UnemploymentPeriod,
    Violation,
)
from src.schemas.driver_application import (
    AccidentCreate,
    AddressHistoryCreate,
    EmploymentHistoryCreate,
    UnemploymentPeriodCreate,
    ViolationCreate,
)

from .deps import ApplicationDeps
from .models import UpdateDetailsModel


async def update_details(
    ctx: RunContext[ApplicationDeps], info: UpdateDetailsModel
) -> str:
    app = ctx.deps.driver_application
    db = ctx.deps.db
    saved_data = info.model_dump(exclude_unset=True)
    saved_data = {k: v for k, v in saved_data.items() if v is not None}
    for field, value in saved_data.items():
        if field == "ssn":
            app.ssn_decrypted = value
        else:
            setattr(app, field, value)
    await app.save(db)
    return f"Details updated successfully. Saved data: {saved_data}"


async def submit_application(
    ctx: RunContext[ApplicationDeps], signature_name: str
) -> str:
    """Use this tool ONLY when the user provides their full name to sign and submit the application."""

    app = ctx.deps.driver_application

    # Hard gate — check missing fields before allowing submission
    progress, _, missing = app.get_progress()

    if progress < 100:
        return (
            f"Cannot submit yet. The application is only {progress}% complete. "
            f"The following required fields are still missing: "
            f"{', '.join(missing)}. "
            f"Please collect this information before submitting."
        )

    db = ctx.deps.db

    # We update the electronic consent flag automatically here.
    app.fcra_consent = True
    app.psp_consent = True
    app.drug_alcohol_consent = True
    app.electronic_signature_consent = True
    app.signature_name = signature_name

    # Note: submission_at and IP logic is normally handled by the actual post endpoint,
    # but we can set it to a pending state or fill it out here.

    await app.save(db)

    stmt = select(Driver).where(Driver.id == app.driver_id)
    result = await db.execute(stmt)
    driver = result.scalars().first()
    if driver:
        driver.application_status = ApplicationStatus.submitted
        # driver.application_progress = 100
        await driver.save(db)

        # Log Candidate Activity
        candidate_activity = CandidateActivity(
            driver_id=driver.id,
            type="application_submitted",
            description=f"Driver application submitted by <b>{signature_name}</b> (via AI Assistant)",
            metadata_={
                "signer_name": signature_name,
                "submitted_via": "ai_assistant",
            },
        )
        await candidate_activity.save(db)

        # Log Client-wide Activity
        client_activity = Activity(
            client_id=driver.client_id,
            text=f"Driver application submitted: {driver.first_name} {driver.last_name} (via AI Assistant)",
            type="driver_application_submitted",
            category="hiring",
            severity=AlertSeverity.info,
            entity_type="driver",
            entity_id=driver.id,
            entity_name=f"{driver.first_name} {driver.last_name}",
            metadata_={
                "signer_name": signature_name,
                "submitted_via": "ai_assistant",
            },
        )
        await client_activity.save(db)

    return "Application submitted and signed successfully! Tell the candidate congrats and application progress is complete, with very short/clear message."


async def add_employment(
    ctx: RunContext[ApplicationDeps], info: EmploymentHistoryCreate
) -> str:
    app = ctx.deps.driver_application
    db = ctx.deps.db
    saved_data = info.model_dump(exclude_unset=True)
    saved_data = {k: v for k, v in saved_data.items() if v is not None}
    row = EmploymentHistory(
        driver_application_id=app.id,
        **saved_data,
    )
    await row.save(db)
    return f"Employment history added. Saved data: {saved_data}"


async def add_address_history(
    ctx: RunContext[ApplicationDeps], info: AddressHistoryCreate
) -> str:
    app = ctx.deps.driver_application
    db = ctx.deps.db
    saved_data = info.model_dump(exclude_unset=True)
    saved_data = {k: v for k, v in saved_data.items() if v is not None}
    row = AddressHistory(
        driver_application_id=app.id,
        **saved_data,
    )
    await row.save(db)
    return f"Address history added. Saved data: {saved_data}"


async def add_violation(ctx: RunContext[ApplicationDeps], info: ViolationCreate) -> str:
    app = ctx.deps.driver_application
    db = ctx.deps.db
    saved_data = info.model_dump(exclude_unset=True)
    saved_data = {k: v for k, v in saved_data.items() if v is not None}
    row = Violation(
        driver_application_id=app.id,
        **saved_data,
    )
    await row.save(db)
    return f"Violation added. Saved data: {saved_data}"


async def add_accident(ctx: RunContext[ApplicationDeps], info: AccidentCreate) -> str:
    app = ctx.deps.driver_application
    db = ctx.deps.db
    saved_data = info.model_dump(exclude_unset=True)
    saved_data = {k: v for k, v in saved_data.items() if v is not None}
    row = Accident(
        driver_application_id=app.id,
        **saved_data,
    )
    await row.save(db)
    return f"Accident added. Saved data: {saved_data}"


async def add_unemployment_period(
    ctx: RunContext[ApplicationDeps], info: UnemploymentPeriodCreate
) -> str:
    app = ctx.deps.driver_application
    db = ctx.deps.db
    saved_data = info.model_dump(exclude_unset=True)
    saved_data = {k: v for k, v in saved_data.items() if v is not None}
    row = UnemploymentPeriod(
        driver_application_id=app.id,
        **saved_data,
    )
    await row.save(db)
    return f"Unemployment period added. Saved data: {saved_data}"


async def get_application_summary(ctx: RunContext[ApplicationDeps]) -> dict[str, Any]:
    app = ctx.deps.driver_application
    db = ctx.deps.db

    # Refresh app to get latest relationships
    await db.refresh(app)

    # res = app.model_dump(exclude={"ssn_encrypted"})
    # res["ssn_decrypted"] = app.ssn_decrypted
    # res["employment_history"] = [x.model_dump() for x in app.employment_history]
    # res["address_history"] = [x.model_dump() for x in app.address_history]
    # res["violations"] = [x.model_dump() for x in app.violations]
    # res["accidents"] = [x.model_dump() for x in app.accidents]
    # res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    # return {"status": "success", "summary": res}

    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["ssn"] = app.ssn_decrypted
    res["employment_history"] = f"({len(app.employment_history)})"
    res["address_history"] = f"({len(app.address_history)})"
    res["violations"] = f"({len(app.violations)})"
    res["accidents"] = f"({len(app.accidents)})"
    res["unemployment_periods"] = f"({len(app.unemployment_periods)})"
    return {"status": "success", "summary": res}
