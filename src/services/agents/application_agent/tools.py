"""Agent tools for the application assistant."""

from typing import Any

import structlog
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.client import Activity, AlertSeverity
from fleetmule_core.models.driver import ApplicationStatus, Driver
from fleetmule_core.models.driver_application import (
    Accident,
    AddressHistory,
    EmploymentHistory,
    UnemploymentPeriod,
    Violation,
)
from pydantic_ai import RunContext
from sqlmodel import select

from src.schemas.driver_application import (
    AccidentCreate,
    AccidentUpdate,
    AddressHistoryCreate,
    AddressHistoryUpdate,
    AddressUpdate,
    DrivingSchoolUpdate,
    EducationUpdate,
    EmploymentHistoryCreate,
    EmploymentHistoryUpdate,
    FmcsrUpdate,
    LegalUpdate,
    LicenseUpdate,
    MedicalUpdate,
    MilitaryUpdate,
    PersonalInfoUpdate,
    PreviousOrientationUpdate,
    UnemploymentPeriodCreate,
    UnemploymentPeriodUpdate,
    ViolationCreate,
    ViolationUpdate,
)

from .deps import ApplicationDeps

logger = structlog.get_logger(__name__)


async def update_personal_info(
    ctx: RunContext[ApplicationDeps], info: PersonalInfoUpdate
) -> str:
    """Save personal information: name, DOB, email, phone, SSN.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            if field == "ssn":
                app.ssn_decrypted = value
                if not app.ssn_encrypted:
                    logger.error(
                        "ssn_encryption_failed",
                        msg="SSN was set but ssn_encrypted is empty",
                    )
            else:
                setattr(app, field, value)
        await app.save(db)
        return f"Personal info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_personal_info_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving personal info: {str(e)}. Please retry."


async def update_address(ctx: RunContext[ApplicationDeps], info: AddressUpdate) -> str:
    """Save current address fields.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"Address updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_address_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving address: {str(e)}. Please retry."


async def update_license(ctx: RunContext[ApplicationDeps], info: LicenseUpdate) -> str:
    """Save license information.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"License info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_license_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving license info: {str(e)}. Please retry."


async def update_medical(ctx: RunContext[ApplicationDeps], info: MedicalUpdate) -> str:
    """Save medical certification details.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"Medical info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_medical_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving medical info: {str(e)}. Please retry."


async def update_fmcsr(ctx: RunContext[ApplicationDeps], info: FmcsrUpdate) -> str:
    """Save FMCSR compliance answers.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"FMCSR info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_fmcsr_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving FMCSR info: {str(e)}. Please retry."


async def update_legal(ctx: RunContext[ApplicationDeps], info: LegalUpdate) -> str:
    """Save legal/background information.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"Legal info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_legal_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving legal info: {str(e)}. Please retry."


async def update_military(
    ctx: RunContext[ApplicationDeps], info: MilitaryUpdate
) -> str:
    """Save military service information.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"Military info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_military_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving military info: {str(e)}. Please retry."


async def update_education(
    ctx: RunContext[ApplicationDeps], info: EducationUpdate
) -> str:
    """Save education details.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"Education info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_education_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving education info: {str(e)}. Please retry."


async def update_driving_school(
    ctx: RunContext[ApplicationDeps], info: DrivingSchoolUpdate
) -> str:
    """Save driving school details.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"Driving school info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_driving_school_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving driving school info: {str(e)}. Please retry."


async def update_previous_orientation(
    ctx: RunContext[ApplicationDeps], info: PreviousOrientationUpdate
) -> str:
    """Save previous orientation details.
    ONLY include fields the user explicitly stated in their message."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        saved_data = info.model_dump(exclude_unset=True)
        saved_data = {k: v for k, v in saved_data.items() if v is not None}
        for field, value in saved_data.items():
            setattr(app, field, value)
        await app.save(db)
        return f"Previous orientation info updated. Saved: {list(saved_data.keys())}"
    except Exception as e:
        logger.error(
            "update_previous_orientation_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving previous orientation info: {str(e)}. Please retry."


async def submit_application(
    ctx: RunContext[ApplicationDeps], signature_name: str
) -> str:
    """Use this tool ONLY when the user provides their full name to sign and submit the application."""

    try:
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
    except Exception as e:
        logger.error(
            "submit_application_failed",
            error=str(e),
            signature_name=signature_name,
        )
        return (
            f"Error submitting application: {str(e)}. Please retry with corrected data."
        )


async def add_employment(
    ctx: RunContext[ApplicationDeps], info: EmploymentHistoryCreate
) -> str:
    try:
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
    except Exception as e:
        logger.error(
            "add_employment_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving employment history: {str(e)}. Please retry with corrected data."


async def add_address_history(
    ctx: RunContext[ApplicationDeps], info: AddressHistoryCreate
) -> str:
    try:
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
    except Exception as e:
        logger.error(
            "add_address_history_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return (
            f"Error saving address history: {str(e)}. Please retry with corrected data."
        )


async def add_violation(ctx: RunContext[ApplicationDeps], info: ViolationCreate) -> str:
    try:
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
    except Exception as e:
        logger.error(
            "add_violation_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving violation: {str(e)}. Please retry with corrected data."


async def add_accident(ctx: RunContext[ApplicationDeps], info: AccidentCreate) -> str:
    try:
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
    except Exception as e:
        logger.error(
            "add_accident_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving accident: {str(e)}. Please retry with corrected data."


async def add_unemployment_period(
    ctx: RunContext[ApplicationDeps], info: UnemploymentPeriodCreate
) -> str:
    try:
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
    except Exception as e:
        logger.error(
            "add_unemployment_period_failed",
            error=str(e),
            data=info.model_dump(exclude_unset=True),
        )
        return f"Error saving unemployment period: {str(e)}. Please retry with corrected data."


async def get_application_summary(ctx: RunContext[ApplicationDeps]) -> dict[str, Any]:
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db

        # Refresh app to get latest relationships
        await db.refresh(app)

        res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
        res["ssn"] = app.ssn_decrypted
        res["employment_history"] = [
            {
                "id": e.id,
                "employer_name": e.employer_name,
                "employer_city": e.employer_city,
                "start_date": str(e.start_date) if e.start_date else None,
                "end_date": str(e.end_date) if e.end_date else None,
            }
            for e in app.employment_history
        ]
        res["address_history"] = [
            {
                "id": a.id,
                "street_address": a.street_address,
                "city": a.city,
                "state_province": a.state_province,
                "from_date": str(a.from_date) if a.from_date else None,
                "to_date": str(a.to_date) if a.to_date else None,
            }
            for a in app.address_history
        ]
        res["violations"] = [
            {
                "id": v.id,
                "violation_type": v.violation_type,
                "violation_date": str(v.violation_date) if v.violation_date else None,
                "location": v.location,
            }
            for v in app.violations
        ]
        res["accidents"] = [
            {
                "id": a.id,
                "accident_date": str(a.accident_date) if a.accident_date else None,
                "location": a.location,
                "description": a.description,
            }
            for a in app.accidents
        ]
        res["unemployment_periods"] = [
            {
                "id": u.id,
                "from_date": str(u.from_date) if u.from_date else None,
                "to_date": str(u.to_date) if u.to_date else None,
                "reason": u.reason,
            }
            for u in app.unemployment_periods
        ]
        return {"status": "success", "summary": res}
    except Exception as e:
        logger.error("get_application_summary_failed", error=str(e))
        return {"status": "error", "error": str(e)}


async def edit_employment(
    ctx: RunContext[ApplicationDeps], info: EmploymentHistoryUpdate
) -> str:
    """Edit an existing employment history entry. Use the entry ID from get_application_summary."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((e for e in app.employment_history if e.id == info.id), None)
        if not entry:
            return f"Employment entry with ID {info.id} not found in this application."
        updates = info.model_dump(exclude_unset=True, exclude={"id"})
        updates = {k: v for k, v in updates.items() if v is not None}
        if not updates:
            return "No fields to update were provided."
        for field, value in updates.items():
            setattr(entry, field, value)
        await entry.save(db)
        return f"Employment entry {info.id} updated. Changed: {list(updates.keys())}"
    except Exception as e:
        logger.error("edit_employment_failed", error=str(e), entry_id=info.id)
        return f"Error editing employment entry: {str(e)}"


async def edit_address_history(
    ctx: RunContext[ApplicationDeps], info: AddressHistoryUpdate
) -> str:
    """Edit an existing address history entry. Use the entry ID from get_application_summary."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((a for a in app.address_history if a.id == info.id), None)
        if not entry:
            return f"Address entry with ID {info.id} not found in this application."
        updates = info.model_dump(exclude_unset=True, exclude={"id"})
        updates = {k: v for k, v in updates.items() if v is not None}
        if not updates:
            return "No fields to update were provided."
        for field, value in updates.items():
            setattr(entry, field, value)
        await entry.save(db)
        return f"Address entry {info.id} updated. Changed: {list(updates.keys())}"
    except Exception as e:
        logger.error("edit_address_history_failed", error=str(e), entry_id=info.id)
        return f"Error editing address entry: {str(e)}"


async def edit_violation(
    ctx: RunContext[ApplicationDeps], info: ViolationUpdate
) -> str:
    """Edit an existing violation entry. Use the entry ID from get_application_summary."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((v for v in app.violations if v.id == info.id), None)
        if not entry:
            return f"Violation entry with ID {info.id} not found in this application."
        updates = info.model_dump(exclude_unset=True, exclude={"id"})
        updates = {k: v for k, v in updates.items() if v is not None}
        if not updates:
            return "No fields to update were provided."
        for field, value in updates.items():
            setattr(entry, field, value)
        await entry.save(db)
        return f"Violation entry {info.id} updated. Changed: {list(updates.keys())}"
    except Exception as e:
        logger.error("edit_violation_failed", error=str(e), entry_id=info.id)
        return f"Error editing violation entry: {str(e)}"


async def edit_accident(ctx: RunContext[ApplicationDeps], info: AccidentUpdate) -> str:
    """Edit an existing accident entry. Use the entry ID from get_application_summary."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((a for a in app.accidents if a.id == info.id), None)
        if not entry:
            return f"Accident entry with ID {info.id} not found in this application."
        updates = info.model_dump(exclude_unset=True, exclude={"id"})
        updates = {k: v for k, v in updates.items() if v is not None}
        if not updates:
            return "No fields to update were provided."
        for field, value in updates.items():
            setattr(entry, field, value)
        await entry.save(db)
        return f"Accident entry {info.id} updated. Changed: {list(updates.keys())}"
    except Exception as e:
        logger.error("edit_accident_failed", error=str(e), entry_id=info.id)
        return f"Error editing accident entry: {str(e)}"


async def edit_unemployment_period(
    ctx: RunContext[ApplicationDeps], info: UnemploymentPeriodUpdate
) -> str:
    """Edit an existing unemployment period entry. Use the entry ID from get_application_summary."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((u for u in app.unemployment_periods if u.id == info.id), None)
        if not entry:
            return f"Unemployment period entry with ID {info.id} not found in this application."
        updates = info.model_dump(exclude_unset=True, exclude={"id"})
        updates = {k: v for k, v in updates.items() if v is not None}
        if not updates:
            return "No fields to update were provided."
        for field, value in updates.items():
            setattr(entry, field, value)
        await entry.save(db)
        return f"Unemployment period entry {info.id} updated. Changed: {list(updates.keys())}"
    except Exception as e:
        logger.error("edit_unemployment_period_failed", error=str(e), entry_id=info.id)
        return f"Error editing unemployment period entry: {str(e)}"


async def delete_employment(ctx: RunContext[ApplicationDeps], entry_id: int) -> str:
    """Delete an employment history entry by its ID."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((e for e in app.employment_history if e.id == entry_id), None)
        if not entry:
            return f"Employment entry with ID {entry_id} not found in this application."
        await entry.delete(db)
        return f"Employment entry {entry_id} deleted successfully."
    except Exception as e:
        logger.error("delete_employment_failed", error=str(e), entry_id=entry_id)
        return f"Error deleting employment entry: {str(e)}"


async def delete_address_history(
    ctx: RunContext[ApplicationDeps], entry_id: int
) -> str:
    """Delete an address history entry by its ID."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((a for a in app.address_history if a.id == entry_id), None)
        if not entry:
            return f"Address entry with ID {entry_id} not found in this application."
        await entry.delete(db)
        return f"Address entry {entry_id} deleted successfully."
    except Exception as e:
        logger.error("delete_address_history_failed", error=str(e), entry_id=entry_id)
        return f"Error deleting address entry: {str(e)}"


async def delete_violation(ctx: RunContext[ApplicationDeps], entry_id: int) -> str:
    """Delete a violation entry by its ID."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((v for v in app.violations if v.id == entry_id), None)
        if not entry:
            return f"Violation entry with ID {entry_id} not found in this application."
        await entry.delete(db)
        return f"Violation entry {entry_id} deleted successfully."
    except Exception as e:
        logger.error("delete_violation_failed", error=str(e), entry_id=entry_id)
        return f"Error deleting violation entry: {str(e)}"


async def delete_accident(ctx: RunContext[ApplicationDeps], entry_id: int) -> str:
    """Delete an accident entry by its ID."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((a for a in app.accidents if a.id == entry_id), None)
        if not entry:
            return f"Accident entry with ID {entry_id} not found in this application."
        await entry.delete(db)
        return f"Accident entry {entry_id} deleted successfully."
    except Exception as e:
        logger.error("delete_accident_failed", error=str(e), entry_id=entry_id)
        return f"Error deleting accident entry: {str(e)}"


async def delete_unemployment_period(
    ctx: RunContext[ApplicationDeps], entry_id: int
) -> str:
    """Delete an unemployment period entry by its ID."""
    try:
        app = ctx.deps.driver_application
        db = ctx.deps.db
        entry = next((u for u in app.unemployment_periods if u.id == entry_id), None)
        if not entry:
            return f"Unemployment period entry with ID {entry_id} not found in this application."
        await entry.delete(db)
        return f"Unemployment period entry {entry_id} deleted successfully."
    except Exception as e:
        logger.error(
            "delete_unemployment_period_failed", error=str(e), entry_id=entry_id
        )
        return f"Error deleting unemployment period entry: {str(e)}"
