from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import UUID

import httpx
import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload
from sqlmodel import select
from starlette.responses import StreamingResponse

from src.api.deps import AsyncSessionDep
from src.db.models.application import ApplicationSignature
from src.db.models.candidate import CandidateActivity
from src.db.models.client import Activity, AlertSeverity
from src.db.models.driver import ApplicationStatus, Driver, LifecycleStage
from src.db.models.esign import (
    EsignAgreement,
    EsignAgreementStatus,
    EsignArtifact,
    EsignArtifactType,
    EsignEvent,
    EsignEventType,
    EsignSigner,
    EsignSignerStatus,
    EsignTemplate,
)
from src.schemas.application import ApplicationSignatureCreate
from src.schemas.driver_application import (
    AccidentCreate,
    AddressHistoryCreate,
    ConsentSubmission,
    DriverApplicationUpdate,
    DrivingExperienceCreate,
    EmploymentHistoryCreate,
    UnemploymentPeriodCreate,
    ViolationCreate,
)
from src.schemas.esign import EsignSignatureCreate

router = APIRouter()
logger = structlog.get_logger()


class ConsentType(str, Enum):
    fcra = "fcra"
    psp = "psp"
    clearinghouse = "clearinghouse"
    drug_alcohol = "drug_alcohol"
    mvr_release = "mvr_release"
    license_compliance = "license_compliance"
    other_compensated_work = "other_compensated_work"
    investigation_release = "investigation_release"
    drug_alcohol_policy_receipt = "drug_alcohol_policy_receipt"
    all = "all"


@router.get("/apply/{token}")
async def get_application(
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Validate token and return application info.

    This validates the token exists and the driver is in a valid state.
    It does NOT gate on application_link_last_sent_at, so that consents
    and application pages can independently decide access.
    """
    result = await db.execute(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    # Only block if driver is truly invalid
    if driver.lifecycle_stage in {LifecycleStage.terminated, LifecycleStage.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    # Gate: candidate can only access if at least one link was sent
    if (
        driver.application_link_last_sent_at is None
        and driver.application_consent_last_sent_at is None
    ):
        raise HTTPException(status_code=404, detail="Application not found")

    app = await driver.get_application(db)
    _, _, missing_fields = app.get_progress()

    return {
        "id": driver.id,
        "driver_id": driver.id,
        "driver_name": f"{driver.first_name} {driver.last_name}",
        "client_name": driver.client.name,
        "token": driver.application_token,
        "status": driver.application_status,
        "progress_percentage": driver.application_progress,
        "application_progress": driver.application_progress,
        "missing_fields": missing_fields,
        "application_link_sent": driver.application_link_last_sent_at is not None,
        "consent_link_sent": driver.application_consent_last_sent_at is not None,
    }


async def _get_driver_by_token(db: AsyncSessionDep, token: str) -> Driver:
    """Lookup driver by application token with basic validation."""
    result = await db.execute(select(Driver).where(Driver.application_token == token))
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    if driver.lifecycle_stage in {LifecycleStage.terminated, LifecycleStage.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    return driver


async def _get_app_by_token(db: AsyncSessionDep, token):
    driver = await _get_driver_by_token(db, token)

    if driver.application_status in {
        ApplicationStatus.submitted,
        ApplicationStatus.approved,
    }:
        raise HTTPException(status_code=400, detail="Application already submitted")

    if driver.application_status in {None, ApplicationStatus.not_started}:
        driver.application_status = ApplicationStatus.in_progress
        await driver.save(db)

    app = await driver.get_application(db)

    if not app:
        raise HTTPException(status_code=404, detail="Driver application data not found")

    return driver, app


def _build_app_response(driver, app):
    progress, _, missing_fields = app.get_progress()
    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    if app.ssn_decrypted:
        res["ssn"] = app.ssn_decrypted
    res["application_progress"] = progress
    res["missing_fields"] = missing_fields
    # Only send the last 5 messages, and strip internal pydantic_ai data
    res["messages_history"] = [
        {"role": m["role"], "content": m["content"], "timestamp": m.get("timestamp")}
        for m in (app.messages_history or [])[-5:]
    ]
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    res["driving_experience"] = [x.model_dump() for x in app.driving_experience]
    return res


@router.get("/apply/{token}/consents")
async def get_consent_info(
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Validate token for consent pages.

    This only requires application_consent_last_sent_at to be set.
    It does NOT require application_link_last_sent_at, allowing recruiters
    to send consent links independently from application links.
    """
    result = await db.execute(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.scalar_one_or_none()

    if not driver or driver.application_consent_last_sent_at is None:
        raise HTTPException(status_code=404, detail="Consent link not found")

    if driver.lifecycle_stage in {LifecycleStage.terminated, LifecycleStage.inactive}:
        raise HTTPException(status_code=410, detail="Consent link expired")

    return {
        "id": driver.id,
        "driver_id": driver.id,
        "driver_name": f"{driver.first_name} {driver.last_name}",
        "client_name": driver.client.name,
        "token": driver.application_token,
        "consent_link_sent": True,
    }


@router.get("/apply/{token}/consents/values")
async def get_consent_values(
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Return the current consent field values for a driver's application.

    Uses the same token validation as get_consent_info — requires
    application_consent_last_sent_at to be set but does NOT check
    application status, so it works even before the app has been submitted.
    """
    result = await db.execute(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.scalar_one_or_none()

    if not driver or driver.application_consent_last_sent_at is None:
        raise HTTPException(status_code=404, detail="Consent link not found")

    if driver.lifecycle_stage in {LifecycleStage.terminated, LifecycleStage.inactive}:
        raise HTTPException(status_code=410, detail="Consent link expired")

    app = await driver.get_application(db)

    if not app:
        return {
            "fcra_consent": None,
            "psp_consent": None,
            "drug_alcohol_consent": None,
            "clearinghouse_consent": None,
            "electronic_signature_consent": None,
            "mvr_release_consent": None,
            "license_compliance_consent": None,
            "other_compensated_work_consent": None,
            "investigation_release_consent": None,
            "drug_alcohol_policy_receipt": None,
            "signature_name": None,
            "email": None,
        }

    return {
        "fcra_consent": app.fcra_consent,
        "psp_consent": app.psp_consent,
        "drug_alcohol_consent": app.drug_alcohol_consent,
        "clearinghouse_consent": app.clearinghouse_consent,
        "electronic_signature_consent": app.electronic_signature_consent,
        "mvr_release_consent": app.mvr_release_consent,
        "license_compliance_consent": app.license_compliance_consent,
        "other_compensated_work_consent": app.other_compensated_work_consent,
        "investigation_release_consent": app.investigation_release_consent,
        "drug_alcohol_policy_receipt": app.drug_alcohol_policy_receipt,
        "signature_name": app.signature_name,
        "email": app.email,
    }


@router.patch("/apply/{token}/consents")
async def patch_consents(
    db: AsyncSessionDep,
    token: str,
    body: ConsentSubmission,
    background_tasks: BackgroundTasks,
) -> Any:
    """Update consent fields for a driver application."""
    result = await db.execute(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.scalar_one_or_none()

    if not driver or driver.application_consent_last_sent_at is None:
        raise HTTPException(status_code=404, detail="Consent link not found")

    if driver.lifecycle_stage in {LifecycleStage.terminated, LifecycleStage.inactive}:
        raise HTTPException(status_code=410, detail="Consent link expired")

    app = await driver.get_application(db)

    if not app:
        raise HTTPException(status_code=404, detail="Driver application data not found")

    CONSENT_FIELDS = {
        "fcra_consent",
        "psp_consent",
        "drug_alcohol_consent",
        "clearinghouse_consent",
        "electronic_signature_consent",
        "mvr_release_consent",
        "license_compliance_consent",
        "other_compensated_work_consent",
        "investigation_release_consent",
        "drug_alcohol_policy_receipt",
    }

    data = body.model_dump(exclude_unset=True, exclude={"send_copy_email"})
    for field, value in data.items():
        if field in CONSENT_FIELDS and getattr(app, field) is True and value is False:
            continue  # irrevocable: True cannot go back to False
        setattr(app, field, value)

    await app.save(db)

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    # Send consent confirmation email with PDF in background
    async def _send_consent_email() -> None:
        try:
            app_email = body.send_copy_email
            if not app_email:
                return
            from src.services.email_service import get_email_service
            from src.services.pdf_service import pdf_service

            try:
                await db.refresh(driver, ["client"])
                client_name = driver.client.name if driver.client else "your carrier"
            except Exception:
                client_name = "your carrier"
            driver_name = f"{driver.first_name} {driver.last_name}"
            signed_date = datetime.now(UTC).strftime("%Y-%m-%d")
            pdf_bytes = pdf_service.generate_all_consents_pdf(
                driver_name=driver_name,
                signature_name=app.signature_name or driver_name,
                signature_data=app.signature_data,
                signed_date=signed_date,
                ssn=app.ssn_decrypted,
                license_number=driver.license_number,
                license_state=driver.license_state,
                company_name=client_name,
                license_expiration=(
                    app.license_expiration.strftime("%Y-%m-%d")
                    if app.license_expiration
                    else None
                ),
            )
            get_email_service().send_consents_confirmation(
                driver, client_name, pdf_bytes, to_email=app_email
            )
        except Exception:
            logger.exception("consent_email_failed", driver_id=driver.id)

    background_tasks.add_task(_send_consent_email)

    return {
        "fcra_consent": app.fcra_consent,
        "psp_consent": app.psp_consent,
        "drug_alcohol_consent": app.drug_alcohol_consent,
        "clearinghouse_consent": app.clearinghouse_consent,
        "electronic_signature_consent": app.electronic_signature_consent,
        "mvr_release_consent": app.mvr_release_consent,
        "license_compliance_consent": app.license_compliance_consent,
        "other_compensated_work_consent": app.other_compensated_work_consent,
        "investigation_release_consent": app.investigation_release_consent,
        "drug_alcohol_policy_receipt": app.drug_alcohol_policy_receipt,
        "signature_name": app.signature_name,
    }


@router.patch("/apply/{token}/application")
async def patch_application(
    db: AsyncSessionDep,
    token: str,
    body: DriverApplicationUpdate,
) -> Any:
    """Update driver application fields."""
    driver, app = await _get_app_by_token(db, token)

    CONSENT_FIELDS = {
        "promotional_communications_consent",
        "fcra_consent",
        "psp_consent",
        "drug_alcohol_consent",
        "electronic_signature_consent",
        "clearinghouse_consent",
        "mvr_release_consent",
        "license_compliance_consent",
        "other_compensated_work_consent",
        "investigation_release_consent",
        "drug_alcohol_policy_receipt",
    }

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        # Consents are irrevocable — once True, they cannot be set back to False
        if field in CONSENT_FIELDS and getattr(app, field) is True and value is False:
            continue
        if field == "ssn":
            app.ssn_decrypted = value
        else:
            setattr(app, field, value)

    await app.save(db)

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


# --- Employment History CRUD ---


@router.post("/apply/{token}/application/employment")
async def add_employment(
    db: AsyncSessionDep,
    token: str,
    body: EmploymentHistoryCreate,
) -> Any:
    from src.db.models.driver_application import EmploymentHistory

    driver, app = await _get_app_by_token(db, token)
    entry = EmploymentHistory(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["employment_history"])

    # Recalculate and persist progress
    # TODO: repetition
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/employment/{entry_id}")
async def update_employment(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: EmploymentHistoryCreate,
) -> Any:
    from src.db.models.driver_application import EmploymentHistory

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(EmploymentHistory).where(
            EmploymentHistory.id == entry_id,
            EmploymentHistory.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["employment_history"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/employment/{entry_id}")
async def delete_employment(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    from src.db.models.driver_application import EmploymentHistory

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(EmploymentHistory).where(
            EmploymentHistory.id == entry_id,
            EmploymentHistory.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["employment_history"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


# --- Violations CRUD ---


@router.post("/apply/{token}/application/violations")
async def add_violation(
    db: AsyncSessionDep,
    token: str,
    body: ViolationCreate,
) -> Any:
    from src.db.models.driver_application import Violation

    driver, app = await _get_app_by_token(db, token)
    entry = Violation(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["violations"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/violations/{entry_id}")
async def update_violation(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: ViolationCreate,
) -> Any:
    from src.db.models.driver_application import Violation

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(Violation).where(
            Violation.id == entry_id,
            Violation.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["violations"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/violations/{entry_id}")
async def delete_violation(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    from src.db.models.driver_application import Violation

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(Violation).where(
            Violation.id == entry_id,
            Violation.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["violations"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


# --- Accidents CRUD ---


@router.post("/apply/{token}/application/accidents")
async def add_accident(
    db: AsyncSessionDep,
    token: str,
    body: AccidentCreate,
) -> Any:
    from src.db.models.driver_application import Accident

    driver, app = await _get_app_by_token(db, token)
    entry = Accident(driver_application_id=app.id, **body.model_dump(exclude_none=True))
    await entry.save(db)
    await db.refresh(app, ["accidents"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/accidents/{entry_id}")
async def update_accident(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: AccidentCreate,
) -> Any:
    from src.db.models.driver_application import Accident

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(Accident).where(
            Accident.id == entry_id,
            Accident.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["accidents"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/accidents/{entry_id}")
async def delete_accident(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    from src.db.models.driver_application import Accident

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(Accident).where(
            Accident.id == entry_id,
            Accident.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["accidents"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


# --- Address History CRUD ---


@router.post("/apply/{token}/application/address-history")
async def add_address_history(
    db: AsyncSessionDep,
    token: str,
    body: AddressHistoryCreate,
) -> Any:
    from src.db.models.driver_application import AddressHistory

    driver, app = await _get_app_by_token(db, token)
    entry = AddressHistory(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["address_history"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/address-history/{entry_id}")
async def update_address_history(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: AddressHistoryCreate,
) -> Any:
    from src.db.models.driver_application import AddressHistory

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(AddressHistory).where(
            AddressHistory.id == entry_id,
            AddressHistory.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["address_history"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/address-history/{entry_id}")
async def delete_address_history(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    from src.db.models.driver_application import AddressHistory

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(AddressHistory).where(
            AddressHistory.id == entry_id,
            AddressHistory.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["address_history"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


# --- Unemployment Periods CRUD ---


@router.post("/apply/{token}/application/unemployment")
async def add_unemployment(
    db: AsyncSessionDep,
    token: str,
    body: UnemploymentPeriodCreate,
) -> Any:
    from src.db.models.driver_application import UnemploymentPeriod

    driver, app = await _get_app_by_token(db, token)
    entry = UnemploymentPeriod(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["unemployment_periods"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/unemployment/{entry_id}")
async def update_unemployment(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: UnemploymentPeriodCreate,
) -> Any:
    from src.db.models.driver_application import UnemploymentPeriod

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(UnemploymentPeriod).where(
            UnemploymentPeriod.id == entry_id,
            UnemploymentPeriod.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["unemployment_periods"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/unemployment/{entry_id}")
async def delete_unemployment(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    from src.db.models.driver_application import UnemploymentPeriod

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(UnemploymentPeriod).where(
            UnemploymentPeriod.id == entry_id,
            UnemploymentPeriod.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["unemployment_periods"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


# --- Driving Experience CRUD ---


@router.post("/apply/{token}/application/driving-experience")
async def add_driving_experience(
    db: AsyncSessionDep,
    token: str,
    body: DrivingExperienceCreate,
) -> Any:
    from src.db.models.driver_application import DrivingExperience

    driver, app = await _get_app_by_token(db, token)
    entry = DrivingExperience(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["driving_experience"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/driving-experience/{entry_id}")
async def update_driving_experience(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: DrivingExperienceCreate,
) -> Any:
    from src.db.models.driver_application import DrivingExperience

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(DrivingExperience).where(
            DrivingExperience.id == entry_id,
            DrivingExperience.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["driving_experience"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/driving-experience/{entry_id}")
async def delete_driving_experience(
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    from src.db.models.driver_application import DrivingExperience

    driver, app = await _get_app_by_token(db, token)
    result = await db.execute(
        select(DrivingExperience).where(
            DrivingExperience.id == entry_id,
            DrivingExperience.driver_application_id == app.id,
        )
    )
    entry = result.scalar_one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["driving_experience"])

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)

    return _build_app_response(driver, app)


@router.get("/apply/{token}/application")
async def get_driver_application(
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Get full driver application by token."""
    driver, app = await _get_app_by_token(db, token)
    return _build_app_response(driver, app)


@router.post("/apply/{token}/sign")
async def sign_application(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    signature_in: ApplicationSignatureCreate,
    background_tasks: BackgroundTasks,
) -> Any:
    """Submit final signature."""
    driver, app_obj = await _get_app_by_token(db, token)

    progress, _, missing_fields = app_obj.get_progress()
    if progress < 100:
        missing_fields_str = ", ".join(missing_fields)
        raise HTTPException(
            status_code=422,
            detail=f"Application incomplete. Missing fields: {missing_fields_str}",
        )

    # Save signature (old behavior)
    signature = ApplicationSignature(
        driver_id=driver.id,
        **signature_in.model_dump(),
        ip_address=request.client.host,  # real IP from FastAPI Request
    )
    await signature.save(db)

    # Save logic to DriverApplication
    app_obj.signature_name = signature_in.signer_name
    app_obj.signature_data = signature_in.signature_data
    app_obj.submitted_at = datetime.now(UTC)
    app_obj.submission_ip = request.client.host
    await app_obj.save(db)

    # Mark as completed
    driver.application_status = ApplicationStatus.submitted
    # driver.application_progress = 100
    await driver.save(db)

    # Log Candidate Activity
    candidate_activity = CandidateActivity(
        driver_id=driver.id,
        type="application_submitted",
        description=f"Driver application submitted by <b>{signature_in.signer_name}</b>",
        metadata_={
            "signer_name": signature_in.signer_name,
            "ip_address": request.client.host,
        },
    )
    await candidate_activity.save(db)

    # Log Client-wide Activity
    client_activity = Activity(
        client_id=driver.client_id,
        text=f"Driver application submitted: {driver.first_name} {driver.last_name}",
        type="driver_application_submitted",
        category="hiring",
        severity=AlertSeverity.info,
        entity_type="driver",
        entity_id=driver.id,
        entity_name=f"{driver.first_name} {driver.last_name}",
        metadata_={
            "signer_name": signature_in.signer_name,
            "ip_address": request.client.host,
        },
    )
    await client_activity.save(db)

    # In-app notifications for client users
    from src.services.notification_service import notify_application_completed

    await notify_application_completed(
        client_id=driver.client_id,
        candidate_id=driver.id,
        candidate_name=f"{driver.first_name} {driver.last_name}",
        db=db,
    )

    # TODO: skip pdf generation, we need to generate it when it's requested (like button "Export as PDF")

    # Telegram notification (fire-and-forget)
    async def _send_telegram_notification() -> None:
        try:
            from src.settings.settings import get_settings

            _settings = get_settings()
            bot_token = _settings.TELEGRAM_BOT_TOKEN
            chat_id = _settings.TELEGRAM_HIRING_CHAT_ID
            if not bot_token or not chat_id:
                return

            # Resolve client name
            client_name = "Unknown"
            try:
                await db.refresh(driver, ["client"])
                if driver.client:
                    client_name = driver.client.name
            except Exception:
                pass

            text = (
                f"🚛 New Application Submitted!\n"
                f"Driver: {driver.first_name} {driver.last_name}\n"
                f"Client: {client_name}\n"
                f"Phone: {driver.phone or 'N/A'}\n"
                f"Email: {driver.email or 'N/A'}"
            )

            async with httpx.AsyncClient() as client_http:
                await client_http.post(
                    f"https://api.telegram.org/bot{bot_token}/sendMessage",
                    json={"chat_id": chat_id, "text": text},
                )
        except Exception:
            pass  # failure must not affect the response

    background_tasks.add_task(_send_telegram_notification)

    # Send application confirmation email with PDF in background
    async def _send_application_email() -> None:
        try:
            app_email = signature_in.send_copy_email
            if not app_email:
                return
            from src.services.email_service import get_email_service
            from src.services.pdf_service import pdf_service

            try:
                await db.refresh(driver, ["client"])
                client_name = driver.client.name if driver.client else "your carrier"
            except Exception:
                client_name = "your carrier"
            driver_name = f"{driver.first_name} {driver.last_name}"

            # Build app_data dict (same pattern as export-pdf endpoint)
            await db.refresh(app_obj, ["driving_experience"])
            res = app_obj.model_dump(exclude={"ssn_encrypted", "messages_history"})
            res["client_name"] = client_name
            if driver.client:
                res["client_address"] = driver.client.address
                res["client_phone"] = None
                res["client_email"] = None
            if app_obj.ssn_decrypted:
                res["ssn"] = app_obj.ssn_decrypted
            res["employment_history"] = [
                x.model_dump() for x in app_obj.employment_history
            ]
            res["address_history"] = [x.model_dump() for x in app_obj.address_history]
            res["violations"] = [x.model_dump() for x in app_obj.violations]
            res["accidents"] = [x.model_dump() for x in app_obj.accidents]
            res["unemployment_periods"] = [
                x.model_dump() for x in app_obj.unemployment_periods
            ]
            res["driving_experience"] = [
                x.model_dump() for x in app_obj.driving_experience
            ]

            pdf_bytes = pdf_service.generate_application_pdf(
                app_data=res, driver_name=driver_name
            )
            get_email_service().send_application_confirmation(
                driver, client_name, pdf_bytes, to_email=app_email
            )
        except Exception:
            logger.exception("application_email_failed", driver_id=driver.id)

    background_tasks.add_task(_send_application_email)

    return {"status": "success"}


@router.get("/sign/{agreement_uuid}/{signer_token}")
async def get_esign_document(
    db: AsyncSessionDep,
    agreement_uuid: UUID,
    signer_token: UUID,
) -> Any:
    """Get agreement info for signing."""
    # 1. Fetch Agreement
    result = await db.execute(
        select(EsignAgreement).where(EsignAgreement.uuid == agreement_uuid)
    )
    agreement = result.scalar_one_or_none()
    if not agreement:
        raise HTTPException(status_code=404, detail="Agreement not found")

    if agreement.status == EsignAgreementStatus.voided:
        raise HTTPException(status_code=400, detail="Agreement is voided")

    # 2. Fetch Signer
    result = await db.execute(
        select(EsignSigner).where(
            EsignSigner.agreement_id == agreement.id,
            EsignSigner.token == signer_token,
        )
    )
    signer = result.scalar_one_or_none()
    if not signer:
        raise HTTPException(status_code=404, detail="Signer not found")

    if signer.status == EsignSignerStatus.signed:
        raise HTTPException(status_code=400, detail="Already signed")

    # 3. Fetch Template
    template = await EsignTemplate.find(db, agreement.template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")

    # Record Viewed Event on first view
    if (
        signer.status == EsignSignerStatus.pending
        or signer.status == EsignSignerStatus.sent
    ):
        signer.status = EsignSignerStatus.viewed
        await signer.save(db)

        event = EsignEvent(
            agreement_id=agreement.id,
            type=EsignEventType.viewed,
            description=f"Document viewed by {signer.name}",
        )
        await event.save(db)

    from src.services.s3_service import get_s3_service

    s3_service = get_s3_service()
    download_url = None
    if template.s3_key and s3_service.object_exists(template.s3_key):
        download_url = s3_service.get_presigned_download_url(
            object_name=template.s3_key,
            expiration=3600,
            filename=f"{template.name}.pdf",
        )

    return {
        "agreement_title": template.name,
        "download_url": download_url,
        "fields_definition": template.fields_definition,
        "signer_name": signer.name,
        "status": signer.status,
    }


@router.post("/sign/{agreement_uuid}/{signer_token}")
async def sign_esign_document(
    request: Request,
    db: AsyncSessionDep,
    agreement_uuid: UUID,
    signer_token: UUID,
    signature_in: EsignSignatureCreate,
) -> Any:
    """Submit signature."""
    # This endpoint will be implemented fully later. Wait for further instructions.

    # Imports inside function just to avoid circular dependencies for now
    from src.db.models.client import Client
    from src.services.email_service import get_email_service
    from src.services.pdf_service import pdf_service
    from src.services.s3_service import get_s3_service
    from src.settings.settings import get_settings

    settings = get_settings()
    email_service = get_email_service()
    s3_service = get_s3_service()

    # 1. Fetch Agreement
    result = await db.execute(
        select(EsignAgreement).where(EsignAgreement.uuid == agreement_uuid)
    )
    agreement = result.scalar_one_or_none()
    if not agreement:
        raise HTTPException(status_code=404, detail="Agreement not found")

    if agreement.status == EsignAgreementStatus.voided:
        raise HTTPException(status_code=400, detail="Agreement is voided")

    # 2. Fetch Signer
    result = await db.execute(
        select(EsignSigner).where(
            EsignSigner.agreement_id == agreement.id,
            EsignSigner.token == signer_token,
        )
    )
    signer = result.scalar_one_or_none()
    if not signer:
        raise HTTPException(status_code=404, detail="Signer not found")

    if signer.status == EsignSignerStatus.signed:
        raise HTTPException(status_code=400, detail="Already signed")

    if signature_in.signer_name != signer.name:
        raise HTTPException(status_code=400, detail="Signer name mismatch")

    # Validate turn - all lower order signers must be signed
    result = await db.execute(
        select(EsignSigner).where(
            EsignSigner.agreement_id == agreement.id,
            EsignSigner.order < signer.order,
            EsignSigner.status != EsignSignerStatus.signed,
        )
    )
    pending_lower_signers = result.scalars().all()
    if pending_lower_signers:
        raise HTTPException(status_code=400, detail="Not your turn to sign")

    # 3. Process Signature
    signer.status = EsignSignerStatus.signed
    signer.signed_at = datetime.now(UTC)
    signer.ip_address = request.client.host
    signer.signature_data = signature_in.signature_data
    await signer.save(db)

    # Record Signed Event
    event = EsignEvent(
        agreement_id=agreement.id,
        type=EsignEventType.signed,
        description=f"Document signed by {signer.name}",
        ip_address=request.client.host,
        user_agent=signature_in.user_agent,
    )
    await event.save(db)

    # 4. Check if all signers are done
    result = await db.execute(
        select(EsignSigner)
        .where(
            EsignSigner.agreement_id == agreement.id,
            EsignSigner.status != EsignSignerStatus.signed,
        )
        .order_by(EsignSigner.order)
    )
    remaining_signers = result.scalars().all()

    if not remaining_signers:
        # Everyone signed -> Generate PDF & Complete
        agreement.status = EsignAgreementStatus.completed
        agreement.completed_at = datetime.now(UTC)
        await agreement.save(db)

        # Get all signers and template info
        result = await db.execute(
            select(EsignSigner)
            .where(EsignSigner.agreement_id == agreement.id)
            .order_by(EsignSigner.order)
        )
        all_signers = result.scalars().all()

        template = await EsignTemplate.find(db, agreement.template_id)
        agreement_title = template.name if template else "Signed Document"

        client = await Client.find(db, agreement.client_id)
        client_name = client.name if client else "Fleetmule"

        pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title=agreement_title,
            client_name=client_name,
            signers=all_signers,
        )

        s3_key = f"esign/agreements/{agreement.uuid}/signed.pdf"
        s3_service.upload_file(
            file_content=pdf_bytes,
            object_name=s3_key,
            content_type="application/pdf",
        )

        artifact = EsignArtifact(
            agreement_id=agreement.id,
            type=EsignArtifactType.final_pdf,
            s3_key=s3_key,
            filename=f"{agreement_title.replace(' ', '_')}_signed.pdf",
            size_bytes=len(pdf_bytes),
        )
        await artifact.save(db)

    else:
        # More signers left -> Email the next one
        next_signer = remaining_signers[0]
        template = await EsignTemplate.find(db, agreement.template_id)
        agreement_title = template.name if template else "Document"
        signing_url = (
            f"{settings.FRONTEND_BASE_URL}/sign/{agreement.uuid}/{next_signer.token}"
        )
        email_service.send_esign_request(
            signer_name=next_signer.name,
            signer_email=next_signer.email,
            agreement_title=agreement_title,
            signing_url=signing_url,
        )

    return {"status": "success"}


@router.post("/process-media")
async def process_media_endpoint(
    file: UploadFile = File(...),
) -> Any:
    """Unified endpoint for processing documents and audio transcription."""
    from src.services.document_processor import process_document, transcribe_audio

    try:
        file_bytes = await file.read()

        # Sniff magic bytes for audio
        header = file_bytes[:12]
        is_audio_magic = False
        sniffed_mime = None

        if header.startswith(b"OggS"):
            is_audio_magic = True
            sniffed_mime = "audio/ogg"
        elif (
            header.startswith(b"ID3")
            or header.startswith(b"\xff\xfb")
            or header.startswith(b"\xff\xf3")
            or header.startswith(b"\xff\xf2")
        ):
            is_audio_magic = True
            sniffed_mime = "audio/mpeg"
        elif b"ftyp" in header[4:12]:
            is_audio_magic = True
            sniffed_mime = "audio/mp4"
        elif header.startswith(b"RIFF") and header[8:12] == b"WAVE":
            is_audio_magic = True
            sniffed_mime = "audio/wav"

        content_type = file.content_type or ""
        is_audio_mime = any(
            t in content_type.lower()
            for t in [
                "audio/ogg",
                "audio/mpeg",
                "audio/mp4",
                "audio/wav",
                "audio/x-wav",
            ]
        )

        is_audio = is_audio_mime or is_audio_magic

        if is_audio:
            # Use sniffed mime if available, else content_type, fallback to ogg
            audio_mime = sniffed_mime or (
                content_type if is_audio_mime else "audio/ogg"
            )
            transcript = await transcribe_audio(file_bytes, media_type=audio_mime)
            if transcript:
                return {
                    "extracted_text": f"[Voice Transcription]: {transcript}",
                    "media_type": "audio",
                    "document_type": "audio",
                }
            else:
                return {
                    "extracted_text": "",
                    "media_type": "audio",
                    "document_type": "audio",
                }

        # Handle as document
        result = await process_document(file_bytes)

        if isinstance(result, dict) and "error" in result:
            return {
                "extracted_text": "",
                "media_type": "document",
                "document_type": "unknown",
                "error": result.get("error", "Unknown error"),
            }

        extracted_data = {}
        document_type = "unknown"

        if hasattr(result, "model_dump"):
            extracted_data = result.model_dump(exclude_none=True)
            raw_doc_type = result.__class__.__name__.replace("Extracted", "").replace(
                "Data", ""
            )
            # Map to contracted values: CDL | Passport | unknown
            if raw_doc_type in ["CDL", "Passport"]:
                document_type = raw_doc_type
            else:
                document_type = "unknown"
        elif isinstance(result, dict):
            extracted_data = result

        extracted_text = ", ".join(
            [
                f"{k}: {v}"
                for k, v in extracted_data.items()
                if v is not None
                and k != "confidence_score"
                and str(k).find("confidence") == -1
            ]
        )

        return {
            "extracted_text": f"I have uploaded a document. Extracted data: {extracted_text}",
            "media_type": "document",
            "document_type": document_type,
        }

    except Exception as e:
        return {
            "extracted_text": "",
            "media_type": "unknown",
            "document_type": "unknown",
            "error": str(e),
        }


# --- Chat Agent & Telegram ---


class TelegramLinkRequest(BaseModel):
    telegram_chat_id: int
    telegram_username: str | None = None


@router.post("/apply/{token}/chat")
async def chat_with_agent(
    db: AsyncSessionDep,
    token: str,
    message: str = Form(...),
    channel: str = Form(default="web"),
    files: list[UploadFile] = File(default=[]),
) -> Any:
    """Chat with the Application Agent."""
    from src.services.agents.application_agent import application_agent
    from src.services.document_processor import process_document

    result = await db.execute(select(Driver).where(Driver.application_token == token))
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    if driver.lifecycle_stage in {LifecycleStage.terminated, LifecycleStage.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    if driver.application_status in {
        ApplicationStatus.submitted,
        ApplicationStatus.approved,
    }:
        raise HTTPException(status_code=400, detail="Application already submitted")

    if driver.application_status in {None, ApplicationStatus.not_started}:
        driver.application_status = ApplicationStatus.in_progress
        await driver.save(db)

    final_message = message
    display_message = message
    if files:
        for f in files:
            filename = f.filename or "document"
            file_bytes = await f.read()
            res = await process_document(file_bytes)

            extracted_data = {}
            if hasattr(res, "model_dump"):
                extracted_data = res.model_dump(exclude_none=True)
            elif isinstance(res, dict) and "error" not in res:
                extracted_data = res

            extracted_text = ", ".join(
                [
                    f"{k}: {v}"
                    for k, v in extracted_data.items()
                    if v is not None
                    and k != "confidence_score"
                    and str(k).find("confidence") == -1
                ]
            )
            final_message = (
                f"[Attached file: {filename}. Extracted data: {extracted_text}]\n"
                f"{final_message}"
            )
            if display_message.strip():
                display_message = f"{display_message}\n[Attached file: {filename}]"
            else:
                display_message = f"[Attached file: {filename}]"

    response_text, app = await application_agent.process_message(
        driver.id, final_message, db, display_message=display_message
    )

    # Convert to DriverApplicationRead equivalent
    return {
        "response": response_text,
        "application": _build_app_response(driver, app),
    }


@router.post("/apply/{token}/telegram/link")
async def link_telegram_account(
    db: AsyncSessionDep,
    token: str,
    body: TelegramLinkRequest,
) -> Any:
    """Link a Telegram chat to a driver application."""

    result = await db.execute(select(Driver).where(Driver.application_token == token))
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    app = await driver.get_application(db)

    app.telegram_chat_id = body.telegram_chat_id
    try:
        await app.save(db)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=409,
            detail="This Telegram account is already linked to another application",
        ) from None

    return {
        "driver_name": f"{driver.first_name} {driver.last_name}",
    }


@router.get("/telegram/session/{telegram_chat_id}")
async def get_telegram_session(
    db: AsyncSessionDep,
    telegram_chat_id: int,
) -> Any:
    """Lookup telegram application context."""
    from src.db.models.driver_application import DriverApplication

    result = await db.execute(
        select(DriverApplication)
        .where(DriverApplication.telegram_chat_id == telegram_chat_id)
        .limit(1)
    )
    app = result.scalar_one_or_none()

    if not app:
        raise HTTPException(status_code=404, detail="Application context not found")

    result = await db.execute(select(Driver).where(Driver.id == app.driver_id))
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Driver not found")

    return {
        "token": driver.application_token,
        "driver_name": f"{driver.first_name} {driver.last_name}",
    }


@router.get("/apply/{token}/consents/export-pdf")
async def export_public_consent_pdf(
    db: AsyncSessionDep,
    token: str,
    consent_type: ConsentType = Query(..., description="Consent form type to export"),
) -> StreamingResponse:
    """Download a signed consent PDF via application token.

    Only available after the specific consent has been signed.
    """
    from io import BytesIO

    from src.services.pdf_service import pdf_service

    result = await db.execute(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.scalar_one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    if driver.lifecycle_stage in {LifecycleStage.terminated, LifecycleStage.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    app = await driver.get_application(db)

    consent_field_map = {
        ConsentType.fcra: "fcra_consent",
        ConsentType.psp: "psp_consent",
        ConsentType.clearinghouse: "clearinghouse_consent",
        ConsentType.drug_alcohol: "drug_alcohol_consent",
        ConsentType.mvr_release: "mvr_release_consent",
        ConsentType.license_compliance: "license_compliance_consent",
        ConsentType.other_compensated_work: "other_compensated_work_consent",
        ConsentType.investigation_release: "investigation_release_consent",
        ConsentType.drug_alcohol_policy_receipt: "drug_alcohol_policy_receipt",
    }

    if consent_type != ConsentType.all:
        field = consent_field_map[consent_type]
        if not getattr(app, field):
            raise HTTPException(
                status_code=400,
                detail=f"Consent '{consent_type.value}' has not been signed yet.",
            )
    else:
        any_signed = any(getattr(app, f) for f in consent_field_map.values())
        if not any_signed:
            raise HTTPException(
                status_code=400,
                detail="No consents have been signed yet.",
            )

    driver_name = f"{driver.first_name} {driver.last_name}"
    signature_name = app.signature_name or driver_name
    signature_data = app.signature_data
    signed_date = (
        app.submitted_at.strftime("%Y-%m-%d")
        if app.submitted_at
        else datetime.now(UTC).strftime("%Y-%m-%d")
    )
    ssn = app.ssn_decrypted
    license_number = driver.license_number
    license_state = driver.license_state
    company_name = driver.client.name if driver.client else None
    license_expiration = (
        app.license_expiration.strftime("%Y-%m-%d") if app.license_expiration else None
    )

    if consent_type == ConsentType.fcra:
        pdf_bytes = pdf_service.generate_fcra_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
        )
        label = "fcra_consent"
    elif consent_type == ConsentType.psp:
        pdf_bytes = pdf_service.generate_psp_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            company_name=company_name,
        )
        label = "psp_consent"
    elif consent_type == ConsentType.clearinghouse:
        pdf_bytes = pdf_service.generate_clearinghouse_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            license_number=license_number,
            license_state=license_state,
        )
        label = "clearinghouse_consent"
    elif consent_type == ConsentType.drug_alcohol:
        pdf_bytes = pdf_service.generate_drug_alcohol_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
        )
        label = "drug_alcohol_consent"
    elif consent_type == ConsentType.mvr_release:
        pdf_bytes = pdf_service.generate_mvr_release_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            company_name=company_name,
            license_number=license_number,
            license_state=license_state,
        )
        label = "mvr_release_consent"
    elif consent_type == ConsentType.license_compliance:
        pdf_bytes = pdf_service.generate_license_compliance_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            license_number=license_number,
            license_state=license_state,
            license_expiration=license_expiration,
        )
        label = "license_compliance_consent"
    elif consent_type == ConsentType.other_compensated_work:
        pdf_bytes = pdf_service.generate_other_compensated_work_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "other_compensated_work_consent"
    elif consent_type == ConsentType.investigation_release:
        pdf_bytes = pdf_service.generate_investigation_release_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "investigation_release_consent"
    elif consent_type == ConsentType.drug_alcohol_policy_receipt:
        pdf_bytes = pdf_service.generate_drug_alcohol_policy_receipt_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "drug_alcohol_policy_receipt"
    else:  # all
        pdf_bytes = pdf_service.generate_all_consents_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
            license_number=license_number,
            license_state=license_state,
            company_name=company_name,
            license_expiration=license_expiration,
        )
        label = "all_consents"

    safe_name = driver_name.replace(" ", "_")
    filename = f"{safe_name}_{label}.pdf"

    return StreamingResponse(
        BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/apply/{token}/application/export-pdf")
async def export_public_application_pdf(
    db: AsyncSessionDep,
    token: str,
) -> StreamingResponse:
    """Download the submitted driver application as a PDF via application token.

    Only available after the application has been submitted.
    """
    from io import BytesIO

    from src.services.pdf_service import pdf_service

    driver = await _get_driver_by_token(db, token)

    app = await driver.get_application(db)
    await db.refresh(app, ["driving_experience"])

    if app.submitted_at is None:
        raise HTTPException(
            status_code=400,
            detail="Application has not been submitted yet.",
        )

    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["client_name"] = driver.client.name if driver.client else ""
    if driver.client:
        res["client_address"] = driver.client.address
        res["client_phone"] = None
        res["client_email"] = None
    res["ssn_decrypted"] = app.ssn_decrypted
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    res["driving_experience"] = [x.model_dump() for x in app.driving_experience]

    driver_name = f"{driver.first_name} {driver.last_name}"
    pdf_bytes = pdf_service.generate_application_pdf(
        app_data=res, driver_name=driver_name
    )

    safe_name = driver_name.replace(" ", "_")
    filename = f"{safe_name}_application.pdf"

    return StreamingResponse(
        BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
