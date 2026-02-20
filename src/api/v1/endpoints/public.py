from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from sqlmodel import func, select

from src.api.deps import AsyncSessionDep
from src.db.models.application import (
    ApplicationSection,
    ApplicationSectionId,
    ApplicationSectionStatus,
    ApplicationSignature,
)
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
from src.schemas.application import (
    ApplicationSectionUpdate,
    ApplicationSignatureCreate,
)
from src.schemas.esign import EsignSignatureCreate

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

    if driver.lifecycle_stage in {LifecycleStage.terminated, LifecycleStage.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    if (
        driver.application_status == ApplicationStatus.submitted
        or driver.application_status == ApplicationStatus.approved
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
        section.status = (
            section_in.status
            if section_in.status
            else ApplicationSectionStatus.incomplete
        )

    await section.save(db)

    # Recalculate progress (simplified)
    completed = await db.execute(
        select(func.count()).where(
            ApplicationSection.driver_id == driver.id,
            ApplicationSection.status == ApplicationSectionStatus.complete,
        )
    )
    total = len(ApplicationSectionId)  # 6 sections
    driver.application_progress = int((completed.scalar() / total) * 100)

    driver.application_status = ApplicationStatus.in_progress
    await driver.save(db)

    return {"status": "success"}


@router.post("/apply/{token}/sign")
async def sign_application(
    request: Request,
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
        ip_address=request.client.host,  # real IP from FastAPI Request
    )
    await signature.save(db)

    # Mark as completed
    driver.application_status = ApplicationStatus.submitted
    driver.application_progress = 100
    await driver.save(db)

    # TODO: Trigger PDF generation task
    # TODO: skip pdf generation, we need to generate it when it's requested (like button "Export as PDF")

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

    return {
        "agreement_title": template.name,
        "s3_key": template.s3_key,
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
