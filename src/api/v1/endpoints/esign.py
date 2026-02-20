from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    require_permission,
)
from src.db.models.esign import (
    EsignAgreement,
    EsignAgreementStatus,
    EsignArtifactType,
    EsignSigner,
    EsignStatus,
    EsignTemplate,
)
from src.db.models.rbac import PERMISSIONS
from src.schemas.common import DownloadUrlResponse
from src.schemas.esign import (
    EsignAgreementCreate,
    EsignAgreementRead,
    EsignTemplateCreate,
    EsignTemplateRead,
)

router = APIRouter()


@router.get("/templates", response_model=list[EsignTemplateRead])
async def list_templates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List eSign templates."""
    stmt = select(EsignTemplate).where(
        EsignTemplate.client_id == client.id,
        EsignTemplate.status == EsignStatus.active,
    )
    result = await db.execute(stmt)
    return result.scalars().all()


@router.post(
    "/templates",
    response_model=EsignTemplateRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def create_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_in: EsignTemplateCreate,
    client: ClientDep,
) -> Any:
    """Create a new eSign template."""
    template = EsignTemplate(client_id=client.id, **template_in.model_dump())
    await template.save(db)
    return template


@router.post(
    "/agreements",
    response_model=EsignAgreementRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def create_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_in: EsignAgreementCreate,
    client: ClientDep,
) -> Any:
    """Create and send an agreement for signing."""
    # 1. Create Agreement
    agreement_data = agreement_in.model_dump(exclude={"signers"})
    agreement = EsignAgreement(client_id=client.id, **agreement_data)
    await agreement.save(db)

    # 2. Add Signers
    from src.services.email_service import get_email_service
    from src.settings.settings import get_settings

    settings = get_settings()
    email_service = get_email_service()

    first_signer = None

    for signer_data in sorted(agreement_in.signers, key=lambda x: x.get("order", 1)):
        signer = EsignSigner(agreement_id=agreement.id, **signer_data)
        await signer.save(db)
        if first_signer is None:
            first_signer = signer

    # 3. Trigger email to first signer (TODO: Async task)
    if first_signer:
        template = await EsignTemplate.find(db, agreement.template_id)
        agreement_title = template.name if template else "Document"
        signing_url = (
            f"{settings.FRONTEND_BASE_URL}/sign/{agreement.uuid}/{first_signer.token}"
        )
        email_service.send_esign_request(
            signer_name=first_signer.name,
            signer_email=first_signer.email,
            agreement_title=agreement_title,
            signing_url=signing_url,
        )

    return agreement


@router.get("/agreements/{agreement_id}", response_model=EsignAgreementRead)
async def get_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Get agreement details."""
    agreement = await EsignAgreement.find(db, agreement_id)
    if agreement is None or agreement.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
        )
    return agreement


@router.get("/agreements/{agreement_id}/download", response_model=DownloadUrlResponse)
async def download_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Download completed agreement PDF."""
    agreement = await EsignAgreement.find(db, agreement_id)
    if agreement is None or agreement.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
        )

    if agreement.status != EsignAgreementStatus.completed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Agreement not completed yet",
        )

    from src.db.models.esign import EsignArtifact

    result = await db.execute(
        select(EsignArtifact).where(
            EsignArtifact.agreement_id == agreement.id,
            EsignArtifact.type == EsignArtifactType.final_pdf,
        )
    )
    artifact = result.scalar_one_or_none()

    if not artifact:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found"
        )

    from src.services.s3_service import get_s3_service

    s3_service = get_s3_service()

    url = s3_service.get_presigned_download_url(
        object_name=artifact.s3_key, expiration=3600
    )

    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for document",
        )

    return DownloadUrlResponse(url=url)
