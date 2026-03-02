from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import selectinload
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
    EsignSignerRead,
    EsignTemplateCreate,
    EsignTemplateRead,
    EsignTemplateUpdate,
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


@router.patch(
    "/templates/{template_id}",
    response_model=EsignTemplateRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def update_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    template_in: EsignTemplateUpdate,
    client: ClientDep,
) -> Any:
    """Update an eSign template."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or template.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
        )
    for key, value in template_in.model_dump(exclude_unset=True).items():
        setattr(template, key, value)
    await template.save(db)
    return template


@router.get("/templates/{template_id}/download", response_model=DownloadUrlResponse)
async def download_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    client: ClientDep,
) -> Any:
    """Download template PDF via presigned URL."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or template.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
        )

    from src.services.s3_service import get_s3_service

    s3_service = get_s3_service()

    if not s3_service.object_exists(template.s3_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in storage",
        )

    url = s3_service.get_presigned_download_url(
        object_name=template.s3_key,
        expiration=3600,
        filename=f"{template.name}.pdf",
    )

    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for template",
        )

    return dict(url=url)


@router.delete(
    "/templates/{template_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def delete_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    client: ClientDep,
) -> Response:
    """Soft-delete (archive) a template."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or template.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
        )
    template.status = EsignStatus.archived
    await template.save(db)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/agreements", response_model=list[EsignAgreementRead])
async def list_agreements(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List eSign agreements for the client."""
    stmt = (
        select(EsignAgreement)
        .where(EsignAgreement.client_id == client.id)
        .options(
            selectinload(EsignAgreement.signers),
            selectinload(EsignAgreement.template),
        )
        .order_by(EsignAgreement.created_at.desc())
    )
    result = await db.execute(stmt)
    agreements = result.scalars().all()

    response = []
    for agreement in agreements:
        data = agreement.model_dump()
        data["template_name"] = agreement.template.name if agreement.template else None
        data["signers"] = [
            EsignSignerRead.model_validate(s).model_dump() for s in agreement.signers
        ]
        response.append(data)
    return response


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

    # Refresh to load signers and template relationships
    await db.refresh(agreement, attribute_names=["signers", "template"])
    data = agreement.model_dump()
    data["template_name"] = agreement.template.name if agreement.template else None
    data["signers"] = [
        EsignSignerRead.model_validate(s).model_dump() for s in agreement.signers
    ]
    return data


@router.get("/agreements/{agreement_id}", response_model=EsignAgreementRead)
async def get_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Get agreement details."""
    stmt = (
        select(EsignAgreement)
        .where(EsignAgreement.id == agreement_id)
        .options(
            selectinload(EsignAgreement.signers),
            selectinload(EsignAgreement.template),
        )
    )
    result = await db.execute(stmt)
    agreement = result.scalar_one_or_none()
    if agreement is None or agreement.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
        )
    data = agreement.model_dump()
    data["template_name"] = agreement.template.name if agreement.template else None
    data["signers"] = [
        EsignSignerRead.model_validate(s).model_dump() for s in agreement.signers
    ]
    return data


@router.post(
    "/agreements/{agreement_id}/void",
    response_model=EsignAgreementRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def void_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Void/cancel an agreement."""
    stmt = (
        select(EsignAgreement)
        .where(EsignAgreement.id == agreement_id)
        .options(
            selectinload(EsignAgreement.signers),
            selectinload(EsignAgreement.template),
        )
    )
    result = await db.execute(stmt)
    agreement = result.scalar_one_or_none()
    if agreement is None or agreement.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
        )

    if agreement.status in (
        EsignAgreementStatus.completed,
        EsignAgreementStatus.voided,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot void an agreement that is already {agreement.status.value}",
        )

    agreement.status = EsignAgreementStatus.voided
    await agreement.save(db)

    data = agreement.model_dump()
    data["template_name"] = agreement.template.name if agreement.template else None
    data["signers"] = [
        EsignSignerRead.model_validate(s).model_dump() for s in agreement.signers
    ]
    return data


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

    if not s3_service.object_exists(artifact.s3_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in storage",
        )

    url = s3_service.get_presigned_download_url(
        object_name=artifact.s3_key,
        expiration=3600,
        filename=artifact.filename or f"agreement-{agreement.uuid}.pdf",
    )

    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for document",
        )

    return dict(url=url)
