from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    require_permission,
)
from src.db.models.client import Client, UserClientMembership
from src.db.models.esign import EsignAgreement, EsignSigner, EsignTemplate
from src.db.models.rbac import PERMISSIONS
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
        EsignTemplate.status == "active",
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
    for signer_data in agreement_in.signers:
        signer = EsignSigner(agreement_id=agreement.id, **signer_data)
        await signer.save(db)

    # 3. Trigger email to first signer (TODO: Async task)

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
