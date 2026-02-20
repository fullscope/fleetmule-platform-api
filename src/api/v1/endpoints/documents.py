from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    require_permission,
)
from src.db.models.document import EntityDocument
from src.db.models.client import Client, UserClientMembership
from src.db.models.rbac import PERMISSIONS
from src.schemas.document import (
    EntityDocumentRead,
    EntityDocumentCreate,
    PresignedUrlRequest,
)

router = APIRouter()


@router.get("/", response_model=list[EntityDocumentRead])
async def list_documents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    entity_type: Optional[str] = None,
    entity_id: Optional[int] = None,
) -> Any:
    """List documents for a specific entity or all client documents."""
    stmt = select(EntityDocument).where(EntityDocument.client_id == client.id)

    if entity_type:
        stmt = stmt.where(EntityDocument.entity_type == entity_type)
    if entity_id:
        stmt = stmt.where(EntityDocument.entity_id == entity_id)

    result = await db.execute(stmt)
    return result.scalars().all()


@router.post(
    "/presign",
    response_model=dict,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_permission(PERMISSIONS.DOCUMENTS_UPLOAD))],
)
async def generate_presigned_url(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    request: PresignedUrlRequest,
    client: ClientDep,
) -> Any:
    """Generate a presigned S3 URL for upload."""

    # TODO: Implement presigned URL generation via S3 service
    # s3_key = f"clients/{client_id}/{request.entity_type}/{request.entity_id}/{request.filename}"
    # url = s3_service.generate_presigned_url(key=s3_key)
    # return {"upload_url": url, "key": s3_key}

    return {"upload_url": "https://fake-s3-url.com", "key": "fake-key"}


@router.post(
    "/",
    response_model=EntityDocumentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.DOCUMENTS_UPLOAD))],
)
async def create_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document_in: EntityDocumentCreate,
    client: ClientDep,
) -> Any:
    """Record a document upload in the database."""
    # Create document record
    document = EntityDocument(client_id=client.id, **document_in.model_dump())
    await document.save(db)

    # Trigger OCR (async)
    # ocr_service.process_document.delay(document.id)

    return document


@router.get("/{document_id}", response_model=EntityDocumentRead)
async def get_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document_id: int,
    client: ClientDep,
) -> Any:
    """Get document details."""
    document = await EntityDocument.find(db, document_id)
    if document is None or document.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return document
