from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import select
from sqlalchemy.orm import selectinload

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DocumentDep,
    require_permission,
)
from src.db.models.document import EntityDocument, EntityDocumentFile
from src.db.models.rbac import PERMISSIONS
from src.schemas.common import DownloadUrlResponse
from src.schemas.document import (
    EntityDocumentCreate,
    EntityDocumentFileCreate,
    EntityDocumentFileRead,
    EntityDocumentRead,
    PresignedUrlRequest,
    PresignedUrlResponse,
)
from src.services.s3_service import get_s3_service

router = APIRouter()


@router.get("/", response_model=list[EntityDocumentRead])
async def list_documents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    entity_type: str | None = None,
    entity_id: int | None = None,
) -> Any:
    """List documents for a specific entity or all client documents."""
    stmt = (
        select(EntityDocument)
        .where(EntityDocument.client_id == client.id)
        .options(selectinload(EntityDocument.files))
    )

    if entity_type:
        stmt = stmt.where(EntityDocument.entity_type == entity_type)
    if entity_id:
        stmt = stmt.where(EntityDocument.entity_id == entity_id)

    result = await db.execute(stmt)
    return result.scalars().all()


@router.post(
    "/presign",
    response_model=PresignedUrlResponse,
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
    s3_key = f"clients/{client.id}/{request.entity_type.value}/{request.entity_id}/{request.document_type}/{request.filename}"

    s3_service = get_s3_service()
    response = s3_service.generate_presigned_url(
        object_name=s3_key, content_type=request.content_type
    )

    if not response:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate presigned URL",
        )

    return {"upload_url": response["url"], "fields": response["fields"], "key": s3_key}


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
    document: DocumentDep,
) -> Any:
    """Get document details."""
    return document


@router.post(
    "/{document_id}/files",
    response_model=EntityDocumentFileRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.DOCUMENTS_UPLOAD))],
)
async def create_document_file(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    file_in: EntityDocumentFileCreate,
) -> Any:
    """Record a file uploaded to S3 for a document."""
    file_record = EntityDocumentFile(
        document_id=document.id,
        uploaded_by_id=str(current_user.id),
        **file_in.model_dump(),
    )
    await file_record.save(db)

    return file_record


@router.get(
    "/{document_id}/files/{file_id}/download",
    response_model=DownloadUrlResponse,
)
async def download_document_file(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    file_id: int,
) -> Any:
    """Get a presigned S3 download URL for the file."""
    file_record = await EntityDocumentFile.find(db, file_id)
    if file_record is None or file_record.document_id != document.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="File not found"
        )

    s3_service = get_s3_service()
    download_url = s3_service.get_presigned_download_url(file_record.s3_key)

    if not download_url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL",
        )

    return {"url": download_url}


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_permission(PERMISSIONS.DOCUMENTS_UPLOAD))],
)
async def delete_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
) -> None:
    """Hard delete the document record and its associated EntityDocumentFile rows."""
    await document.delete(db)
