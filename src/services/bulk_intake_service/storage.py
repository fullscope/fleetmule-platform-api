"""S3 upload and document record creation helpers."""

from typing import Any

from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from sqlalchemy.ext.asyncio import AsyncSession


def _upload_to_s3(
    raw_content: bytes,
    content_type: str,
    client_id: int,
    entity_type: str,
    entity_id: int | None,
    document_type: str,
    filename: str,
) -> str:
    id_segment = str(entity_id) if entity_id is not None else "unlinked"
    s3_key = (
        f"clients/{client_id}/{entity_type}/{id_segment}/{document_type}/{filename}"
    )
    s3_service = get_s3_service()
    s3_service.upload_file(raw_content, s3_key, content_type)
    return s3_key


async def _create_document_record(
    db: AsyncSession,
    client_id: int,
    entity_type: EntityType,
    entity_id: int | None,
    document_type: str,
    status: DocumentStatus,
    extracted_data: dict[str, Any],
    expiry_date: Any,
    filename: str,
    s3_key: str,
    content_type: str,
    size_bytes: int,
    user_id: int,
) -> int:
    """Create EntityDocument + EntityDocumentFile, return document id."""
    doc = EntityDocument(
        client_id=client_id,
        entity_type=entity_type,
        entity_id=entity_id,
        document_type=document_type,
        status=status,
        extracted_data=extracted_data,
        expiry_date=expiry_date,
        notes=f"Auto-extracted via bulk intake from {filename}",
    )
    db.add(doc)
    await db.flush()

    file_rec = EntityDocumentFile(
        document_id=doc.id,
        s3_key=s3_key,
        filename=filename,
        mime_type=content_type,
        size_bytes=size_bytes,
        is_primary=True,
        uploaded_by_id=str(user_id),
    )
    db.add(file_rec)
    await db.flush()

    return doc.id  # type: ignore[return-value]
