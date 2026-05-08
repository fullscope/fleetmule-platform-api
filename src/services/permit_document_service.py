"""Permit document service — uploads and attaches permit documents to vehicles."""

import structlog
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.document import (
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.permit import VehiclePermit
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger()


async def attach_permit_document(
    db: AsyncSession,
    permit: VehiclePermit,
    document_bytes: bytes,
    filename: str = "permit.pdf",
    content_type: str = "application/pdf",
) -> EntityDocument:
    """Upload permit document to S3, create EntityDocument + EntityDocumentFile, and link to permit."""
    s3_key = f"permits/{permit.client_id}/{permit.vehicle_id}/{permit.id}/{filename}"

    s3_service = get_s3_service()
    s3_service.upload_file(
        file_content=document_bytes,
        object_name=s3_key,
        content_type=content_type,
    )

    # Create EntityDocument
    doc = EntityDocument(
        client_id=permit.client_id,
        entity_type=EntityType.vehicle,
        entity_id=permit.vehicle_id,
        document_type=f"{permit.permit_type} Permit",
    )
    await doc.save(db)

    # Create EntityDocumentFile
    doc_file = EntityDocumentFile(
        document_id=doc.id,
        filename=filename,
        mime_type=content_type,
        size_bytes=len(document_bytes),
        s3_key=s3_key,
        is_primary=True,
    )
    await doc_file.save(db)

    # Link permit to document
    permit.document_id = doc.id
    await permit.save(db)

    logger.info(
        "permit_document_attached",
        permit_id=permit.id,
        document_id=doc.id,
        s3_key=s3_key,
    )
    return doc
