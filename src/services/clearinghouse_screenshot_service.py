"""Shared helper for uploading Clearinghouse screenshots to S3."""

from __future__ import annotations

from datetime import UTC, datetime

import structlog
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import LifecycleStage

logger = structlog.get_logger(__name__)

# Lifecycle stages that are still in the candidate/hiring pipeline.
# Documents for these drivers use entity_type="candidate" so they
# appear on the candidate documents tab in the frontend.
_CANDIDATE_STAGES = {
    LifecycleStage.lead,
    LifecycleStage.screening,
    LifecycleStage.background_check,
    LifecycleStage.offer,
    LifecycleStage.onboarding,
}


async def upload_clearinghouse_screenshot(
    db,
    driver,
    screenshot_bytes: bytes,
    uploaded_by_id: str | None,
    document_type: str = "clearinghouse_result",
) -> str:
    """Upload a Clearinghouse screenshot to S3 and record as a document.

    Returns the S3 key so the caller can persist it on the driver record.
    """
    from fleetmule_core.integrations.s3 import get_s3_service

    now = datetime.now(UTC)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    filename = f"{document_type}_{timestamp}.png"
    s3_key = f"clients/{driver.client_id}/drivers/{driver.id}/clearinghouse/{filename}"
    get_s3_service().upload_file(screenshot_bytes, s3_key, "image/png")
    logger.info(
        "clearinghouse_screenshot_uploaded",
        s3_key=s3_key,
        driver_id=driver.id,
        document_type=document_type,
        size_bytes=len(screenshot_bytes),
    )

    # Use "candidate" entity_type for drivers still in the hiring pipeline
    # so the document appears on the frontend candidate documents tab.
    entity_type = (
        EntityType.candidate
        if getattr(driver, "lifecycle_stage", None) in _CANDIDATE_STAGES
        else EntityType.driver
    )

    doc = EntityDocument(
        client_id=driver.client_id,
        entity_type=entity_type,
        entity_id=driver.id,
        document_type=document_type,
        status=DocumentStatus.valid,
        reviewed_at=now,
        reviewed_by_id=uploaded_by_id,
    )
    await doc.save(db)

    await EntityDocumentFile(
        document_id=doc.id,
        s3_key=s3_key,
        filename=filename,
        mime_type="image/png",
        size_bytes=len(screenshot_bytes),
        is_primary=True,
        uploaded_at=now,
        uploaded_by_id=uploaded_by_id,
    ).save(db)

    logger.info(
        "clearinghouse_document_created",
        document_id=doc.id,
        driver_id=driver.id,
        document_type=document_type,
    )

    return s3_key
