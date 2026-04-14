"""Carrier-level document handlers and fallback handlers for unrecognized types."""

from fleetmule_core.models.document import DocumentStatus, EntityType
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.document_processor import (
    extract_insurance_cert_data,
    extract_w9_data,
)

from .models import _GEMINI_SEMAPHORE, IntakeAction, IntakeFileResult
from .storage import _create_document_record, _upload_to_s3

# ──────────────────────────────────────────────
# Carrier-level handlers (no AI extraction)
# ──────────────────────────────────────────────


async def _handle_mc_authority(
    index: int,
    filename: str,
    raw_content: bytes,
    content_type: str,
    confidence: float,
    client_id: int,
    user_id: int,
    db: AsyncSession,
    warnings: list[str],
) -> IntakeFileResult:
    """MC Authority / Operating Authority — stored at the client/carrier level."""
    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "carrier",
        client_id,
        "MC Authority",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.carrier,
        client_id,
        "MC Authority",
        DocumentStatus.pending_review,
        {},
        None,
        filename,
        s3_key,
        content_type,
        len(raw_content),
        user_id,
    )
    await db.commit()

    return IntakeFileResult(
        filename=filename,
        index=index,
        action=IntakeAction.linked_document,
        document_type="MC Authority",
        confidence=confidence,
        entity_type="carrier",
        entity_id=client_id,
        document_id=doc_id,
        warnings=warnings,
    )


async def _handle_boc3(
    index: int,
    filename: str,
    raw_content: bytes,
    content_type: str,
    confidence: float,
    client_id: int,
    user_id: int,
    db: AsyncSession,
    warnings: list[str],
) -> IntakeFileResult:
    """BOC-3 Process Agent Filing — stored at the client/carrier level."""
    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "carrier",
        client_id,
        "BOC-3",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.carrier,
        client_id,
        "BOC-3",
        DocumentStatus.pending_review,
        {},
        None,
        filename,
        s3_key,
        content_type,
        len(raw_content),
        user_id,
    )
    await db.commit()

    return IntakeFileResult(
        filename=filename,
        index=index,
        action=IntakeAction.linked_document,
        document_type="BOC-3",
        confidence=confidence,
        entity_type="carrier",
        entity_id=client_id,
        document_id=doc_id,
        warnings=warnings,
    )


async def _handle_mcs150(
    index: int,
    filename: str,
    raw_content: bytes,
    content_type: str,
    confidence: float,
    client_id: int,
    user_id: int,
    db: AsyncSession,
    warnings: list[str],
) -> IntakeFileResult:
    """MCS-150 Biennial Update — stored at the client/carrier level."""
    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "carrier",
        client_id,
        "MCS-150",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.carrier,
        client_id,
        "MCS-150",
        DocumentStatus.pending_review,
        {},
        None,
        filename,
        s3_key,
        content_type,
        len(raw_content),
        user_id,
    )
    await db.commit()

    return IntakeFileResult(
        filename=filename,
        index=index,
        action=IntakeAction.linked_document,
        document_type="MCS-150",
        confidence=confidence,
        entity_type="carrier",
        entity_id=client_id,
        document_id=doc_id,
        warnings=warnings,
    )


# ──────────────────────────────────────────────
# Fallback handlers (simple extraction or none)
# ──────────────────────────────────────────────


async def _handle_insurance_cert(
    index: int,
    filename: str,
    processed_bytes: bytes,
    raw_content: bytes,
    content_type: str,
    confidence: float,
    client_id: int,
    user_id: int,
    db: AsyncSession,
    warnings: list[str],
) -> IntakeFileResult:
    async with _GEMINI_SEMAPHORE:
        ins_data = await extract_insurance_cert_data(processed_bytes)

    extracted = ins_data.model_dump(mode="json")
    warnings.append("Insurance certificate stored — requires manual entity linking")

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "carrier",
        None,
        "Insurance Certificate",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.carrier,
        None,
        "Insurance Certificate",
        DocumentStatus.unlinked,
        extracted,
        ins_data.expiration_date,
        filename,
        s3_key,
        content_type,
        len(raw_content),
        user_id,
    )
    await db.commit()

    return IntakeFileResult(
        filename=filename,
        index=index,
        action=IntakeAction.pending_review,
        document_type="Insurance Certificate",
        confidence=ins_data.confidence_score,
        entity_type="carrier",
        entity_id=None,
        document_id=doc_id,
        warnings=warnings,
        extracted_data=extracted,
    )


async def _handle_w9(
    index: int,
    filename: str,
    processed_bytes: bytes,
    raw_content: bytes,
    content_type: str,
    confidence: float,
    client_id: int,
    user_id: int,
    db: AsyncSession,
    warnings: list[str],
) -> IntakeFileResult:
    async with _GEMINI_SEMAPHORE:
        w9_data = await extract_w9_data(processed_bytes)

    extracted = w9_data.model_dump(mode="json")
    warnings.append("W-9 stored — requires manual entity linking")

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "carrier",
        None,
        "W-9",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.carrier,
        None,
        "W-9",
        DocumentStatus.unlinked,
        extracted,
        None,
        filename,
        s3_key,
        content_type,
        len(raw_content),
        user_id,
    )
    await db.commit()

    return IntakeFileResult(
        filename=filename,
        index=index,
        action=IntakeAction.pending_review,
        document_type="W-9",
        confidence=w9_data.confidence_score,
        entity_type="carrier",
        entity_id=None,
        document_id=doc_id,
        warnings=warnings,
        extracted_data=extracted,
    )


async def _handle_unknown(
    index: int,
    filename: str,
    raw_content: bytes,
    content_type: str,
    detected_type: str,
    confidence: float,
    client_id: int,
    user_id: int,
    db: AsyncSession,
    warnings: list[str],
) -> IntakeFileResult:
    warnings.append(
        f"Unrecognized document type '{detected_type}' — stored for manual review"
    )

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "driver",
        None,
        "Unknown",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.driver,
        None,
        detected_type or "Unknown",
        DocumentStatus.unlinked,
        {},
        None,
        filename,
        s3_key,
        content_type,
        len(raw_content),
        user_id,
    )
    await db.commit()

    return IntakeFileResult(
        filename=filename,
        index=index,
        action=IntakeAction.pending_review,
        document_type=detected_type or "Unknown",
        confidence=confidence,
        entity_type=None,
        entity_id=None,
        document_id=doc_id,
        warnings=warnings,
    )
