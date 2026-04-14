"""Handlers that attempt to match documents to existing entities (no entity creation)."""

from fleetmule_core.models.document import DocumentStatus, EntityType
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.document_processor import extract_medical_card_data

from .finders import (
    _find_driver_by_name,
    _find_driver_by_name_dob,
    _find_vehicle_by_unit_number,
)
from .models import _GEMINI_SEMAPHORE, IntakeAction, IntakeFileResult
from .storage import _create_document_record, _upload_to_s3


async def _handle_medical_card(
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
        med_data = await extract_medical_card_data(processed_bytes)

    extracted = med_data.model_dump(mode="json")

    # Try to match to an existing driver by name + DOB
    matched_driver = await _find_driver_by_name_dob(
        db, client_id, med_data.driver_name or "", med_data.date_of_birth
    )

    if matched_driver:
        entity_id = matched_driver.id
        action = IntakeAction.linked_document
        warnings.append(
            f"Linked to existing driver: {matched_driver.first_name} "
            f"{matched_driver.last_name} (ID: {matched_driver.id})"
        )
    else:
        entity_id = None  # Unlinked — needs manual linking
        action = IntakeAction.pending_review
        warnings.append("Could not match to existing driver — requires manual linking")

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "driver",
        entity_id,
        "Medical Card",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.driver,
        entity_id,
        "Medical Card",
        DocumentStatus.unlinked if entity_id is None else DocumentStatus.pending_review,
        extracted,
        med_data.expiration_date,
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
        action=action,
        document_type="Medical Card",
        confidence=med_data.confidence_score,
        entity_type="driver",
        entity_id=entity_id if entity_id else None,
        document_id=doc_id,
        warnings=warnings,
        extracted_data=extracted,
    )


async def _handle_drug_test(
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
    """Drug Test Result — try to match to existing driver by name."""
    matched_driver = None

    # Try to extract driver name from filename (e.g. "drug_test_john_doe.pdf")
    name_parts = filename.rsplit(".", 1)[0]  # Remove extension
    # Replace common separators with spaces
    name_candidate = name_parts.replace("_", " ").replace("-", " ")
    # Remove common prefixes
    for prefix in ["drug test", "drug", "test", "dot", "urine"]:
        name_candidate = name_candidate.lower().replace(prefix, "").strip()

    if name_candidate and len(name_candidate.split()) >= 2:
        matched_driver = await _find_driver_by_name(db, client_id, name_candidate)

    if matched_driver:
        entity_id = matched_driver.id
        action = IntakeAction.linked_document
        warnings.append(
            f"Linked to existing driver: {matched_driver.first_name} "
            f"{matched_driver.last_name} (ID: {matched_driver.id})"
        )
    else:
        entity_id = None
        action = IntakeAction.pending_review
        warnings.append(
            "Could not match drug test to existing driver — requires manual linking"
        )

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "driver",
        entity_id,
        "Drug Test Result",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.driver,
        entity_id,
        "Drug Test Result",
        DocumentStatus.unlinked if entity_id is None else DocumentStatus.pending_review,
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
        action=action,
        document_type="Drug Test Result",
        confidence=confidence,
        entity_type="driver",
        entity_id=entity_id,
        document_id=doc_id,
        warnings=warnings,
    )


async def _handle_dvir(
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
    """DVIR — try to match to existing vehicle by unit number from filename."""
    matched_vehicle = None

    # Try to extract unit number from filename as a heuristic
    # e.g. "dvir_unit_123.pdf" or "DVIR-T450.pdf"
    name_parts = filename.rsplit(".", 1)[0]
    unit_candidate = name_parts.replace("_", " ").replace("-", " ")
    # Remove common prefixes (case-insensitive) while preserving remaining token casing
    lower_candidate = unit_candidate.lower()
    for prefix in ["dvir", "driver vehicle inspection", "pre trip", "post trip"]:
        idx = lower_candidate.find(prefix)
        if idx != -1:
            unit_candidate = unit_candidate[:idx] + unit_candidate[idx + len(prefix) :]
            lower_candidate = unit_candidate.lower()
    unit_candidate = unit_candidate.strip()

    if unit_candidate:
        matched_vehicle = await _find_vehicle_by_unit_number(
            db, client_id, unit_candidate
        )

    if matched_vehicle:
        entity_id = matched_vehicle.id
        action = IntakeAction.linked_document
        warnings.append(
            f"Linked to vehicle: {matched_vehicle.unit_number} "
            f"(ID: {matched_vehicle.id})"
        )
    else:
        entity_id = None
        action = IntakeAction.pending_review
        warnings.append(
            "Could not match DVIR to existing vehicle — requires manual linking"
        )

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "vehicle",
        entity_id,
        "DVIR",
        filename,
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.vehicle,
        entity_id,
        "DVIR",
        DocumentStatus.unlinked if entity_id is None else DocumentStatus.pending_review,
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
        action=action,
        document_type="DVIR",
        confidence=confidence,
        entity_type="vehicle",
        entity_id=entity_id,
        document_id=doc_id,
        warnings=warnings,
    )
