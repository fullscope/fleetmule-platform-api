"""
Bulk document intake service — processes multiple uploaded files via AI vision,
detects document types, extracts data, and auto-creates entities.
"""

import asyncio
from enum import Enum
from typing import Any

import structlog
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from src.db.models.driver import (
    Driver,
    DriverStatus,
    DriverType,
    LifecycleStage,
    Vehicle,
    VehicleStatus,
    VehicleType,
)
from src.services.document_processor import (
    detect_document_type,
    extract_cdl_data,
    extract_id_data,
    extract_insurance_cert_data,
    extract_medical_card_data,
    extract_vehicle_registration_data,
    extract_vehicle_title_data,
    extract_w9_data,
    preprocess_image,
)
from src.services.s3_service import get_s3_service

logger = structlog.get_logger()

# Limit concurrent Gemini API calls to avoid rate-limiting
_GEMINI_SEMAPHORE = asyncio.Semaphore(5)


class IntakeAction(str, Enum):
    created_driver = "created_driver"
    created_vehicle = "created_vehicle"
    linked_document = "linked_document"
    pending_review = "pending_review"
    duplicate_found = "duplicate_found"
    failed = "failed"


class IntakeFileResult(BaseModel):
    filename: str
    index: int
    action: IntakeAction
    document_type: str
    confidence: float
    entity_type: str | None = None
    entity_id: int | None = None
    document_id: int | None = None
    warnings: list[str] = []
    error: str | None = None
    extracted_data: dict[str, Any] | None = None


class BulkIntakeResult(BaseModel):
    total_files: int
    processed: int
    succeeded: int
    failed: int
    results: list[IntakeFileResult]


# ──────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────


async def process_bulk_intake(
    client_id: int,
    files: list[tuple[str, bytes, str]],
    user_id: int,
    db: AsyncSession,
) -> BulkIntakeResult:
    """
    Process multiple files concurrently with per-file error isolation.

    Args:
        client_id: The client that owns the created entities.
        files: List of (filename, file_content, content_type) tuples.
        user_id: The user performing the intake.
        db: Async database session.
    """
    results: list[IntakeFileResult] = []

    for i, (fname, content, ctype) in enumerate(files):
        try:
            result = await _process_one_file(
                index=i,
                filename=fname,
                file_content=content,
                content_type=ctype,
                client_id=client_id,
                user_id=user_id,
                db=db,
            )
            results.append(result)
        except Exception as exc:
            logger.error("bulk_intake_file_error", filename=fname, error=str(exc))
            results.append(
                IntakeFileResult(
                    filename=fname,
                    index=i,
                    action=IntakeAction.failed,
                    document_type="unknown",
                    confidence=0.0,
                    error=str(exc),
                )
            )

    succeeded = sum(1 for r in results if r.action != IntakeAction.failed)
    failed = sum(1 for r in results if r.action == IntakeAction.failed)

    return BulkIntakeResult(
        total_files=len(files),
        processed=len(results),
        succeeded=succeeded,
        failed=failed,
        results=results,
    )


# ──────────────────────────────────────────────
# Per-file processing
# ──────────────────────────────────────────────


async def _process_one_file(
    index: int,
    filename: str,
    file_content: bytes,
    content_type: str,
    client_id: int,
    user_id: int,
    db: AsyncSession,
) -> IntakeFileResult:
    warnings: list[str] = []

    # Step 1: Preprocess image
    processed_bytes = preprocess_image(file_content)

    # Step 2: Detect document type (rate-limited)
    async with _GEMINI_SEMAPHORE:
        doc_validation = await detect_document_type(processed_bytes)

    doc_type = doc_validation.document_type.upper()
    confidence = doc_validation.confidence_score
    warnings.extend(doc_validation.quality_issues)

    if confidence < 0.5:
        warnings.append(
            f"Low confidence ({confidence:.0%}) — document may need manual review"
        )

    # Step 3: Route to type-specific handler
    if "CDL" in doc_type or "COMMERCIAL" in doc_type:
        return await _handle_cdl(
            index,
            filename,
            processed_bytes,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "REGISTRATION" in doc_type:
        return await _handle_vehicle_registration(
            index,
            filename,
            processed_bytes,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "TITLE" in doc_type:
        return await _handle_vehicle_title(
            index,
            filename,
            processed_bytes,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "MEDICAL" in doc_type:
        return await _handle_medical_card(
            index,
            filename,
            processed_bytes,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "INSURANCE" in doc_type:
        return await _handle_insurance_cert(
            index,
            filename,
            processed_bytes,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "W-9" in doc_type or "W9" in doc_type or "TAX" in doc_type:
        return await _handle_w9(
            index,
            filename,
            processed_bytes,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif (
        "DRIVER LICENSE" in doc_type or "STATE ID" in doc_type or "LICENSE" in doc_type
    ):
        return await _handle_driver_license(
            index,
            filename,
            processed_bytes,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "MCS-150" in doc_type or "BIENNIAL UPDATE" in doc_type or "MOTOR CARRIER IDENTIFICATION" in doc_type:
        return await _handle_mcs150(
            index,
            filename,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "OPERATING AUTHORITY" in doc_type or "MC NUMBER" in doc_type or "MOTOR CARRIER" in doc_type:
        return await _handle_mc_authority(
            index,
            filename,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "BOC-3" in doc_type or "PROCESS AGENT" in doc_type or "BLANKET COVERAGE" in doc_type:
        return await _handle_boc3(
            index,
            filename,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "DRUG TEST" in doc_type or "URINE SPECIMEN" in doc_type or "DOT DRUG" in doc_type or "SUBSTANCE ABUSE" in doc_type:
        return await _handle_drug_test(
            index,
            filename,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    elif "DVIR" in doc_type or "DRIVER VEHICLE INSPECTION" in doc_type or "PRE-TRIP" in doc_type or "POST-TRIP" in doc_type:
        return await _handle_dvir(
            index,
            filename,
            file_content,
            content_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )
    else:
        return await _handle_unknown(
            index,
            filename,
            file_content,
            content_type,
            doc_type,
            confidence,
            client_id,
            user_id,
            db,
            warnings,
        )


# ──────────────────────────────────────────────
# Deduplication helpers
# ──────────────────────────────────────────────


async def _find_driver_by_license(
    db: AsyncSession, client_id: int, license_number: str
) -> Driver | None:
    stmt = select(Driver).where(
        Driver.client_id == client_id,
        Driver.license_number == license_number,
        Driver.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _find_vehicle_by_vin(
    db: AsyncSession, client_id: int, vin: str
) -> Vehicle | None:
    stmt = select(Vehicle).where(
        Vehicle.client_id == client_id,
        Vehicle.vin == vin,
        Vehicle.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _find_driver_by_name_dob(
    db: AsyncSession, client_id: int, name: str, dob: Any
) -> Driver | None:
    """Attempt to match a driver by name and date of birth."""
    if not name or not dob:
        return None

    parts = name.strip().split()
    if len(parts) < 2:
        return None

    first = parts[0]
    last = parts[-1]

    stmt = select(Driver).where(
        Driver.client_id == client_id,
        Driver.first_name.ilike(first),  # type: ignore[union-attr]
        Driver.last_name.ilike(last),  # type: ignore[union-attr]
        Driver.date_of_birth == dob,
        Driver.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _find_driver_by_name(
    db: AsyncSession, client_id: int, name: str
) -> Driver | None:
    """Attempt to match a driver by first + last name only (no DOB required)."""
    if not name:
        return None

    parts = name.strip().split()
    if len(parts) < 2:
        return None

    first = parts[0]
    last = parts[-1]

    stmt = select(Driver).where(
        Driver.client_id == client_id,
        Driver.first_name.ilike(first),  # type: ignore[union-attr]
        Driver.last_name.ilike(last),  # type: ignore[union-attr]
        Driver.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _find_vehicle_by_unit_number(
    db: AsyncSession, client_id: int, unit_number: str
) -> Vehicle | None:
    """Attempt to match a vehicle by unit number (case-insensitive)."""
    if not unit_number:
        return None

    stmt = select(Vehicle).where(
        Vehicle.client_id == client_id,
        Vehicle.unit_number.ilike(unit_number),  # type: ignore[union-attr]
        Vehicle.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


# ──────────────────────────────────────────────
# S3 + Document record helpers
# ──────────────────────────────────────────────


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


# ──────────────────────────────────────────────
# Type-specific handlers
# ──────────────────────────────────────────────


async def _handle_cdl(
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
        cdl_data = await extract_cdl_data(processed_bytes)

    extracted = cdl_data.model_dump(mode="json")
    action = IntakeAction.created_driver

    # Dedup by license number
    existing = None
    if cdl_data.license_number:
        existing = await _find_driver_by_license(db, client_id, cdl_data.license_number)

    if existing:
        entity_id = existing.id
        action = IntakeAction.duplicate_found
        warnings.append(
            f"Driver with license #{cdl_data.license_number} already exists "
            f"(ID: {existing.id}) — document linked to existing driver"
        )
    else:
        driver = Driver(
            client_id=client_id,
            first_name=cdl_data.first_name or "Unknown",
            last_name=cdl_data.last_name or "Unknown",
            middle_name=cdl_data.middle_name,
            license_number=cdl_data.license_number,
            license_state=cdl_data.state,
            license_class=cdl_data.cdl_class,
            license_expiry=cdl_data.expiration_date,
            date_of_birth=cdl_data.date_of_birth,
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.onboarding,
            driver_type=DriverType.company,
            notes=f"Auto-created from CDL upload ({filename})",
        )
        db.add(driver)
        await db.flush()
        entity_id = driver.id

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "driver",
        entity_id,
        "CDL",
        filename,  # type: ignore[arg-type]
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.driver,
        entity_id,  # type: ignore[arg-type]
        "CDL",
        DocumentStatus.pending_review,
        extracted,
        cdl_data.expiration_date,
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
        document_type="CDL",
        confidence=cdl_data.confidence_score,
        entity_type="driver",
        entity_id=entity_id,
        document_id=doc_id,
        warnings=warnings,
        extracted_data=extracted,
    )


async def _handle_driver_license(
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
        id_data = await extract_id_data(processed_bytes)

    extracted = id_data.model_dump(mode="json")
    action = IntakeAction.created_driver

    # Dedup by license number
    existing = None
    if id_data.license_number:
        existing = await _find_driver_by_license(db, client_id, id_data.license_number)

    if existing:
        entity_id = existing.id
        action = IntakeAction.duplicate_found
        warnings.append(
            f"Driver with license #{id_data.license_number} already exists "
            f"(ID: {existing.id}) — document linked to existing driver"
        )
    else:
        # Parse name
        first_name = "Unknown"
        last_name = "Unknown"
        if id_data.full_name:
            parts = id_data.full_name.strip().split()
            first_name = parts[0] if parts else "Unknown"
            last_name = parts[-1] if len(parts) > 1 else "Unknown"

        driver = Driver(
            client_id=client_id,
            first_name=first_name,
            last_name=last_name,
            license_number=id_data.license_number,
            license_state=id_data.issuing_state,
            license_expiry=id_data.expiration_date,
            date_of_birth=id_data.date_of_birth,
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.onboarding,
            driver_type=DriverType.company,
            notes=f"Auto-created from Driver License upload ({filename})",
        )
        db.add(driver)
        await db.flush()
        entity_id = driver.id

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "driver",
        entity_id,
        "Driver License",
        filename,  # type: ignore[arg-type]
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.driver,
        entity_id,  # type: ignore[arg-type]
        "Driver License",
        DocumentStatus.pending_review,
        extracted,
        id_data.expiration_date,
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
        document_type="Driver License",
        confidence=id_data.confidence_score,
        entity_type="driver",
        entity_id=entity_id,
        document_id=doc_id,
        warnings=warnings,
        extracted_data=extracted,
    )


async def _handle_vehicle_registration(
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
        reg_data = await extract_vehicle_registration_data(processed_bytes)

    extracted = reg_data.model_dump(mode="json")
    action = IntakeAction.created_vehicle

    # Dedup by VIN
    existing = None
    if reg_data.vin:
        existing = await _find_vehicle_by_vin(db, client_id, reg_data.vin)

    if existing:
        entity_id = existing.id
        action = IntakeAction.duplicate_found
        warnings.append(
            f"Vehicle with VIN {reg_data.vin} already exists "
            f"(ID: {existing.id}) — document linked to existing vehicle"
        )
    else:
        # Infer vehicle type from extracted data
        vtype = VehicleType.tractor
        if reg_data.vehicle_type:
            lower = reg_data.vehicle_type.lower()
            if "trailer" in lower:
                vtype = VehicleType.trailer

        # Auto-generate unit_number from VIN if available
        unit_number = f"AUTO-{reg_data.vin[-6:]}" if reg_data.vin else f"AUTO-{index}"

        vehicle = Vehicle(
            client_id=client_id,
            unit_number=unit_number,
            vin=reg_data.vin,
            make=reg_data.make,
            model=reg_data.model,
            year=reg_data.year,
            license_plate=reg_data.license_plate,
            license_plate_state=reg_data.license_plate_state,
            type=vtype,
            status=VehicleStatus.active,
            color=reg_data.color,
            registered_address=reg_data.registered_address,
            registration_expiry=reg_data.registration_expiry,
            notes=f"Auto-created from Vehicle Registration upload ({filename})",
        )
        db.add(vehicle)
        await db.flush()
        entity_id = vehicle.id

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "vehicle",
        entity_id,
        "Vehicle Registration",
        filename,  # type: ignore[arg-type]
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.vehicle,
        entity_id,  # type: ignore[arg-type]
        "Vehicle Registration",
        DocumentStatus.pending_review,
        extracted,
        reg_data.registration_expiry,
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
        document_type="Vehicle Registration",
        confidence=reg_data.confidence_score,
        entity_type="vehicle",
        entity_id=entity_id,
        document_id=doc_id,
        warnings=warnings,
        extracted_data=extracted,
    )


async def _handle_vehicle_title(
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
        title_data = await extract_vehicle_title_data(processed_bytes)

    extracted = title_data.model_dump(mode="json")
    action = IntakeAction.created_vehicle

    # Dedup by VIN
    existing = None
    if title_data.vin:
        existing = await _find_vehicle_by_vin(db, client_id, title_data.vin)

    if existing:
        entity_id = existing.id
        action = IntakeAction.duplicate_found
        warnings.append(
            f"Vehicle with VIN {title_data.vin} already exists "
            f"(ID: {existing.id}) — document linked to existing vehicle"
        )
    else:
        unit_number = (
            f"AUTO-{title_data.vin[-6:]}" if title_data.vin else f"AUTO-{index}"
        )

        vehicle = Vehicle(
            client_id=client_id,
            unit_number=unit_number,
            vin=title_data.vin,
            make=title_data.make,
            model=title_data.model,
            year=title_data.year,
            type=VehicleType.tractor,
            status=VehicleStatus.active,
            odometer_miles=title_data.odometer_reading,
            notes=f"Auto-created from Vehicle Title upload ({filename})",
        )
        db.add(vehicle)
        await db.flush()
        entity_id = vehicle.id

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "vehicle",
        entity_id,
        "Vehicle Title",
        filename,  # type: ignore[arg-type]
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.vehicle,
        entity_id,  # type: ignore[arg-type]
        "Vehicle Title",
        DocumentStatus.pending_review,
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
        action=action,
        document_type="Vehicle Title",
        confidence=title_data.confidence_score,
        entity_type="vehicle",
        entity_id=entity_id,
        document_id=doc_id,
        warnings=warnings,
        extracted_data=extracted,
    )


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


# ──────────────────────────────────────────────
# Client-level document handlers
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
# Driver / Vehicle document handlers
# ──────────────────────────────────────────────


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
    # Attempt to extract a name from the detected document via the filename
    # (no specific extractor for drug tests yet — store raw with extracted_data={})
    # Try name-based matching from the filename as a heuristic
    matched_driver = None

    # Try to extract driver name from filename (e.g. "drug_test_john_doe.pdf")
    # This is a best-effort heuristic; without a dedicated extractor we rely on it
    name_parts = filename.rsplit(".", 1)[0]  # Remove extension
    # Replace common separators with spaces
    name_candidate = name_parts.replace("_", " ").replace("-", " ")
    # Remove common prefixes
    for prefix in ["drug test", "drug", "test", "dot", "urine"]:
        name_candidate = name_candidate.lower().replace(prefix, "").strip()

    if name_candidate and len(name_candidate.split()) >= 2:
        matched_driver = await _find_driver_by_name(
            db, client_id, name_candidate
        )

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
            unit_candidate = (
                unit_candidate[:idx] + unit_candidate[idx + len(prefix) :]
            )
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
