"""Handlers that create new Driver or Vehicle entities when no duplicate is found."""

from fleetmule_core.models.candidate import FlagType, HiringFlag
from fleetmule_core.models.document import DocumentStatus, EntityType
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    DriverType,
    LifecycleStage,
    Vehicle,
    VehicleStatus,
    VehicleType,
)
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.document_processor import (
    extract_cdl_data,
    extract_id_data,
    extract_vehicle_registration_data,
    extract_vehicle_title_data,
)

from .finders import _find_driver_by_license, _find_vehicle_by_vin
from .models import _GEMINI_SEMAPHORE, IntakeAction, IntakeFileResult
from .storage import _create_document_record, _upload_to_s3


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
        notes = f"Auto-created from CDL upload ({filename})"
        if cdl_data.is_limited_term:
            notes += " | LIMITED TERM CDL"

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
            lifecycle_stage=LifecycleStage.active,
            driver_type=DriverType.company,
            notes=notes,
        )
        db.add(driver)
        await db.flush()
        entity_id = driver.id

        if cdl_data.is_limited_term:
            flag = HiringFlag(
                driver_id=driver.id,
                type=FlagType.compliance,
                severity="warning",
                message="LIMITED TERM CDL detected",
            )
            db.add(flag)

    s3_key = _upload_to_s3(
        raw_content,
        content_type,
        client_id,
        "driver",
        entity_id,
        "CDL Front",
        filename,  # type: ignore[arg-type]
    )
    doc_id = await _create_document_record(
        db,
        client_id,
        EntityType.driver,
        entity_id,  # type: ignore[arg-type]
        "CDL Front",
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
        document_type="CDL Front",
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
            lifecycle_stage=LifecycleStage.active,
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
