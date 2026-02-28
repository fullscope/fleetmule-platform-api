"""Entry point and per-file routing for bulk document intake."""

from sqlalchemy.ext.asyncio import AsyncSession

from src.services.document_processor import detect_document_type, preprocess_image

from .handlers_carrier_and_misc import (
    _handle_boc3,
    _handle_insurance_cert,
    _handle_mc_authority,
    _handle_mcs150,
    _handle_unknown,
    _handle_w9,
)
from .handlers_entity import (
    _handle_cdl,
    _handle_driver_license,
    _handle_vehicle_registration,
    _handle_vehicle_title,
)
from .handlers_matching import (
    _handle_drug_test,
    _handle_dvir,
    _handle_medical_card,
)
from .models import (
    _GEMINI_SEMAPHORE,
    BulkIntakeResult,
    IntakeAction,
    IntakeFileResult,
    logger,
)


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
    elif (
        "MCS-150" in doc_type
        or "BIENNIAL UPDATE" in doc_type
        or "MOTOR CARRIER IDENTIFICATION" in doc_type
    ):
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
    elif (
        "OPERATING AUTHORITY" in doc_type
        or "MC NUMBER" in doc_type
        or "MOTOR CARRIER" in doc_type
    ):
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
    elif (
        "BOC-3" in doc_type
        or "PROCESS AGENT" in doc_type
        or "BLANKET COVERAGE" in doc_type
    ):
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
    elif (
        "DRUG TEST" in doc_type
        or "URINE SPECIMEN" in doc_type
        or "DOT DRUG" in doc_type
        or "SUBSTANCE ABUSE" in doc_type
    ):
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
    elif (
        "DVIR" in doc_type
        or "DRIVER VEHICLE INSPECTION" in doc_type
        or "PRE-TRIP" in doc_type
        or "POST-TRIP" in doc_type
    ):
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
