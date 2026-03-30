import io
from datetime import date
from typing import Any

import structlog
from PIL import Image
from pydantic import BaseModel, Field
from pydantic_ai import BinaryContent

from src.services.agents.audio_agent import audio_agent
from src.services.agents.vision_agent import vision_agent

logger = structlog.get_logger()

# --- Models for Structured Output (Matching Spec) ---


class DocumentValidation(BaseModel):
    document_type: str = Field(
        description=(
            "Type of the document. Possible values: 'CDL', 'Passport', "
            "'Driver License', 'State ID', 'SSN Card', 'Vehicle Registration', "
            "'Vehicle Title', 'Medical Card', 'Insurance Certificate', 'W-9', "
            "'Agreement', 'PSP Report', 'MVR Report', "
            "'FMCSA National Registry Verification', "
            "'Clearinghouse Query Result', 'Drug Test Results', "
            "'Road Test Certificate', 'Driver Application', 'Consent Form', "
            "'IRP Registration', 'IFTA License', 'Vehicle Inspection Certificate', "
            "'Tax Permit', 'Lease Agreement', 'Enrollment Form', 'Unknown'"
        )
    )
    confidence_score: float = Field(
        description="Confidence score between 0.0 and 1.0 (0-100%)"
    )
    issuing_authority: str | None = Field(
        description="State or Country of issue if visible"
    )
    quality_issues: list[str] = Field(
        default_factory=list,
        description="List of quality issues like 'blur', 'glare', 'partial visibility', 'cut off'",
    )


class ExtractedCDLData(BaseModel):
    first_name: str | None = Field(description="First name")
    middle_name: str | None = Field(description="Middle name")
    last_name: str | None = Field(description="Last name")
    date_of_birth: date | None = Field(description="Date of birth in YYYY-MM-DD")
    license_number: str | None = Field(description="License number")
    state: str | None = Field(description="Issuing state")
    expiration_date: date | None = Field(description="Expiration date in YYYY-MM-DD")
    cdl_class: str | None = Field(description="CDL Class (A, B, C)")
    endorsements: list[str] = Field(
        default_factory=list, description="List of endorsement letter codes"
    )
    restrictions: list[str] = Field(
        default_factory=list, description="List of restriction codes"
    )
    is_limited_term: bool = Field(
        default=False,
        description="Whether the CDL shows 'LIMITED TERM' designation",
    )
    confidence_score: float = Field(
        description="Overall confidence score for extraction"
    )


class ExtractedPassportData(BaseModel):
    full_name: str | None = Field(description="Full name as shown on passport")
    date_of_birth: date | None
    passport_number: str | None
    country_of_issue: str | None
    nationality: str | None
    expiration_date: date | None
    sex: str | None
    confidence_score: float


class ExtractedIDData(BaseModel):
    full_name: str | None
    date_of_birth: date | None
    license_number: str | None
    issuing_state: str | None
    expiration_date: date | None
    address: str | None
    confidence_score: float


class ExtractedVehicleRegistrationData(BaseModel):
    vin: str | None = Field(description="Vehicle Identification Number (17 chars)")
    make: str | None = Field(description="Vehicle make (e.g., Freightliner, Kenworth)")
    model: str | None = Field(description="Vehicle model")
    year: int | None = Field(description="Model year")
    license_plate: str | None = Field(description="License plate number")
    license_plate_state: str | None = Field(
        description="State of plate registration (2-letter code)"
    )
    color: str | None = Field(description="Vehicle color")
    vehicle_type: str | None = Field(
        description="Vehicle type: tractor, trailer, truck, bus, etc."
    )
    registered_owner: str | None = Field(description="Name of registered owner")
    registered_address: str | None = Field(description="Registration address")
    registration_expiry: date | None = Field(
        description="Registration expiration date in YYYY-MM-DD"
    )
    gross_vehicle_weight: str | None = Field(
        description="GVW/GVWR if shown on document"
    )
    confidence_score: float = Field(
        description="Overall confidence score for extraction"
    )


class ExtractedVehicleTitleData(BaseModel):
    vin: str | None = Field(description="Vehicle Identification Number (17 chars)")
    make: str | None = Field(description="Vehicle make")
    model: str | None = Field(description="Vehicle model")
    year: int | None = Field(description="Model year")
    title_number: str | None = Field(description="Title document number")
    owner_name: str | None = Field(description="Name of title holder")
    state: str | None = Field(description="State that issued the title")
    issue_date: date | None = Field(description="Title issue date in YYYY-MM-DD")
    odometer_reading: int | None = Field(description="Odometer reading if shown")
    confidence_score: float = Field(
        description="Overall confidence score for extraction"
    )


class ExtractedMedicalCardData(BaseModel):
    driver_name: str | None = Field(description="Driver full name")
    date_of_birth: date | None = Field(description="Date of birth in YYYY-MM-DD")
    examiner_name: str | None = Field(description="Medical examiner name")
    exam_date: date | None = Field(description="Date of examination in YYYY-MM-DD")
    expiration_date: date | None = Field(
        description="Card expiration date in YYYY-MM-DD"
    )
    determination: str | None = Field(
        description="Medical determination (qualified, temporarily qualified, etc.)"
    )
    restrictions: list[str] = Field(
        default_factory=list, description="Medical restrictions if any"
    )
    confidence_score: float = Field(
        description="Overall confidence score for extraction"
    )


class ExtractedInsuranceCertData(BaseModel):
    insured_name: str | None = Field(description="Named insured party")
    policy_number: str | None = Field(description="Insurance policy number")
    insurer_name: str | None = Field(description="Insurance company name")
    effective_date: date | None = Field(
        description="Policy effective date in YYYY-MM-DD"
    )
    expiration_date: date | None = Field(
        description="Policy expiration date in YYYY-MM-DD"
    )
    coverage_types: list[str] = Field(
        default_factory=list,
        description="Types of coverage (e.g., general liability, auto, cargo)",
    )
    vehicles_covered: list[str] = Field(
        default_factory=list,
        description="VINs or descriptions of covered vehicles",
    )
    confidence_score: float = Field(
        description="Overall confidence score for extraction"
    )


class ExtractedW9Data(BaseModel):
    name: str | None = Field(description="Name as shown on tax return")
    business_name: str | None = Field(description="Business name or DBA")
    tax_classification: str | None = Field(
        description="Federal tax classification (individual, LLC, corporation, etc.)"
    )
    address: str | None = Field(description="Address on the form")
    tin_last_four: str | None = Field(description="Last 4 digits of TIN/SSN/EIN only")
    confidence_score: float = Field(
        description="Overall confidence score for extraction"
    )


class ExtractedPSPReportData(BaseModel):
    driver_name: str | None = Field(description="Full name of the driver")
    date_of_birth: date | None = Field(description="Driver date of birth in YYYY-MM-DD")
    license_number: str | None = Field(description="Driver license number")
    license_state: str | None = Field(description="State that issued the license")
    report_date: date | None = Field(description="Date the PSP report was generated")
    report_number: str | None = Field(description="PSP report reference/order number")
    crash_records: list[dict] = Field(
        default_factory=list,
        description=(
            "List of crash records. Each dict has keys: date, type, "
            "fatalities, injuries, tow_away"
        ),
    )
    inspection_records: list[dict] = Field(
        default_factory=list,
        description=(
            "List of roadside inspection records. Each dict has keys: "
            "date, report_number, type, violations_count, out_of_service"
        ),
    )
    total_crashes: int | None = Field(
        description="Total number of crash records in the report"
    )
    total_inspections: int | None = Field(
        description="Total number of inspection records in the report"
    )
    total_violations: int | None = Field(
        description="Total number of violations across all inspections"
    )
    total_out_of_service: int | None = Field(
        description="Total number of out-of-service orders"
    )
    oos_rate: float | None = Field(
        description="Out-of-service rate as a decimal (e.g., 0.25 for 25%)"
    )
    confidence_score: float = Field(
        description="Overall confidence score for extraction (0.0 to 1.0)"
    )


class ExtractedMVRReportData(BaseModel):
    driver_name: str | None = Field(description="Full name of the driver")
    date_of_birth: date | None = Field(description="Driver date of birth in YYYY-MM-DD")
    license_number: str | None = Field(description="Driver license number")
    license_state: str | None = Field(
        description="State that issued the driver license"
    )
    license_status: str | None = Field(
        description="Current license status (valid, suspended, revoked, expired, etc.)"
    )
    license_class: str | None = Field(
        description="License class (A, B, C, D, or state-specific)"
    )
    license_expiration: date | None = Field(
        description="License expiration date in YYYY-MM-DD"
    )
    violations: list[dict] = Field(
        default_factory=list,
        description=(
            "List of traffic violations. Each dict has keys: "
            "date, description, points, disposition"
        ),
    )
    accidents: list[dict] = Field(
        default_factory=list,
        description=("List of accident records. Each dict has keys: date, description"),
    )
    suspensions: list[dict] = Field(
        default_factory=list,
        description=(
            "List of license suspension/revocation records. Each dict has keys: "
            "start_date, end_date, reason"
        ),
    )
    report_date: date | None = Field(description="Date the MVR report was generated")
    ordering_entity: str | None = Field(
        description="Entity that ordered the MVR report"
    )
    confidence_score: float = Field(
        description="Overall confidence score for extraction (0.0 to 1.0)"
    )


class GenericDocumentData(BaseModel):
    document_type: str = Field(
        description="The detected or inferred type of this document"
    )
    title: str | None = Field(description="The document title or heading if visible")
    subject_name: str | None = Field(
        description="Name of the person or entity the document is about"
    )
    dates: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "All dates found in the document. Key is the date label "
            "(e.g., 'issue_date', 'expiration_date'), value is the date string "
            "as it appears (may be partial like 'March 2025')"
        ),
    )
    identifiers: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "License numbers, policy numbers, permit numbers, reference IDs. "
            "Key is the identifier type, value is the identifier value."
        ),
    )
    key_findings: list[str] = Field(
        default_factory=list,
        description=(
            "Important facts, determinations, results, or conclusions from the document"
        ),
    )
    entities_mentioned: list[str] = Field(
        default_factory=list,
        description="People, companies, agencies, or other named entities mentioned",
    )
    status_or_result: str | None = Field(
        description=(
            "The overall status, outcome, or result of the document "
            "(e.g., 'Passed', 'Negative', 'Qualified', 'Approved')"
        )
    )
    additional_details: dict[str, str] = Field(
        default_factory=dict,
        description="Any other important key-value pairs not captured above",
    )
    raw_text_excerpt: str | None = Field(
        description="First ~500 characters of visible text for searchability"
    )
    confidence_score: float = Field(
        description="Overall confidence score for extraction (0.0 to 1.0)"
    )


# --- Image Preprocessing ---


def preprocess_image(image_bytes: bytes) -> bytes:
    """
    Resizes and compresses image for Gemini.
    Returns the original bytes if it's a PDF.
    """
    # Check for PDF header
    if image_bytes.startswith(b"%PDF"):
        return image_bytes

    try:
        img = Image.open(io.BytesIO(image_bytes))

        # Resize if too large (max 2048px width)
        if img.width > 2048:
            ratio = 2048 / img.width
            new_size = (2048, int(img.height * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        # Convert to RGB if needed
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Compress to JPEG
        output = io.BytesIO()
        img.save(output, format="JPEG", quality=85, optimize=True)
        return output.getvalue()
    except Exception as e:
        print(f"Image preprocessing warning: {e}")
        return image_bytes


async def detect_document_type(
    image_bytes: bytes,
    document_type_hint: str | None = None,
) -> DocumentValidation:
    """Detects the document type and quality."""
    hint_prefix = ""
    if document_type_hint:
        hint_prefix = (
            f'The user indicated this is a "{document_type_hint}". '
            "Use this as a strong hint but verify against what you see.\n\n"
        )

    prompt = f"""{hint_prefix}Analyze this document and determine what type it is.

    Possible types:
    - Commercial Driver's License (CDL)
    - Passport (photo page)
    - State Driver's License
    - State ID Card
    - Social Security Card
    - Vehicle Registration
    - Vehicle Title
    - Medical Card (DOT Medical Examiner's Certificate)
    - Insurance Certificate (Certificate of Liability Insurance / COI)
    - W-9 (Request for Taxpayer Identification Number)
    - PSP Report (Pre-Employment Screening Program)
    - MVR Report (Motor Vehicle Record)
    - FMCSA National Registry Verification
    - Clearinghouse Query Result
    - Drug Test Results
    - Road Test Certificate
    - Driver Application
    - Consent Form (MVR/PSP/Background)
    - IRP Registration (Cab Card)
    - IFTA License
    - Vehicle Inspection Certificate
    - Tax Permit
    - Lease Agreement
    - Enrollment Form
    - Other/Unknown

    Respond with:
    1. Document type
    2. Confidence level (0-100%)
    3. Issuing state/country (if visible)
    4. Any quality issues (blur, glare, partial visibility)
    """

    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"

    # Passing image as content
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=DocumentValidation,
    )
    return result.output


async def extract_cdl_data(image_bytes: bytes) -> ExtractedCDLData:
    """Extracts fields from a CDL."""
    prompt = """
    Extract all information from this Commercial Driver's License.

    Required fields:
    - Full name (first, middle, last)
    - Date of birth (MM/DD/YYYY)
    - License number
    - Issuing state
    - Expiration date
    - CDL class (A, B, or C)
    - Endorsements (list all letter codes)
    - Restrictions (list all codes)

    Optional fields:
    - Address

    LIMITED TERM detection:
    - Set is_limited_term to true if the text "LIMITED TERM" appears anywhere on the
      license (often printed as a label or stamp). This designation is used by some
      states for non-citizen drivers whose work authorization expires before the
      standard license renewal period.

    Return as structured JSON. If any field is unclear or unreadable, mark it as null.
    Include a confidence score (0-100%) for each field.
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedCDLData,
    )
    return result.output


async def extract_passport_data(image_bytes: bytes) -> ExtractedPassportData:
    """Extracts fields from a Passport."""
    prompt = """
    Extract information from this passport photo page.

    Required fields:
    - Full name (as shown)
    - Date of birth
    - Passport number
    - Country of issue
    - Nationality
    - Expiration date
    - Sex

    Also extract from MRZ (Machine Readable Zone) if visible.
    Return as structured JSON with confidence scores.
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedPassportData,
    )
    return result.output


async def extract_id_data(image_bytes: bytes) -> ExtractedIDData:
    """Extracts fields from a State ID or Driver's License."""
    prompt = "Extract information from this State ID / Driver's License."
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedIDData,
    )
    return result.output


async def extract_vehicle_registration_data(
    image_bytes: bytes,
) -> ExtractedVehicleRegistrationData:
    """Extracts fields from a Vehicle Registration document."""
    prompt = """
    Extract all information from this Vehicle Registration document.

    Required fields:
    - VIN (Vehicle Identification Number, 17 characters)
    - Make (manufacturer name)
    - Model
    - Year
    - License plate number
    - License plate state (2-letter code)
    - Registered owner name
    - Registration expiration date

    Optional fields:
    - Color
    - Vehicle type (tractor, trailer, truck, bus, etc.)
    - Registered address
    - Gross Vehicle Weight (GVW/GVWR)

    Return as structured JSON. If any field is unclear or unreadable, mark it as null.
    Include an overall confidence score (0.0 to 1.0).
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedVehicleRegistrationData,
    )
    return result.output


async def extract_vehicle_title_data(
    image_bytes: bytes,
) -> ExtractedVehicleTitleData:
    """Extracts fields from a Vehicle Title document."""
    prompt = """
    Extract all information from this Vehicle Title document.

    Required fields:
    - VIN (Vehicle Identification Number, 17 characters)
    - Make (manufacturer name)
    - Model
    - Year
    - Title number
    - Owner name
    - Issuing state

    Optional fields:
    - Issue date
    - Odometer reading

    Return as structured JSON. If any field is unclear or unreadable, mark it as null.
    Include an overall confidence score (0.0 to 1.0).
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedVehicleTitleData,
    )
    return result.output


async def extract_medical_card_data(
    image_bytes: bytes,
) -> ExtractedMedicalCardData:
    """Extracts fields from a DOT Medical Examiner's Certificate."""
    prompt = """
    Extract all information from this DOT Medical Examiner's Certificate
    (Medical Card).

    Required fields:
    - Driver full name
    - Date of birth
    - Medical examiner name
    - Examination date
    - Expiration date
    - Medical determination (qualified, temporarily qualified, etc.)

    Optional fields:
    - Restrictions or limitations

    Return as structured JSON. If any field is unclear or unreadable, mark it as null.
    Include an overall confidence score (0.0 to 1.0).
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedMedicalCardData,
    )
    return result.output


async def extract_insurance_cert_data(
    image_bytes: bytes,
) -> ExtractedInsuranceCertData:
    """Extracts fields from a Certificate of Insurance / COI."""
    prompt = """
    Extract all information from this Certificate of Insurance
    (Certificate of Liability Insurance / COI).

    Required fields:
    - Named insured
    - Policy number
    - Insurance company name
    - Policy effective date
    - Policy expiration date

    Optional fields:
    - Types of coverage (general liability, auto liability, cargo, etc.)
    - VINs or descriptions of covered vehicles

    Return as structured JSON. If any field is unclear or unreadable, mark it as null.
    Include an overall confidence score (0.0 to 1.0).
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedInsuranceCertData,
    )
    return result.output


async def extract_w9_data(image_bytes: bytes) -> ExtractedW9Data:
    """Extracts fields from a W-9 tax form."""
    prompt = """
    Extract information from this W-9 (Request for Taxpayer Identification
    Number and Certification) form.

    Required fields:
    - Name (as shown on tax return)
    - Business name / DBA (if different)
    - Federal tax classification
    - Address

    IMPORTANT: For the TIN/SSN/EIN, extract ONLY the last 4 digits for
    security purposes. Never return the full number.

    Return as structured JSON. If any field is unclear or unreadable, mark it as null.
    Include an overall confidence score (0.0 to 1.0).
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedW9Data,
    )
    return result.output


async def extract_psp_report_data(image_bytes: bytes) -> ExtractedPSPReportData:
    """Extracts structured data from a FMCSA Pre-Employment Screening Program (PSP) report."""
    prompt = """
    Extract all information from this FMCSA Pre-Employment Screening Program (PSP) report.

    This document should have a header referencing "Pre-Employment Screening Program"
    or "PSP" and will contain a driver's safety history.

    Driver identification:
    - Full name
    - Date of birth (YYYY-MM-DD)
    - Driver's license number
    - License state (2-letter code)
    - Report date / order date
    - Report reference number or order number

    Crash records section (5-year history):
    - Extract EVERY crash record listed
    - For each crash: date (YYYY-MM-DD), type (e.g., fatal, injury, tow-away),
      number of fatalities, number of injuries, tow_away (true/false)
    - Count total crashes

    Roadside inspection records section (3-year history):
    - Extract EVERY inspection record listed
    - For each inspection: date (YYYY-MM-DD), report number, inspection type
      (e.g., driver, vehicle, hazmat), number of violations, out_of_service (true/false)
    - Count total inspections, total violations, total out-of-service orders

    Summary statistics:
    - Total crashes
    - Total inspections
    - Total violations
    - Total out-of-service orders
    - Out-of-service rate (as decimal, e.g., 0.25 for 25%)

    Return as structured JSON. Use null for any field not found.
    Include an overall confidence score (0.0 to 1.0).
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedPSPReportData,
    )
    return result.output


async def extract_mvr_report_data(image_bytes: bytes) -> ExtractedMVRReportData:
    """Extracts structured data from a Motor Vehicle Record (MVR) report."""
    prompt = """
    Extract all information from this Motor Vehicle Record (MVR) report.

    MVR formats vary by state. Look for the driver's license history summary.

    Driver information:
    - Full name
    - Date of birth (YYYY-MM-DD)
    - Driver's license number
    - Issuing state (2-letter code)
    - License status (valid, suspended, revoked, expired, cancelled, etc.)
    - License class (A, B, C, D, or state-specific designation)
    - License expiration date (YYYY-MM-DD)

    Violation records:
    - Extract EVERY violation listed (speeding, reckless driving, DUI, etc.)
    - For each violation: date (YYYY-MM-DD), description, points assessed (null if
      not shown), disposition (convicted, dismissed, etc.)

    Accident records:
    - Extract EVERY accident record
    - For each accident: date (YYYY-MM-DD), brief description

    Suspension/revocation history:
    - Extract EVERY suspension or revocation entry
    - For each: start_date (YYYY-MM-DD), end_date (YYYY-MM-DD or null if ongoing),
      reason for suspension

    Report metadata:
    - Report date / pull date (YYYY-MM-DD)
    - Ordering entity (company or person who requested the report)

    Return as structured JSON. Use null for any field not found.
    Include an overall confidence score (0.0 to 1.0).
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=ExtractedMVRReportData,
    )
    return result.output


async def extract_generic_document_data(
    image_bytes: bytes,
    detected_type: str,
    document_type_hint: str | None = None,
) -> GenericDocumentData:
    """Extracts all visible information from any document type as structured data.

    Used as an intelligent fallback for document types without a dedicated extractor.
    Replaces the old {'document_type': 'unknown'} dead end.
    """
    type_context = document_type_hint or detected_type or "Unknown"
    prompt = f"""
    Extract ALL visible information from this document.
    The document appears to be: {type_context}

    Extract the following:

    1. title: The document title or main heading text
    2. subject_name: The name of the person or company this document is about
    3. dates: ALL dates found — return as a dict where the key describes the date
       (e.g., "issue_date", "expiration_date", "test_date") and the value is the
       date string exactly as it appears on the document
    4. identifiers: ALL reference numbers, license numbers, policy numbers, permit
       numbers, certificate numbers, etc. — return as dict with descriptive keys
    5. key_findings: A list of the most important facts, determinations, results,
       or conclusions stated in the document (e.g., "Negative result",
       "Driver qualified", "Certificate expires 2025-06-01")
    6. entities_mentioned: All named people, companies, agencies, or organizations
    7. status_or_result: The overall status or outcome
       (e.g., "Passed", "Negative", "Qualified", "Approved", "Expired")
    8. additional_details: Any other important information not captured above,
       as key-value pairs
    9. raw_text_excerpt: Copy the first ~500 characters of visible text verbatim

    Return as structured JSON. Include an overall confidence score (0.0 to 1.0).
    """
    media_type = "application/pdf" if image_bytes.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [prompt, BinaryContent(data=image_bytes, media_type=media_type)],
        output_type=GenericDocumentData,
    )
    return result.output


async def process_document(
    image_bytes: bytes,
    document_type_hint: str | None = None,
) -> dict[str, Any] | BaseModel:
    """
    Main entry point.
    1. Preprocess image
    2. Detect document type (with optional hint)
    3. Dispatch to specific extractor
    4. Return structured data or error
    """
    try:
        processed_img = preprocess_image(image_bytes)

        # 1. Detect Type (pass hint so the model knows what to look for)
        doc_type_result = await detect_document_type(
            processed_img, document_type_hint=document_type_hint
        )

        # Proceed regardless of confidence score as per user request
        # but still log/track if needed (omitted for brevity)

        doc_type = doc_type_result.document_type.upper()

        # If detection returned UNKNOWN but a hint was provided, use the hint
        # for routing so we at least run the best-fit extractor.
        hint_upper = (document_type_hint or "").upper()
        if "UNKNOWN" in doc_type and hint_upper:
            doc_type = hint_upper

        # Step 2: Route to Extractor

        # PSP must be checked before the generic LICENSE check to avoid misrouting
        if "PSP" in doc_type or "PRE-EMPLOYMENT SCREENING" in doc_type:
            return await extract_psp_report_data(processed_img)

        elif "MVR" in doc_type or "MOTOR VEHICLE RECORD" in doc_type:
            return await extract_mvr_report_data(processed_img)

        elif "CDL" in doc_type or "COMMERCIAL" in doc_type:
            return await extract_cdl_data(processed_img)

        elif "PASSPORT" in doc_type:
            return await extract_passport_data(processed_img)

        elif (
            "DRIVER LICENSE" in doc_type
            or "STATE ID" in doc_type
            or "LICENSE" in doc_type
        ):
            return await extract_id_data(processed_img)

        elif "VEHICLE REGISTRATION" in doc_type or "REGISTRATION" in doc_type:
            return await extract_vehicle_registration_data(processed_img)

        elif "VEHICLE TITLE" in doc_type or "TITLE" in doc_type:
            return await extract_vehicle_title_data(processed_img)

        elif "MEDICAL" in doc_type:
            return await extract_medical_card_data(processed_img)

        elif "INSURANCE" in doc_type:
            return await extract_insurance_cert_data(processed_img)

        elif "W-9" in doc_type or "W9" in doc_type or "TAX" in doc_type:
            return await extract_w9_data(processed_img)

        else:
            # Generic intelligent fallback for all other document types
            # (agreements, drug tests, road test certs, clearinghouse results, etc.)
            return await extract_generic_document_data(
                processed_img, doc_type_result.document_type, document_type_hint
            )

    except Exception as e:
        logger.error(f"Document processing failed: {str(e)}")
        return {"error": f"Processing failed: {str(e)}"}


async def transcribe_audio(audio_bytes: bytes, media_type: str = "audio/ogg") -> str:
    """
    Transcribes voice audio to text using Gemini.
    Returns the transcription string or empty string on failure.
    """
    logger.info("Starting audio transcription", size_bytes=len(audio_bytes))

    prompt = (
        "Please transcribe the following voice message from a driver applicant exactly as spoken.\n"
        "Return ONLY the raw text content of the transcription.\n"
        "If there is no audible speech, background noise only, or it is unintelligible, return the text 'NO_SPEECH_DETECTED' and nothing else.\n"
        "Do NOT return JSON or markdown formatting."
    )

    try:
        # Use a dedicated agent for audio to avoid context pollution
        result = await audio_agent.run(
            [prompt, BinaryContent(data=audio_bytes, media_type=media_type)],
            output_type=str,
        )

        transcript = result.output.strip()
        logger.info("Audio transcription result", transcript=transcript)

        if transcript == "NO_SPEECH_DETECTED":
            return ""

        return transcript

    except Exception as e:
        logger.error("Audio transcription failed", error=str(e))
        return ""
