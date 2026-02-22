import io
from datetime import date
from typing import Any

import structlog
from PIL import Image
from pydantic import BaseModel, Field
from pydantic_ai import Agent, BinaryContent

logger = structlog.get_logger()


# --- Audio Agent ---
audio_agent = Agent(
    "google-gla:gemini-2.5-flash",
    system_prompt="You are an expert audio transcriber. Your task is to transcribe voice messages exactly as spoken.",
)

# --- Models for Structured Output (Matching Spec) ---


class DocumentValidation(BaseModel):
    document_type: str = Field(
        description="Type of the document: 'CDL', 'Passport', 'Driver License', 'State ID', 'SSN Card', 'Unknown'"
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


# --- Vision Agent ---

vision_agent = Agent("google-gla:gemini-2.5-flash")


async def detect_document_type(image_bytes: bytes) -> DocumentValidation:
    """Detects the document type and quality."""
    prompt = """
    Analyze this document and determine what type of identification document it is.
    
    Possible types:
    - Commercial Driver's License (CDL)
    - Passport (photo page)
    - State Driver's License
    - State ID Card
    - Social Security Card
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


async def process_document(image_bytes: bytes) -> dict[str, Any] | BaseModel:
    """
    Main entry point.
    1. Preprocess image
    2. Detect document type
    3. Dispatch to specific extractor
    4. Return structured data or error
    """
    try:
        processed_img = preprocess_image(image_bytes)

        #    # 1. Detect Type
        doc_type_result = await detect_document_type(processed_img)

        # Proceed regardless of confidence score as per user request
        # but still log/track if needed (omitted for brevity)

        doc_type = doc_type_result.document_type.upper()

        # Step 2: Route to Extractor
        if "CDL" in doc_type or "COMMERCIAL" in doc_type:
            return await extract_cdl_data(processed_img)

        elif "PASSPORT" in doc_type:
            return await extract_passport_data(processed_img)

        elif (
            "DRIVER LICENSE" in doc_type
            or "STATE ID" in doc_type
            or "LICENSE" in doc_type
        ):
            # Fallback for non-commercial license
            data = await extract_id_data(processed_img)
            # Map generic ID data to CDL structure if needed or keep separate
            return data

        else:
            return {
                "error": f"Unsupported document type: {doc_type_result.document_type}",
                "details": doc_type_result.model_dump(),
            }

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
