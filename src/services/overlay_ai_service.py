"""AI-powered overlay config detection for PDF eSign templates."""

import json

import structlog
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

logger = structlog.get_logger(__name__)

MAX_AI_DETECT_PDF_BYTES = 20 * 1024 * 1024  # 20 MB


class DetectedOverlayConfig(BaseModel):
    """Structured output from the AI model."""

    page_count: int
    fields: dict[str, dict]  # field_id -> {page, x, y, font_size, max_width?}
    checkboxes: dict[str, dict]  # field_id -> {page, x, y, size}
    signatures: dict[str, dict]  # field_id -> {page, x, y, width, height}


OVERLAY_DETECTION_SYSTEM_PROMPT = """You are an expert at analyzing PDF forms and detecting form fields.

You will receive a PDF document. Your task is to identify all fillable areas:

1. **Text fields**: Lines, boxes, or blank areas where text should be typed. These include:
   - Name fields, address fields, date fields, phone/email fields
   - Any area with a label followed by a line or blank space

2. **Checkboxes**: Small square boxes that can be checked/unchecked

3. **Signature areas**: Larger blank areas typically at the bottom of pages, often labeled "Signature", "Sign here", or with a signature line

For each detected field, provide:
- A descriptive snake_case field_id (e.g., "driver_name", "date_of_birth", "agree_terms", "driver_signature")
- The page number (0-indexed)
- The x, y coordinates in PDF points (origin is TOP-LEFT of the page, y increases DOWNWARD)
- Standard US Letter size: 612 x 792 points

For text fields, also estimate:
- font_size (typically 10-12 for standard forms)
- max_width (width of the text input area in points)

For checkboxes:
- size (typically 10-14 points)

For signatures:
- width and height of the signature area (typically 200x50 to 300x60)

IMPORTANT coordinate rules:
- (0, 0) is the TOP-LEFT corner of the page
- y increases DOWNWARD (like image coordinates)
- A field at the top of the page has y ≈ 20-50
- A field at the bottom of the page has y ≈ 700-770
- Left margin is typically x ≈ 50-72
- Right side of page is x ≈ 540-562

If field names/IDs are provided as context, try to match detected fields to those IDs semantically."""


_cached_agent: Agent[None, DetectedOverlayConfig] | None = None
_cached_agent_api_key: str | None = None


def _get_agent(api_key: str) -> Agent[None, DetectedOverlayConfig]:
    """Return a cached Agent instance (avoids re-construction per call).

    The agent is rebuilt only when the API key changes, which in practice
    never happens since settings are loaded once at startup.
    """
    global _cached_agent, _cached_agent_api_key  # noqa: PLW0603
    if _cached_agent is None or _cached_agent_api_key != api_key:
        provider = GoogleProvider(api_key=api_key)
        model = GoogleModel("gemini-2.5-flash", provider=provider)
        _cached_agent = Agent(
            model,
            output_type=DetectedOverlayConfig,
            system_prompt=OVERLAY_DETECTION_SYSTEM_PROMPT,
            retries=2,
        )
        _cached_agent_api_key = api_key
    return _cached_agent


async def detect_overlay_fields(
    pdf_bytes: bytes,
    fields_definition: dict | None = None,
) -> tuple[dict, int, int]:
    """Analyze a PDF and detect form fields using AI.

    Args:
        pdf_bytes: Raw PDF file bytes
        fields_definition: Optional fields_definition with field IDs/labels as context

    Returns:
        A 3-tuple of:
        - overlay_config dict matching the standard format
        - input_tokens consumed by the model run
        - output_tokens produced by the model run
    """
    from src.settings import get_settings

    settings = get_settings()

    google_api_key: str | None = None
    if settings.GOOGLE_API_KEY is not None:
        google_api_key = settings.GOOGLE_API_KEY.get_secret_value()

    if not google_api_key and settings.AGENTS_CONFIG:
        google_api_key = settings.AGENTS_CONFIG.get("google_api_key")

    if not google_api_key:
        raise RuntimeError(
            "Google API key is not configured. "
            "Set APP_GOOGLE_API_KEY or include google_api_key in APP_AGENTS_CONFIG."
        )

    agent = _get_agent(google_api_key)

    user_parts: list = [
        BinaryContent(data=pdf_bytes, media_type="application/pdf"),
    ]

    prompt_text = (
        "Please analyze this PDF form and detect all fillable fields, "
        "checkboxes, and signature areas."
    )

    if fields_definition:
        field_hints = _extract_field_hints(fields_definition)
        if field_hints:
            prompt_text += (
                f"\n\nExpected field IDs and labels for reference:\n{field_hints}"
                "\n\nPlease use these field IDs where they semantically match "
                "detected areas on the PDF."
            )

    user_parts.append(prompt_text)

    logger.info(
        "overlay_ai_detect_start",
        pdf_size_bytes=len(pdf_bytes),
        has_fields_definition=fields_definition is not None,
    )

    result = await agent.run(user_parts)
    detected: DetectedOverlayConfig = result.output

    # Convert from top-left origin (AI's natural image perception) to
    # PDF bottom-left origin (standard used by the rest of the pipeline).
    # Also ensure every field dict has a `page` key — the AI sometimes omits it.
    page_height = 792  # US Letter
    for cfg in detected.fields.values():
        cfg.setdefault("page", 0)
        h = cfg.get("font_size", 10)
        cfg["y"] = page_height - cfg["y"] - h
    for cfg in detected.checkboxes.values():
        cfg.setdefault("page", 0)
        h = cfg.get("size", 10)
        cfg["y"] = page_height - cfg["y"] - h
    for cfg in detected.signatures.values():
        cfg.setdefault("page", 0)
        h = cfg.get("height", 50)
        cfg["y"] = page_height - cfg["y"] - h

    # Extract token usage from the run result.
    input_tokens: int = 0
    output_tokens: int = 0
    try:
        usage = result.usage()
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
    except Exception:
        logger.warning("overlay_ai_usage_extract_failed", exc_info=True)

    logger.info(
        "overlay_ai_detect_complete",
        page_count=detected.page_count,
        fields_count=len(detected.fields),
        checkboxes_count=len(detected.checkboxes),
        signatures_count=len(detected.signatures),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return (
        {
            "page_count": detected.page_count,
            "fields": detected.fields,
            "checkboxes": detected.checkboxes,
            "signatures": detected.signatures,
        },
        input_tokens,
        output_tokens,
    )


def _extract_field_hints(fields_definition: dict) -> str:
    """Extract a readable summary of field IDs and labels from fields_definition."""
    lines: list[str] = []

    # Standard structured format with sections
    for section in fields_definition.get("sections", []):
        for field in section.get("fields", []):
            field_id = field.get("id", "")
            label = field.get("label", "")
            field_type = field.get("type", "text")
            if field_id:
                lines.append(f"  - {field_id} ({field_type}): {label}")

    # Flat fields list fallback
    for field in fields_definition.get("fields", []) or []:
        if isinstance(field, dict):
            field_id = field.get("id", "")
            label = field.get("label", "")
            field_type = field.get("type", "text")
            if field_id:
                lines.append(f"  - {field_id} ({field_type}): {label}")

    # Signer roles
    for role in fields_definition.get("signer_roles", []):
        role_id = role.get("role", "")
        role_label = role.get("label", "")
        if role_id:
            lines.append(f"  - {role_id}_signature (signature): {role_label} signature")

    if not lines:
        # Fall back to dumping the raw dict as JSON hint
        try:
            return json.dumps(fields_definition, indent=2)[:2000]
        except Exception:
            return ""

    return "\n".join(lines)
