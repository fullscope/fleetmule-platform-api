"""AI-powered overlay config detection for PDF eSign templates."""

import json
import math
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import structlog
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

logger = structlog.get_logger(__name__)

MAX_AI_DETECT_PDF_BYTES = 20 * 1024 * 1024  # 20 MB
DEFAULT_MAX_AI_DETECT_PAGES = 15
OVERLAY_AI_MODEL = "claude-sonnet-4-5"
OVERLAY_AI_MODEL_SPEC = f"anthropic:{OVERLAY_AI_MODEL}"
OVERLAY_AI_RENDER_DPI = 150
# Claude standard-tier vision limits (see Anthropic vision-coordinates docs).
OVERLAY_AI_VISION_MAX_LONG_EDGE = 1568
OVERLAY_AI_VISION_MAX_TOKENS = 1568

# PDF geometry defaults (US Letter) — used when metadata cannot be read.
PDF_LETTER_WIDTH = 612.0
PDF_LETTER_HEIGHT = 792.0
DEFAULT_PAGE_MARGIN = 36.0
DEFAULT_TEXT_MAX_WIDTH = 150.0
MIN_TEXT_MAX_WIDTH = 40.0
DEFAULT_FONT_SIZE = 10.0
DEFAULT_CHECKBOX_SIZE = 12.0
MIN_CHECKBOX_SIZE = 8.0
MAX_CHECKBOX_SIZE = 20.0
PDF_COORD_DECIMALS = 2


_PROMPT_VERSION = 13  # signer_role, auto_fill, placeholder, description metadata


def _round_pt(value: float) -> float:
    """Round a PDF-point measurement for storage (sub-point precision)."""
    return round(value, PDF_COORD_DECIMALS)


class OverlayAiPageLimitExceeded(Exception):
    """Raised when a PDF exceeds the configured AI detection page limit."""

    def __init__(self, page_count: int, max_pages: int) -> None:
        self.page_count = page_count
        self.max_pages = max_pages
        super().__init__(
            f"PDF has {page_count} pages; AI field detection supports at most "
            f"{max_pages} pages. Split the document or increase APP_MAX_AI_DETECT_PAGES."
        )


def get_max_ai_detect_pages() -> int:
    """Return the configured max pages for overlay AI detection."""
    from src.settings import get_settings

    return get_settings().MAX_AI_DETECT_PAGES


def get_overlay_ai_config() -> dict[str, int]:
    """Return overlay AI runtime limits for API clients."""
    return {"max_ai_detect_pages": get_max_ai_detect_pages()}


def count_pdf_pages(pdf_bytes: bytes) -> int:
    """Return the number of pages in a PDF."""
    return len(extract_pdf_page_geometries(pdf_bytes))


@dataclass(frozen=True)
class PageRender:
    """Rasterized PDF page used for visual AI detection."""

    page_index: int
    image_png: bytes
    width_px: int
    height_px: int
    width_pt: float
    height_pt: float
    dpi: int
    origin_x_pt: float = 0.0
    origin_y_pt: float = 0.0
    native_width_px: int = 0
    native_height_px: int = 0


def _count_vision_image_tokens(width_px: int, height_px: int) -> int:
    """Estimate Claude vision token cost for an image."""
    return math.ceil(width_px / 28) * math.ceil(height_px / 28)


def _fits_anthropic_vision_limits(width_px: int, height_px: int) -> bool:
    """Return True when an image fits Claude standard-tier vision limits."""
    return (
        math.ceil(width_px / 28) * 28 <= OVERLAY_AI_VISION_MAX_LONG_EDGE
        and math.ceil(height_px / 28) * 28 <= OVERLAY_AI_VISION_MAX_LONG_EDGE
        and _count_vision_image_tokens(width_px, height_px)
        <= OVERLAY_AI_VISION_MAX_TOKENS
    )


def anthropic_vision_image_size(width_px: int, height_px: int) -> tuple[int, int]:
    """Return the image size Claude uses after its vision resize step.

    Matches Anthropic's ``resized_size`` algorithm for the standard tier so
    pre-resized PNGs sent to the API stay in 1:1 pixel correspondence with AI
    bounding boxes.
    """
    if width_px <= 0 or height_px <= 0:
        raise ValueError("image dimensions must be positive")
    if _fits_anthropic_vision_limits(width_px, height_px):
        return width_px, height_px
    if height_px > width_px:
        resized_h, resized_w = anthropic_vision_image_size(height_px, width_px)
        return resized_w, resized_h

    aspect_ratio = width_px / height_px
    lo, hi = 1, width_px
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        candidate_h = max(round(mid / aspect_ratio), 1)
        if _fits_anthropic_vision_limits(mid, candidate_h):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect_ratio), 1)


class DetectedPixelBBox(BaseModel):
    """Top-left pixel bounding box on a rasterized page image."""

    page: int = Field(ge=0)
    x: float = Field(ge=0, description="Top-left X in image pixels")
    y: float = Field(ge=0, description="Top-left Y in image pixels")
    width: float = Field(gt=0, description="Box width in image pixels")
    height: float = Field(gt=0, description="Box height in image pixels")
    label: str | None = Field(
        default=None,
        description="Human-readable field label from the printed form",
    )
    placeholder: str | None = Field(
        default=None,
        description="Short hint shown inside the input when empty",
    )
    description: str | None = Field(
        default=None,
        description="Helper text shown below the field during signing",
    )
    auto_fill: str | None = Field(
        default=None,
        description="Auto-fill source key, e.g. driver.fullName or date.today",
    )
    signer_role: str | None = Field(
        default=None,
        description="Signer role id from signer_roles hints",
    )


class DetectedTextFieldPixel(DetectedPixelBBox):
    """Visually detected text/date/selection fill area."""

    max_lines: int = Field(default=1, ge=1, le=8)


class DetectedCheckboxFieldPixel(DetectedPixelBBox):
    """Visually detected checkbox or radio-option square."""


class DetectedSignatureFieldPixel(DetectedPixelBBox):
    """Visually detected signature capture area."""


class DetectedOverlayConfig(BaseModel):
    """Structured pixel-space output from the vision model."""

    page_count: int
    fields: dict[str, DetectedTextFieldPixel] = {}
    checkboxes: dict[str, DetectedCheckboxFieldPixel] = {}
    signatures: dict[str, DetectedSignatureFieldPixel] = {}


def _cfg_to_dict(cfg: BaseModel | dict) -> dict:
    """Normalize AI field config to a plain dict."""
    if isinstance(cfg, BaseModel):
        return cfg.model_dump(exclude_none=True)
    return dict(cfg)


OVERLAY_DETECTION_SYSTEM_PROMPT = """You are an expert at visually analyzing form page images and detecting fillable areas with pixel-accurate bounding boxes.

You will receive one PNG image per PDF page. Each image is labeled with its 0-indexed page number and pixel dimensions.

## Hard rules (mandatory)

- Coordinates MUST be measured from the visible pixels in the provided images ONLY.
- Output bounding boxes in **image pixel space** with a **top-left origin** (x increases right, y increases down).
- Every field MUST include: `page`, `x`, `y`, `width`, `height` (all in pixels).
- **DO NOT** output PDF points, normalized 0–1 coordinates, or guessed layout positions.
- **DO NOT** infer positions from text structure, field names, or typical form templates.
- If a fillable area cannot be visually located in the image, **omit it** — do not guess.

## Field categories

1. **Text fields** (`fields`): underlines, boxes, blanks for typed entry
   - Draw the box around the fillable ink area (underline span or empty box), not the printed label
   - For multi-line areas set `max_lines` to 2–4 and use a taller bounding box

2. **Checkboxes** (`checkboxes`): small printed squares
   - Box must tightly cover the printed square
   - Radio groups: one entry per option square, ID format `group_id::OptionLabel`

3. **Signatures** (`signatures`): signature lines and sign-here areas
   - Box covers the full signature capture region
   - Printed-name lines go in `fields`, not `signatures`
   - Use field id `{role}_signature` when a signer role is known (e.g. `driver_signature`)

## Output requirements (every detected field)

- **field_id**: descriptive snake_case; prefer IDs from field-definition hints when they visually match
- **page**: 0-indexed page number matching the image label
- **x, y**: top-left corner of the bounding box in **pixels**
- **width, height**: box size in **pixels**
- **label**: human-readable name from the printed form label (e.g. "Driver Full Name", not "driver_name")
- **placeholder**: short, actionable hint shown inside the empty input (e.g. "Enter full legal name as shown on CDL")
- **description**: one sentence of helper text below the field (e.g. "Use the name on your commercial driver's license")
- **signer_role**: role id from signer_roles hints — REQUIRED when the form has multiple signers
- **auto_fill**: when the field should pre-populate, use exact keys below

### signer_role rules (critical for multi-signer forms)

- Read nearby printed labels: "Driver", "Lessee", "Company Rep", "Owner-Operator", etc.
- Match each field to the signer who must fill it using `signer_roles` hints when provided
- Signature fields MUST use the matching role's `signer_role`
- Driver section fields → `driver`; company/lessor section → matching role id
- Never assign every field to the same role when the form has distinct signer sections

### auto_fill keys (use when the field clearly maps)

- Sign/date fields: `date.today` for today's date, `agreement.signatureDate` for signature date
- Driver: `driver.fullName`, `driver.firstName`, `driver.lastName`, `driver.email`, `driver.phone`, `driver.dateOfBirth`, `driver.licenseNumber`, `driver.licenseState`, `driver.fullAddress`, `driver.address`, `driver.city`, `driver.state`, `driver.zip`
- Company: `company.name`, `company.usdot`, `company.mc_number`, `company.fullAddress`, `company.address`, `company.city`, `company.state`, `company.zip`
- Vehicle: `vehicle.unitNumber`, `vehicle.vin`, `vehicle.make`, `vehicle.model`, `vehicle.year`
- Agreement: `agreement.title`, `agreement.effectiveDate`
- Omit `auto_fill` when unsure — do not guess

### placeholder & description quality

- Placeholders must guide what to enter, NOT sample fake data (avoid "John Smith" unless it's a format example)
- Good placeholder: "MM/DD/YYYY" for dates, "Enter 17-digit VIN", "Select state"
- Good description: explains format, source document, or who should answer
- Date fields: placeholder "MM/DD/YYYY", description "Enter the date you are signing"
- Signature fields: placeholder optional; description "Sign using your finger or mouse"

## Multi-page

- Analyze every provided page image
- Assign the correct `page` index for each field
- Never place all fields on page 0 when multiple pages have fields

## Field-definition hints (when provided)

- Match visible areas to known field IDs when labels align
- Copy `signer`, `auto_fill`, `label` from hints when the visible field matches
- For radio hints with `options=[...]`, emit `field_id::option` checkbox IDs per visible square"""


_cached_agent: Agent[None, DetectedOverlayConfig] | None = None
_cached_agent_api_key: str | None = None
_cached_prompt_version: int | None = None


def _resolve_anthropic_api_key(settings: Any) -> str | None:
    """Resolve Anthropic API key from settings (env var or AGENTS_CONFIG)."""
    if settings.ANTHROPIC_API_KEY is not None:
        key = settings.ANTHROPIC_API_KEY.get_secret_value()
        if key:
            return key
    if settings.AGENTS_CONFIG:
        key = settings.AGENTS_CONFIG.get("anthropic_api_key")
        if key:
            return str(key)
    return None


def _get_agent(api_key: str) -> Agent[None, DetectedOverlayConfig]:
    """Return a cached Agent instance (avoids re-construction per call)."""
    global _cached_agent, _cached_agent_api_key, _cached_prompt_version  # noqa: PLW0603
    if (
        _cached_agent is None
        or _cached_agent_api_key != api_key
        or _cached_prompt_version != _PROMPT_VERSION
    ):
        provider = AnthropicProvider(api_key=api_key)
        model = AnthropicModel(OVERLAY_AI_MODEL, provider=provider)
        _cached_agent = Agent(
            model,
            output_type=DetectedOverlayConfig,
            system_prompt=OVERLAY_DETECTION_SYSTEM_PROMPT,
            retries=2,
        )
        _cached_agent_api_key = api_key
        _cached_prompt_version = _PROMPT_VERSION
    return _cached_agent


def extract_pdf_page_dimensions(pdf_bytes: bytes) -> list[tuple[float, float]]:
    """Return (width, height) in PDF points for each page."""
    return [(g["width"], g["height"]) for g in extract_pdf_page_geometries(pdf_bytes)]


def extract_pdf_page_geometries(pdf_bytes: bytes) -> list[dict[str, float]]:
    """Return per-page CropBox width, height, and origin in PDF points.

    CropBox matches the viewport react-pdf renders and pypdfium2 rasterizes.
    """
    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(pdf_bytes))
        geoms: list[dict[str, float]] = []
        for page in reader.pages:
            box = page.cropbox
            geoms.append(
                {
                    "width": float(box.width),
                    "height": float(box.height),
                    "origin_x": float(box.left),
                    "origin_y": float(box.bottom),
                }
            )
        if geoms:
            return geoms
    except Exception:
        logger.warning("overlay_ai_pdf_dimensions_fallback", exc_info=True)
    return [
        {
            "width": PDF_LETTER_WIDTH,
            "height": PDF_LETTER_HEIGHT,
            "origin_x": 0.0,
            "origin_y": 0.0,
        }
    ]


def _pdfium_crop_margins(page: Any) -> tuple[float, float, float, float]:
    """Return pypdfium2 crop margins (left, bottom, right, top) in PDF points."""
    media_w, media_h = page.get_size()
    left, bottom, right, top = page.get_cropbox()
    return (left, bottom, media_w - right, media_h - top)


def _rasterize_page_to_ai_png(
    page: Any,
    *,
    width_pt: float,
    height_pt: float,
    dpi: int,
    ai_width_px: int,
    ai_height_px: int,
) -> tuple[bytes, int, int]:
    """Rasterize one PDF page to PNG at Claude vision dimensions."""
    crop_margins = _pdfium_crop_margins(page)
    # Render at target width scale; uniform scale preserves aspect for CropBox pages.
    render_scale = ai_width_px / width_pt if width_pt > 0 else dpi / 72
    bitmap = page.render(scale=render_scale, crop=crop_margins)
    try:
        from PIL import Image

        image = bitmap.to_pil().convert("RGB")
        width_px, height_px = image.size
        if (width_px, height_px) != (ai_width_px, ai_height_px):
            image = image.resize(
                (ai_width_px, ai_height_px),
                Image.Resampling.LANCZOS,
            )
            width_px, height_px = ai_width_px, ai_height_px
        out = BytesIO()
        image.save(out, format="PNG")
        return out.getvalue(), width_px, height_px
    finally:
        bitmap.close()


def render_pdf_pages_to_png(
    pdf_bytes: bytes,
    *,
    dpi: int = OVERLAY_AI_RENDER_DPI,
    max_pages: int | None = None,
) -> list[PageRender]:
    """Rasterize each PDF page to PNG sized for Claude vision (1:1 with AI bboxes).

    Uses pypdfium2 (Apache-2.0 / PDFium) for rasterization. Page geometry
    (CropBox width/height/origin) comes from pypdf so coordinates align with
    react-pdf and the overlay designer.
    """
    import pypdfium2 as pdfium

    crop_geoms = extract_pdf_page_geometries(pdf_bytes)

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page_limit = len(doc) if max_pages is None else min(len(doc), max_pages)
        renders: list[PageRender] = []
        for page_index in range(page_limit):
            page = doc[page_index]
            geom = (
                crop_geoms[page_index]
                if page_index < len(crop_geoms)
                else crop_geoms[-1]
            )
            width_pt = float(geom["width"])
            height_pt = float(geom["height"])
            native_width_px = round(width_pt * dpi / 72)
            native_height_px = round(height_pt * dpi / 72)
            ai_width_px, ai_height_px = anthropic_vision_image_size(
                native_width_px,
                native_height_px,
            )
            png_bytes, width_px, height_px = _rasterize_page_to_ai_png(
                page,
                width_pt=width_pt,
                height_pt=height_pt,
                dpi=dpi,
                ai_width_px=ai_width_px,
                ai_height_px=ai_height_px,
            )
            if (ai_width_px, ai_height_px) != (native_width_px, native_height_px):
                logger.info(
                    "overlay_ai_image_sized_for_vision",
                    page_index=page_index,
                    native_width_px=native_width_px,
                    native_height_px=native_height_px,
                    ai_width_px=ai_width_px,
                    ai_height_px=ai_height_px,
                )
            renders.append(
                PageRender(
                    page_index=page_index,
                    image_png=png_bytes,
                    width_px=width_px,
                    height_px=height_px,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    dpi=dpi,
                    origin_x_pt=float(geom["origin_x"]),
                    origin_y_pt=float(geom["origin_y"]),
                    native_width_px=native_width_px,
                    native_height_px=native_height_px,
                )
            )
        return renders
    finally:
        doc.close()


def pixel_bbox_to_pdf_bottom_left(
    x_px: float,
    y_px: float,
    width_px: float,
    height_px: float,
    *,
    page_width_pt: float,
    page_height_pt: float,
    image_width_px: int,
    image_height_px: int,
) -> tuple[float, float, float, float]:
    """Convert a top-left pixel bbox to bottom-left PDF points.

    Returns:
        (pdf_x, pdf_y, width_pt, height_pt)
    """
    if image_width_px <= 0 or image_height_px <= 0:
        raise ValueError("image dimensions must be positive")

    scale_x = page_width_pt / image_width_px
    scale_y = page_height_pt / image_height_px
    width_pt = width_px * scale_x
    height_pt = height_px * scale_y
    pdf_x = x_px * scale_x
    pdf_y = page_height_pt - (y_px * scale_y + height_pt)
    return pdf_x, pdf_y, width_pt, height_pt


def _clamp_pdf_rect(
    x: float,
    y: float,
    width: float,
    height: float,
    page_w: float,
    page_h: float,
) -> tuple[float, float, float, float]:
    """Clamp a bottom-left PDF rectangle to page bounds (deterministic)."""
    width = max(1.0, width)
    height = max(1.0, height)
    x = max(0.0, min(x, page_w - width - DEFAULT_PAGE_MARGIN))
    y = max(0.0, min(y, page_h - height - DEFAULT_PAGE_MARGIN))
    return _round_pt(x), _round_pt(y), _round_pt(width), _round_pt(height)


def normalize_page_index(raw_page: int | None, page_count: int) -> int:
    """Clamp a 0-indexed page value to the valid range."""
    if raw_page is None:
        return 0
    return max(0, min(int(raw_page), page_count - 1))


def _page_render_for(
    page_renders: list[PageRender],
    page_idx: int,
) -> PageRender:
    if 0 <= page_idx < len(page_renders):
        return page_renders[page_idx]
    if page_renders:
        return page_renders[0]
    return PageRender(
        page_index=0,
        image_png=b"",
        width_px=1,
        height_px=1,
        width_pt=PDF_LETTER_WIDTH,
        height_pt=PDF_LETTER_HEIGHT,
        dpi=OVERLAY_AI_RENDER_DPI,
    )


def normalize_detected_overlay(
    detected: DetectedOverlayConfig,
    page_renders: list[PageRender],
    *,
    page_geometries: list[dict[str, float]] | None = None,
) -> tuple[dict, dict]:
    """Convert pixel-space AI output to stored PDF-point overlay_config."""
    page_count = max(len(page_renders), detected.page_count, 1)
    if page_geometries is None:
        page_geometries = [
            {
                "width": r.width_pt,
                "height": r.height_pt,
                "origin_x": r.origin_x_pt,
                "origin_y": r.origin_y_pt,
            }
            for r in page_renders
        ]

    field_summary: dict[str, int] = {}

    def record_page(page_idx: int) -> None:
        key = str(page_idx)
        field_summary[key] = field_summary.get(key, 0) + 1

    fields_out: dict[str, dict] = {}
    for field_id, raw_cfg in detected.fields.items():
        cfg = _cfg_to_dict(raw_cfg)
        page_idx = normalize_page_index(cfg.get("page"), page_count)
        render = _page_render_for(page_renders, page_idx)

        pdf_x, pdf_y, width_pt, height_pt = pixel_bbox_to_pdf_bottom_left(
            float(cfg["x"]),
            float(cfg["y"]),
            float(cfg["width"]),
            float(cfg["height"]),
            page_width_pt=render.width_pt,
            page_height_pt=render.height_pt,
            image_width_px=render.width_px,
            image_height_px=render.height_px,
        )
        max_lines = max(1, int(cfg.get("max_lines") or 1))
        line_height = _round_pt(height_pt / max_lines)
        font_size = round(max(6.0, line_height / 1.4), 1)
        max_width = max(MIN_TEXT_MAX_WIDTH, width_pt)
        pdf_x, pdf_y, max_width, bbox_height = _clamp_pdf_rect(
            pdf_x, pdf_y, max_width, height_pt, render.width_pt, render.height_pt
        )

        out: dict[str, Any] = {
            "page": page_idx,
            "x": pdf_x,
            "y": pdf_y,
            "font_size": font_size,
            "max_width": max_width,
            "max_lines": max_lines,
            "line_height": line_height,
            "bbox_height": bbox_height,
        }
        if cfg.get("signer_role"):
            out["signer_role"] = str(cfg["signer_role"])
        fields_out[field_id] = out
        record_page(page_idx)

    checkboxes_out: dict[str, dict] = {}
    for field_id, raw_cfg in detected.checkboxes.items():
        cfg = _cfg_to_dict(raw_cfg)
        page_idx = normalize_page_index(cfg.get("page"), page_count)
        render = _page_render_for(page_renders, page_idx)

        # Use a square pixel bbox so pdf_y matches the rendered checkbox size.
        chk_w_px = float(cfg["width"])
        chk_h_px = float(cfg["height"])
        size_px = min(chk_w_px, chk_h_px)
        pdf_x, pdf_y, width_pt, height_pt = pixel_bbox_to_pdf_bottom_left(
            float(cfg["x"]),
            float(cfg["y"]),
            size_px,
            size_px,
            page_width_pt=render.width_pt,
            page_height_pt=render.height_pt,
            image_width_px=render.width_px,
            image_height_px=render.height_px,
        )
        size = max(MIN_CHECKBOX_SIZE, min(MAX_CHECKBOX_SIZE, min(width_pt, height_pt)))
        pdf_x, pdf_y, size, _ = _clamp_pdf_rect(
            pdf_x, pdf_y, size, size, render.width_pt, render.height_pt
        )

        out = {"page": page_idx, "x": pdf_x, "y": pdf_y, "size": size}
        if cfg.get("signer_role"):
            out["signer_role"] = str(cfg["signer_role"])
        checkboxes_out[field_id] = out
        record_page(page_idx)

    signatures_out: dict[str, dict] = {}
    for field_id, raw_cfg in detected.signatures.items():
        cfg = _cfg_to_dict(raw_cfg)
        page_idx = normalize_page_index(cfg.get("page"), page_count)
        render = _page_render_for(page_renders, page_idx)

        pdf_x, pdf_y, width_pt, height_pt = pixel_bbox_to_pdf_bottom_left(
            float(cfg["x"]),
            float(cfg["y"]),
            float(cfg["width"]),
            float(cfg["height"]),
            page_width_pt=render.width_pt,
            page_height_pt=render.height_pt,
            image_width_px=render.width_px,
            image_height_px=render.height_px,
        )
        width_pt = max(40.0, width_pt)
        height_pt = max(20.0, height_pt)
        pdf_x, pdf_y, width_pt, height_pt = _clamp_pdf_rect(
            pdf_x, pdf_y, width_pt, height_pt, render.width_pt, render.height_pt
        )

        out = {
            "page": page_idx,
            "x": pdf_x,
            "y": pdf_y,
            "width": width_pt,
            "height": height_pt,
        }
        if cfg.get("signer_role"):
            out["signer_role"] = str(cfg["signer_role"])
        signatures_out[field_id] = out
        record_page(page_idx)

    overlay_config = {
        "page_count": page_count,
        "fields": fields_out,
        "checkboxes": checkboxes_out,
        "signatures": signatures_out,
    }

    meta = {
        "field_summary": field_summary,
        "render_dpi": page_renders[0].dpi if page_renders else OVERLAY_AI_RENDER_DPI,
        "page_dimensions": [
            {
                "width": g["width"],
                "height": g["height"],
                "origin_x": g["origin_x"],
                "origin_y": g["origin_y"],
            }
            for g in page_geometries
        ],
        "page_image_dimensions": [
            {
                "page": r.page_index,
                "width_px": r.width_px,
                "height_px": r.height_px,
                "native_width_px": r.native_width_px or r.width_px,
                "native_height_px": r.native_height_px or r.height_px,
                "width_pt": r.width_pt,
                "height_pt": r.height_pt,
            }
            for r in page_renders
        ],
    }

    return overlay_config, meta


def _raw_ai_sample(detected: DetectedOverlayConfig, limit: int = 8) -> dict:
    """Compact snapshot of raw model output for diagnostics."""
    sample: dict[str, list[dict]] = {}
    for section_name, section in (
        ("fields", detected.fields),
        ("checkboxes", detected.checkboxes),
        ("signatures", detected.signatures),
    ):
        rows: list[dict] = []
        for field_id, raw_cfg in list(section.items())[:limit]:
            cfg = _cfg_to_dict(raw_cfg)
            rows.append(
                {
                    "id": field_id,
                    "page": cfg.get("page"),
                    "x": cfg.get("x"),
                    "y": cfg.get("y"),
                    "width": cfg.get("width"),
                    "height": cfg.get("height"),
                }
            )
        if rows:
            sample[section_name] = rows
    return sample


def _format_page_image_hints(page_renders: list[PageRender]) -> str:
    lines = [
        (
            f"Page {r.page_index} (0-indexed): image {r.width_px}×{r.height_px} px, "
            f"PDF {r.width_pt:.0f}×{r.height_pt:.0f} pt, rendered at {r.dpi} DPI"
        )
        for r in page_renders
    ]
    return (
        f"\n\nThis document has {len(page_renders)} page image(s).\n"
        + "\n".join(lines)
        + "\n\nReport all bounding boxes in the pixel coordinate system of the "
        "matching page image (top-left origin)."
    )


async def detect_overlay_fields(
    pdf_bytes: bytes,
    fields_definition: dict | None = None,
) -> tuple[dict, int, int, dict]:
    """Analyze a PDF and detect form fields using vision-grounded AI.

    Args:
        pdf_bytes: Raw PDF file bytes
        fields_definition: Optional fields_definition with field IDs/labels as context

    Returns:
        A 4-tuple of overlay_config, input_tokens, output_tokens, metadata
    """
    import asyncio

    from src.settings import get_settings

    settings = get_settings()

    anthropic_api_key = _resolve_anthropic_api_key(settings)
    if not anthropic_api_key:
        raise RuntimeError(
            "Anthropic API key is not configured. "
            "Set APP_ANTHROPIC_API_KEY or include anthropic_api_key in APP_AGENTS_CONFIG."
        )

    max_pages = settings.MAX_AI_DETECT_PAGES
    pdf_page_count = count_pdf_pages(pdf_bytes)
    if pdf_page_count > max_pages:
        logger.warning(
            "overlay_ai_page_limit_exceeded",
            page_count=pdf_page_count,
            max_pages=max_pages,
        )
        raise OverlayAiPageLimitExceeded(pdf_page_count, max_pages)

    page_renders = await asyncio.to_thread(
        render_pdf_pages_to_png,
        pdf_bytes,
        dpi=OVERLAY_AI_RENDER_DPI,
        max_pages=max_pages,
    )
    page_geometries = [
        {
            "width": r.width_pt,
            "height": r.height_pt,
            "origin_x": r.origin_x_pt,
            "origin_y": r.origin_y_pt,
        }
        for r in page_renders
    ]

    agent = _get_agent(anthropic_api_key)

    user_parts: list = []
    for render in page_renders:
        user_parts.append(
            f"--- Page {render.page_index} (0-indexed) — "
            f"{render.width_px}×{render.height_px} pixels ---"
        )
        user_parts.append(
            BinaryContent(data=render.image_png, media_type="image/png"),
        )

    prompt_text = (
        "Detect every visually identifiable fillable field, checkbox square, and "
        "signature area on the page images above."
        + _format_page_image_hints(page_renders)
        + "\n\nOutput pixel bounding boxes only. Omit any field you cannot see."
    )

    if fields_definition:
        field_hints = _extract_field_hints(fields_definition)
        if field_hints:
            prompt_text += (
                f"\n\nExpected field IDs and labels for reference:\n{field_hints}"
                "\n\nUse these field IDs only when a visible fill area clearly matches."
            )

    user_parts.append(prompt_text)

    logger.info(
        "overlay_ai_detect_start",
        pdf_size_bytes=len(pdf_bytes),
        pdf_page_count=pdf_page_count,
        render_dpi=OVERLAY_AI_RENDER_DPI,
        has_fields_definition=fields_definition is not None,
        model=OVERLAY_AI_MODEL_SPEC,
    )

    result = await agent.run(user_parts)
    detected: DetectedOverlayConfig = result.output

    raw_sample = _raw_ai_sample(detected)
    logger.info("overlay_ai_raw_sample", raw_sample=raw_sample)

    overlay_config, meta = normalize_detected_overlay(
        detected,
        page_renders,
        page_geometries=page_geometries,
    )
    overlay_config = enrich_overlay_from_field_defs(overlay_config, fields_definition)
    field_definition_suggestions = build_field_definition_suggestions(
        detected,
        fields_definition,
    )
    meta["field_definition_suggestions"] = field_definition_suggestions
    meta["raw_ai_sample"] = raw_sample

    overlay_config["page_count"] = max(
        pdf_page_count,
        overlay_config.get("page_count", 1),
        detected.page_count,
    )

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
        page_count=overlay_config["page_count"],
        fields_count=len(overlay_config.get("fields", {})),
        checkboxes_count=len(overlay_config.get("checkboxes", {})),
        signatures_count=len(overlay_config.get("signatures", {})),
        field_summary=meta.get("field_summary"),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return overlay_config, input_tokens, output_tokens, meta


def enrich_overlay_from_field_defs(
    overlay_config: dict,
    fields_definition: dict | None,
) -> dict:
    """Merge signer_role from fields_definition and heuristics when missing."""
    if not fields_definition:
        return overlay_config

    meta_by_id = _build_field_meta_index(fields_definition)
    signer_roles = _extract_signer_role_ids(fields_definition)

    for section in ("fields", "checkboxes", "signatures"):
        for field_id, cfg in (overlay_config.get(section) or {}).items():
            if cfg.get("signer_role"):
                continue
            meta = meta_by_id.get(field_id)
            if not meta and section == "checkboxes" and "::" in field_id:
                group_id = field_id.split("::", 1)[0]
                meta = meta_by_id.get(group_id)
            if meta and meta.get("signer_role"):
                cfg["signer_role"] = meta["signer_role"]
                continue
            inferred = _infer_signer_role(field_id, signer_roles)
            if inferred:
                cfg["signer_role"] = inferred

    return overlay_config


_VALID_AUTO_FILL_KEYS = frozenset(
    {
        "company.name",
        "company.usdot",
        "company.mc_number",
        "company.fullAddress",
        "company.address",
        "company.city",
        "company.state",
        "company.zip",
        "driver.fullName",
        "driver.firstName",
        "driver.lastName",
        "driver.email",
        "driver.phone",
        "driver.dateOfBirth",
        "driver.licenseNumber",
        "driver.licenseState",
        "driver.fullAddress",
        "driver.address",
        "driver.city",
        "driver.state",
        "driver.zip",
        "vehicle.unitNumber",
        "vehicle.vin",
        "vehicle.make",
        "vehicle.model",
        "vehicle.year",
        "date.today",
        "agreement.title",
        "agreement.effectiveDate",
        "agreement.signatureDate",
    }
)

_AUTO_FILL_BY_FIELD_SUFFIX: list[tuple[str, str]] = [
    ("_full_name", "driver.fullName"),
    ("_first_name", "driver.firstName"),
    ("_last_name", "driver.lastName"),
    ("_email", "driver.email"),
    ("_phone", "driver.phone"),
    ("_dob", "driver.dateOfBirth"),
    ("_date_of_birth", "driver.dateOfBirth"),
    ("_license_number", "driver.licenseNumber"),
    ("_license_state", "driver.licenseState"),
    ("_address", "driver.address"),
    ("_city", "driver.city"),
    ("_state", "driver.state"),
    ("_zip", "driver.zip"),
    ("_usdot", "company.usdot"),
    ("_mc_number", "company.mc_number"),
    ("_company_name", "company.name"),
    ("_vin", "vehicle.vin"),
    ("_unit_number", "vehicle.unitNumber"),
    ("_make", "vehicle.make"),
    ("_model", "vehicle.model"),
    ("_year", "vehicle.year"),
    ("_signature_date", "agreement.signatureDate"),
    ("_sign_date", "agreement.signatureDate"),
    ("_date", "date.today"),
    ("_today", "date.today"),
]


def _extract_signer_role_ids(fields_definition: dict | None) -> list[str]:
    if not fields_definition:
        return []
    roles: list[str] = []
    for role in fields_definition.get("signer_roles", []) or []:
        if isinstance(role, dict) and role.get("role"):
            roles.append(str(role["role"]))
    return roles


def _infer_signer_role(field_id: str, signer_roles: list[str]) -> str | None:
    """Guess signer role from field id patterns like driver_name or driver_signature."""
    if not signer_roles:
        return None
    base = field_id.split("::", 1)[0].lower()
    if base.endswith("_signature"):
        role = base[: -len("_signature")]
        if role in signer_roles:
            return role
    for role in signer_roles:
        role_lower = role.lower()
        if base == role_lower or base.startswith(f"{role_lower}_"):
            return role
    return None


def _infer_auto_fill(field_id: str) -> str | None:
    """Guess auto_fill key from common field id naming patterns."""
    base = field_id.split("::", 1)[0].lower()
    if base.endswith("_signature"):
        return None
    for suffix, key in _AUTO_FILL_BY_FIELD_SUFFIX:
        if base.endswith(suffix) or base == suffix.lstrip("_"):
            if key in _VALID_AUTO_FILL_KEYS:
                return key
    if "date" in base and ("sign" in base or "signature" in base):
        return "agreement.signatureDate"
    if base in ("date", "today", "sign_date", "signature_date"):
        return "date.today"
    return None


def _sanitize_auto_fill(value: str | None) -> str | None:
    if not value:
        return None
    key = str(value).strip()
    return key if key in _VALID_AUTO_FILL_KEYS else None


def build_field_definition_suggestions(
    detected: DetectedOverlayConfig,
    fields_definition: dict | None = None,
) -> dict[str, dict[str, str]]:
    """Build per-field definition metadata from AI output and hints."""
    meta_by_id = _build_field_meta_index(fields_definition) if fields_definition else {}
    signer_roles = _extract_signer_role_ids(fields_definition)
    suggestions: dict[str, dict[str, str]] = {}

    def merge_entry(field_id: str, cfg: dict, *, is_signature: bool = False) -> None:
        if "::" in field_id:
            return
        entry: dict[str, str] = {}
        meta = meta_by_id.get(field_id)

        label = cfg.get("label") or (meta or {}).get("label")
        if label:
            entry["label"] = str(label)

        placeholder = cfg.get("placeholder")
        if placeholder:
            entry["placeholder"] = str(placeholder)
        elif not is_signature:
            base = field_id.split("::", 1)[0].lower()
            if "date" in base or base.endswith("_dob"):
                entry["placeholder"] = "MM/DD/YYYY"
            elif "vin" in base:
                entry["placeholder"] = "Enter 17-character VIN"
            elif base.endswith("_state") or base == "state":
                entry["placeholder"] = "Select state"

        description = cfg.get("description")
        if description:
            entry["description"] = str(description)
        elif is_signature:
            entry["description"] = "Sign using your finger or mouse"
        elif "date" in field_id.lower():
            entry["description"] = "Enter the date in MM/DD/YYYY format"

        signer = cfg.get("signer_role") or (meta or {}).get("signer_role")
        if not signer:
            signer = _infer_signer_role(field_id, signer_roles)
        if signer:
            entry["signer_role"] = str(signer)

        auto_fill = _sanitize_auto_fill(
            cfg.get("auto_fill") or (meta or {}).get("auto_fill")
        )
        if not auto_fill:
            auto_fill = _infer_auto_fill(field_id)
        if auto_fill:
            entry["auto_fill"] = auto_fill

        if entry:
            suggestions[field_id] = entry

    def merge_radio_group(group_id: str, cfg: dict) -> None:
        meta = meta_by_id.get(group_id)
        entry: dict[str, str] = {}
        if cfg.get("label") or (meta or {}).get("label"):
            entry["label"] = str(cfg.get("label") or meta["label"])
        if cfg.get("description"):
            entry["description"] = str(cfg["description"])
        signer = cfg.get("signer_role") or (meta or {}).get("signer_role")
        if not signer:
            signer = _infer_signer_role(group_id, signer_roles)
        if signer:
            entry["signer_role"] = str(signer)
        if entry:
            suggestions[group_id] = entry

    for field_id, raw_cfg in detected.fields.items():
        merge_entry(field_id, _cfg_to_dict(raw_cfg))

    seen_radio_groups: set[str] = set()
    for field_id, raw_cfg in detected.checkboxes.items():
        cfg = _cfg_to_dict(raw_cfg)
        if "::" in field_id:
            group_id = field_id.split("::", 1)[0]
            if group_id not in seen_radio_groups:
                seen_radio_groups.add(group_id)
                merge_radio_group(group_id, cfg)
            continue
        merge_entry(field_id, cfg)

    for field_id, raw_cfg in detected.signatures.items():
        merge_entry(field_id, _cfg_to_dict(raw_cfg), is_signature=True)

    return suggestions


def _build_field_meta_index(fields_definition: dict) -> dict[str, dict]:
    """Index field-definition metadata by id for overlay enrichment."""
    index: dict[str, dict] = {}
    for section in fields_definition.get("sections", []) or []:
        for field in section.get("fields", []) or []:
            if isinstance(field, dict) and field.get("id"):
                index[field["id"]] = field
    for field in fields_definition.get("fields", []) or []:
        if isinstance(field, dict) and field.get("id"):
            index[field["id"]] = field
    for role in fields_definition.get("signer_roles", []) or []:
        if not isinstance(role, dict):
            continue
        role_id = role.get("role")
        if role_id:
            index[f"{role_id}_signature"] = {
                "id": f"{role_id}_signature",
                "type": "signature",
                "signer_role": role_id,
                "label": f"{role.get('label', role_id)} signature",
            }
    return index


def _extract_field_hints(fields_definition: dict) -> str:
    """Extract a readable summary of field IDs and labels from fields_definition."""
    lines: list[str] = []

    def append_field(field: dict) -> None:
        field_id = field.get("id", "")
        if not field_id:
            return
        label = field.get("label", "")
        field_type = field.get("type", "text")
        parts = [f"  - {field_id} ({field_type}): {label}"]
        if field.get("signer_role"):
            parts.append(f"signer={field['signer_role']}")
        if field.get("auto_fill"):
            parts.append(f"auto_fill={field['auto_fill']}")
        if field.get("placeholder"):
            parts.append(f'placeholder="{field["placeholder"]}"')
        if field.get("description"):
            parts.append(f'description="{field["description"]}"')
        if field.get("required"):
            parts.append("required")
        if field.get("options"):
            opts = ", ".join(str(o) for o in field["options"][:6])
            parts.append(f"options=[{opts}]")
            if field.get("type") == "radio":
                parts.append(
                    f"radio_ids=[{', '.join(f'{field_id}::{o}' for o in field['options'][:6])}]"
                )
        lines.append(" ".join(parts))

    for section in fields_definition.get("sections", []):
        for field in section.get("fields", []):
            if isinstance(field, dict):
                append_field(field)

    for field in fields_definition.get("fields", []) or []:
        if isinstance(field, dict):
            append_field(field)

    for role in fields_definition.get("signer_roles", []):
        role_id = role.get("role", "")
        role_label = role.get("label", "")
        if role_id:
            lines.append(
                f"  - {role_id}_signature (signature): {role_label} signature "
                f"[signer={role_id}]"
            )

    signer_role_ids = _extract_signer_role_ids(fields_definition)
    if signer_role_ids:
        header = ["Signer roles (use these exact role ids for signer_role):"]
        header.extend(f"  - {role_id}" for role_id in signer_role_ids)
        header.append("")
        lines = header + lines

    if not lines:
        try:
            return json.dumps(fields_definition, indent=2)[:2000]
        except Exception:
            return ""

    return "\n".join(lines)
