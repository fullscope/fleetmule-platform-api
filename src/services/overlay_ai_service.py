"""AI-powered overlay config detection for PDF eSign templates."""

import json
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import structlog
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from src.services.esign_auto_fill_catalog import (
    format_auto_fill_prompt_section,
    resolve_auto_fill,
)

logger = structlog.get_logger(__name__)

MAX_AI_DETECT_PDF_BYTES = 20 * 1024 * 1024  # 20 MB
DEFAULT_MAX_AI_DETECT_PAGES = 50
DEFAULT_AI_DETECT_PAGES_PER_BATCH = 2
DEFAULT_AI_DETECT_MAX_OUTPUT_TOKENS = 16384
# Hung Claude call: fail those pages and keep going (do not kill the job).
AI_DETECT_BATCH_TIMEOUT_SECONDS = 90.0
# Vision-loop + normalize budget after page rasters exist. Must stay under
# overlay_ai_detect's Celery soft limit with headroom for S3 + Redis writes.
#
# Also bounded by two things outside this module:
#   * this task has no `task_routes` entry, so it runs on the default `celery`
#     queue that prod serves at --concurrency=2. Occupying both slots stalls
#     every other background job, including the 60s scheduled-task heartbeat.
#   * the web client gives up polling at 15 min (AI_DETECT_POLL_MAX_MS) and
#     discards the job id, so anything past that is spend the user never sees.
# 13 min keeps us inside both. Over-long PDFs now return *partial* results via
# the per-batch timeout rather than dying at the soft limit, so this is a
# smaller regression than it looks. Raising it needs a dedicated queue + worker.
AI_DETECT_DEADLINE_SECONDS = 780.0
OVERLAY_AI_MODEL = "claude-sonnet-4-5"
OVERLAY_AI_MODEL_SPEC = f"anthropic:{OVERLAY_AI_MODEL}"
OVERLAY_AI_RENDER_DPI = 150
# Claude standard-tier vision limits (see Anthropic vision-coordinates docs).
OVERLAY_AI_VISION_MAX_LONG_EDGE = 1568
OVERLAY_AI_VISION_MAX_TOKENS = 1568

# PDF geometry defaults (US Letter) — used when metadata cannot be read.
PDF_LETTER_WIDTH = 612.0
PDF_LETTER_HEIGHT = 792.0
MIN_CHECKBOX_SIZE = 8.0
MAX_CHECKBOX_SIZE = 20.0
PDF_COORD_DECIMALS = 2


_PROMPT_VERSION = 19  # Y ruler on page PNG; underline_y / y_ratio from ticks

# Detection engines (settings.ESIGN_DETECT_ENGINE).
ENGINE_CLAUDE = "claude"
ENGINE_EXTEND_HYBRID = "extend_hybrid"

MIN_TEXT_BBOX_HEIGHT_PX = 20.0
MIN_SIGNATURE_BBOX_HEIGHT_PX = 36.0
# Typing-line height relative to detected/min bbox and font size.
_TEXT_LINE_HEIGHT_RATIO = 1.2
_MIN_TEXT_FONT_SIZE_PT = 10.0
FIELD_META_KEYS = ("label", "placeholder", "description", "auto_fill", "signer_role")

OverlayAiProgressCallback = Callable[[dict[str, Any]], Awaitable[None]]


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


def get_ai_detect_pages_per_batch() -> int:
    """Return pages per Claude vision batch for overlay AI detection."""
    from src.settings import get_settings

    return _coerce_positive_int(
        getattr(get_settings(), "AI_DETECT_PAGES_PER_BATCH", None),
        DEFAULT_AI_DETECT_PAGES_PER_BATCH,
    )


def get_ai_detect_max_output_tokens() -> int:
    """Return max output tokens per Detect Fields vision batch."""
    from src.settings import get_settings

    return _coerce_positive_int(
        getattr(get_settings(), "AI_DETECT_MAX_OUTPUT_TOKENS", None),
        DEFAULT_AI_DETECT_MAX_OUTPUT_TOKENS,
        minimum=4096,
    )


def _coerce_positive_int(
    value: Any,
    default: int,
    *,
    minimum: int = 1,
) -> int:
    """Coerce settings values to a positive int with a safe default."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if parsed < minimum:
        return default
    return parsed


def get_detect_engine(settings: Any = None) -> str:
    """Return the configured detection engine ("claude" or "extend_hybrid").

    Unknown values clamp to ``claude`` so a typo in the env can never route
    real traffic at an engine that does not exist.
    """
    if settings is None:
        from src.settings import get_settings

        settings = get_settings()
    engine = getattr(settings, "ESIGN_DETECT_ENGINE", ENGINE_CLAUDE)
    return (
        str(engine)
        if engine in (ENGINE_CLAUDE, ENGINE_EXTEND_HYBRID)
        else ENGINE_CLAUDE
    )


def get_overlay_ai_config() -> dict[str, Any]:
    """Return overlay AI runtime limits for API clients."""
    return {
        "max_ai_detect_pages": get_max_ai_detect_pages(),
        "ai_detect_pages_per_batch": get_ai_detect_pages_per_batch(),
        "engine": get_detect_engine(),
    }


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
    native_png: bytes = b""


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


Y_RULER_COLOR = (220, 32, 32)
Y_RULER_TICK_PX = 50
Y_RULER_LABEL_PX = 100


def _y_ruler_font(size: int = 10):
    """Return a small bitmap-capable font for ruler labels."""
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_y_ruler_on_page_image(image: Any) -> Any:
    """Paint a red pixel-Y scale on the left and right edges.

    Claude estimates vertical position; numbered ticks on the image it sees
    let it *read* y instead of guessing the section. Does not change size.
    """
    from PIL import ImageDraw

    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    width, height = overlay.size
    font = _y_ruler_font(10)
    major = Y_RULER_LABEL_PX
    minor = Y_RULER_TICK_PX
    for y in range(0, height, minor):
        is_major = y % major == 0
        tick_len = 16 if is_major else 8
        draw.line([(0, y), (tick_len, y)], fill=Y_RULER_COLOR, width=2)
        draw.line(
            [(width - 1, y), (width - 1 - tick_len, y)],
            fill=Y_RULER_COLOR,
            width=2,
        )
        if is_major and y + 12 < height:
            label = str(y)
            draw.text((tick_len + 1, y + 1), label, fill=Y_RULER_COLOR, font=font)
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
            except Exception:
                text_w = 6 * len(label)
            draw.text(
                (width - tick_len - 2 - text_w, y + 1),
                label,
                fill=Y_RULER_COLOR,
                font=font,
            )
    return overlay


def _anchor_bbox_to_underline_row(
    cfg: dict[str, Any],
    image_height_px: int,
) -> dict[str, Any]:
    """Set box y from Claude's ruler reading (underline_y or y_ratio)."""
    height = float(cfg.get("height") or 0)
    if height <= 0 or image_height_px <= 0:
        return cfg
    underline = cfg.get("underline_y")
    y_ratio = cfg.get("y_ratio")
    if underline is None and y_ratio is not None:
        ratio = float(y_ratio)
        if 0.0 <= ratio <= 1.5:
            underline = ratio * float(image_height_px)
    if underline is None:
        return cfg
    underline = max(0.0, min(float(underline), float(image_height_px)))
    new_y = underline - height
    if new_y < 0:
        new_y = 0.0
    return {**cfg, "y": new_y}


def _png_bytes_from_image(image: Any) -> bytes:
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


class DetectedPixelBBox(BaseModel):
    """Top-left pixel bounding box on a rasterized page image."""

    page: int = Field(ge=0)
    x: float = Field(ge=0, description="Top-left X in image pixels")
    y: float = Field(ge=0, description="Top-left Y in image pixels")
    width: float = Field(gt=0, description="Box width in image pixels")
    height: float = Field(gt=0, description="Box height in image pixels")
    underline_y: float | None = Field(
        default=None,
        ge=0,
        description="Pixel row of the printed underline, read from the red Y ruler",
    )
    y_ratio: float | None = Field(
        default=None,
        description="underline_y / image_height (0-1), must match the ruler",
    )
    label: str | None = Field(
        default=None,
        description="Human-readable field label from printed form text",
    )
    placeholder: str | None = Field(
        default=None,
        description="Short format example shown inside the field while empty",
    )
    description: str | None = Field(
        default=None,
        description="Help text explaining what to enter",
    )
    auto_fill: str | None = Field(
        default=None,
        description="Auto-fill key such as driver.fullName or date.today",
    )
    signer_role: str | None = Field(
        default=None,
        description="Signer role id that should complete this field",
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


_OVERLAY_DETECTION_SYSTEM_PROMPT_TEMPLATE = """You are an expert at visually analyzing form page images and detecting fillable areas with pixel-accurate bounding boxes.

You will receive one PNG image per PDF page (a batch of pages from a larger PDF is possible). Each image is labeled with its 0-indexed page number and exact pixel dimensions.

## Hard rules (mandatory)

- Coordinates MUST be measured from the visible pixels in the provided images ONLY.
- Output bounding boxes in **image pixel space** with a **top-left origin** (x increases right, y increases down).
- Every field MUST include: `page`, `x`, `y`, `width`, `height` (all in pixels).
- **DO NOT** output PDF points or guessed layout positions.
- **x and width MUST tightly match** the visible underline / underscore / box / blank span (left edge and right edge of the ink or clear blank). Count the pixels — do not round to a “typical” form width.
- **Y comes from the red ruler, not from estimating the section.** Each page image has red tick marks and numbers on the left and right edges. Those numbers are pixel rows of THIS image (0 = top). Read the red number at the printed underline (interpolate between 50-px ticks). That number is `underline_y`. Also set `y_ratio` = underline_y / image_height (0–1, three decimals). Then set box `y` = underline_y − height so the underline sits on the **bottom edge** of the box.
- Do **not** detect the red ticks or numbers as form fields. They are a measuring scale only.
- Never place a field on a heading or paragraph just because it shares words with the field label. The box must cover the fill-in blank / underline in its actual section.
- Use **integer pixel** x, y, width, height (no fractions). x≥0, y≥0, x+width ≤ image width, y+height ≤ image height.
- Measure carefully — small x/y/width errors are unacceptable. Prefer a tight box over a loose padded box.
- If a fillable area cannot be visually located in the image, **omit it** — do not guess.
- Use the absolute 0-indexed `page` number from each image label (do not renumber within a batch).

## Field categories

1. **Text fields** (`fields`): underlines, boxes, and blanks for typed entry
   - Draw the box around the fillable ink area (underline span, underscore run, or empty box), not the printed label. x is the left end of the ink; width is the full ink length.
   - Also detect these when present:
     - sequences of underscore characters (`____`, `_______`)
     - thin or short horizontal underline strokes (including day/month/year date blanks)
     - long underscore lines after labels like `DATE:`, `Contractor Initials:`
     - a clear blank gap immediately after a label ending in `:` when the layout shows a fill-in (e.g. `CDL No.:` with empty space)
   - Keep height tight to the line/box (typically ~14–24 px for single-line underlines). Downstream code may expand height for typing — do **not** invent a taller loose box that shifts y.
   - For multi-line areas set `max_lines` to 2–4 and use a taller bounding box that still matches the visible area
   - Do **not** invent fields from ordinary paragraph spacing with no label or fill cue

2. **Checkboxes** (`checkboxes`): small printed hollow squares
   - Box must tightly cover the printed square (same size and position as the square)
   - Detect every empty checkbox square in inspection/checklist grids (e.g. DVIR item lists)
   - Distinguish hollow checkbox squares from filled black bullet squares (bullets are not checkboxes)
   - Radio groups: one entry per option square, ID format `group_id::OptionLabel`
   - **Never set `auto_fill`** on checkboxes or radio options (always omit)

3. **Signatures** (`signatures`): signature lines and sign-here areas
   - Box covers the signature capture region with the signature line near the bottom of the box
   - Lines labeled `By:` / `Signature` / `Contractor Signature` with long underscores → `signatures`
   - Printed-name / date / initials lines go in `fields`, not `signatures`
   - Keep x/width aligned to the visible signature line; do not over-widen

## Output requirements (every detected field)

- **field_id**: descriptive snake_case; prefer IDs from field-definition hints when they visually match
- **page**: 0-indexed page number matching the image label
- **x, y**: top-left corner of the bounding box in **integer pixels** of that page image
- **width, height**: box size in **integer pixels**, measured from visible ink/blank edges
- **label**: concise label from the printed text next to the field (e.g. "Driver License Number", not the field_id)
- **placeholder**: short format example the signer sees inside an empty box — e.g. "(555) 123-4567", "MM/DD/YYYY", "CA"
- **description**: one sentence of help text explaining what to enter and any format rules
- **signer_role**: which signer completes this field (see Signer assignment below)
- **auto_fill**: for **text fields only** (`fields` section) — when the value should come from FleetMule data, use exactly one key from the list below; **never** on checkboxes, radio options, or signatures

## Signer assignment (mandatory when signer_roles hints are provided)

- Every fillable field MUST include **signer_role** set to one of the hinted role ids
- Infer from section headers ("Driver Information" → driver), column labels ("Employee signature" → employee), or proximity
- Signature fields: use id `{{role}}_signature` and set signer_role to that role
- Employer/carrier/company fields (USDOT, MC number, company name, carrier rep) → company or employer role when present
- Driver/applicant/employee personal fields → driver or employee role when present
- When only one signer role is hinted, use it for all fields unless the form clearly has a separate party
- Do not leave signer_role blank when hints list available roles

{auto_fill_section}

## Placeholder vs description

- **placeholder**: brief example format only (what disappears when typing starts)
- **description**: fuller instruction (what the field is for, required format, where to find the info)
- Never use generic text like "Enter text" or "Type here"

## Multi-page / batches

- Analyze every provided page image in this request
- Assign the correct absolute `page` index for each field
- Never place all fields on page 0 when multiple pages have fields
- On checklist pages, emit one checkbox entry per hollow square — do not stop early
- Each page image has its own width×height; never reuse coordinates from another page

## Field-definition hints (when provided)

- Match visible **fill-in blanks** to known field IDs when labels align
- Do not attach a field to a section heading that merely contains similar words
- Preserve hinted signer_role and auto_fill when the visible field matches
- For radio hints with `options=[...]`, emit `field_id::option` checkbox IDs per visible square"""

OVERLAY_DETECTION_SYSTEM_PROMPT = _OVERLAY_DETECTION_SYSTEM_PROMPT_TEMPLATE.format(
    auto_fill_section=format_auto_fill_prompt_section(),
)


_cached_agent: Agent[None, DetectedOverlayConfig] | None = None
_cached_agent_api_key: str | None = None
_cached_prompt_version: int | None = None
_cached_max_output_tokens: int | None = None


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


def _get_agent(
    api_key: str,
    *,
    max_output_tokens: int = DEFAULT_AI_DETECT_MAX_OUTPUT_TOKENS,
) -> Agent[None, DetectedOverlayConfig]:
    """Return a cached Agent instance (avoids re-construction per call)."""
    global _cached_agent, _cached_agent_api_key, _cached_prompt_version  # noqa: PLW0603
    global _cached_max_output_tokens  # noqa: PLW0603
    from pydantic_ai.settings import ModelSettings

    if (
        _cached_agent is None
        or _cached_agent_api_key != api_key
        or _cached_prompt_version != _PROMPT_VERSION
        or _cached_max_output_tokens != max_output_tokens
    ):
        provider = AnthropicProvider(api_key=api_key)
        model = AnthropicModel(OVERLAY_AI_MODEL, provider=provider)
        _cached_agent = Agent(
            model,
            output_type=DetectedOverlayConfig,
            system_prompt=OVERLAY_DETECTION_SYSTEM_PROMPT,
            retries=2,
            model_settings=ModelSettings(max_tokens=max_output_tokens),
        )
        _cached_agent_api_key = api_key
        _cached_prompt_version = _PROMPT_VERSION
        _cached_max_output_tokens = max_output_tokens
    return _cached_agent


def _chunk_page_renders(
    page_renders: list[PageRender],
    pages_per_batch: int,
) -> list[list[PageRender]]:
    """Split rendered pages into sequential vision batches."""
    if pages_per_batch < 1:
        raise ValueError("pages_per_batch must be >= 1")
    if not page_renders:
        return []
    return [
        page_renders[i : i + pages_per_batch]
        for i in range(0, len(page_renders), pages_per_batch)
    ]


def _unique_field_id(existing: set[str], field_id: str, page: int) -> str:
    """Return a non-colliding field id when merging batches."""
    if field_id not in existing:
        return field_id
    candidate = f"{field_id}_p{page}"
    if candidate not in existing:
        return candidate
    n = 2
    while True:
        candidate = f"{field_id}_p{page}_{n}"
        if candidate not in existing:
            return candidate
        n += 1


def field_counts_by_page(detected: DetectedOverlayConfig) -> dict[int, int]:
    """Count detected fields/checkboxes/signatures per 0-indexed page."""
    counts: dict[int, int] = {}
    for section in (detected.fields, detected.checkboxes, detected.signatures):
        for raw_cfg in section.values():
            cfg = _cfg_to_dict(raw_cfg)
            page = int(cfg.get("page") or 0)
            counts[page] = counts.get(page, 0) + 1
    return counts


def _format_page_range(page_indexes: list[int]) -> str:
    """Human-readable 1-indexed page range for progress messages."""
    if not page_indexes:
        return "pages"
    first = page_indexes[0] + 1
    last = page_indexes[-1] + 1
    if first == last:
        return f"page {first}"
    return f"pages {first}–{last}"


async def _emit_progress(
    on_progress: OverlayAiProgressCallback | None,
    event: dict[str, Any],
) -> None:
    if on_progress is None:
        return
    await on_progress(event)


def merge_detected_overlay_configs(
    configs: list[DetectedOverlayConfig],
    *,
    pdf_page_count: int,
) -> DetectedOverlayConfig:
    """Merge per-batch DetectedOverlayConfig results into one document result."""
    if not configs:
        return DetectedOverlayConfig(page_count=max(pdf_page_count, 1))

    merged = DetectedOverlayConfig(page_count=max(pdf_page_count, 1))
    for cfg in configs:
        merged.page_count = max(merged.page_count, cfg.page_count, pdf_page_count)
        for section_name in ("fields", "checkboxes", "signatures"):
            dest: dict = getattr(merged, section_name)
            src: dict = getattr(cfg, section_name)
            existing = set(dest.keys())
            for field_id, field_cfg in src.items():
                cfg_dict = _cfg_to_dict(field_cfg)
                page = int(cfg_dict.get("page") or 0)
                unique_id = _unique_field_id(existing, field_id, page)
                dest[unique_id] = field_cfg
                existing.add(unique_id)
    return merged


def _usage_tokens(result: Any) -> tuple[int, int]:
    """Extract input/output token counts from an agent run result."""
    try:
        usage = result.usage()
        return (
            getattr(usage, "input_tokens", 0) or 0,
            getattr(usage, "output_tokens", 0) or 0,
        )
    except Exception:
        logger.warning("overlay_ai_usage_extract_failed", exc_info=True)
        return 0, 0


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
            crop = page.cropbox
            media = page.mediabox
            geoms.append(
                {
                    "width": float(crop.width),
                    "height": float(crop.height),
                    "origin_x": float(crop.left) - float(media.left),
                    "origin_y": float(crop.bottom) - float(media.bottom),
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


def _rasterize_page_to_ai_png(
    page: Any,
    *,
    width_pt: float,
    height_pt: float,
    dpi: int,
    ai_width_px: int,
    ai_height_px: int,
    draw_ruler: bool = True,
) -> tuple[bytes, int, int, bytes, int, int]:
    """Rasterize one PDF page at native DPI, plus a Claude-sized PNG.

    Native pixels are used to snap AI boxes onto printed underlines. The
    downscaled PNG (with a red Y ruler) is what Claude sees, so returned
    boxes stay 1:1 with ``ai_width_px`` × ``ai_height_px``.

    ``draw_ruler=False`` omits the red Y ruler. The hybrid engine's semantic
    pass never reports coordinates — Extend supplies those — so the ruler is
    pure noise there (and it paints over ink near the page edges).

    pypdfium2 ``page.render()`` already paints the CropBox (``get_size()`` is
    the visible page). Passing CropBox coordinates as extra ``crop`` margins
    double-cuts pages whose MediaBox origin is not (0, 0) and shifts every
    overlay by a constant (the lease form's 7.92pt offset).
    """
    native_scale = dpi / 72 if dpi > 0 else 1.0
    bitmap = page.render(scale=native_scale)
    try:
        from PIL import Image

        native_image = bitmap.to_pil().convert("RGB")
        expected_w = (
            max(1, round(width_pt * native_scale))
            if width_pt > 0
            else native_image.size[0]
        )
        expected_h = (
            max(1, round(height_pt * native_scale))
            if height_pt > 0
            else native_image.size[1]
        )
        if native_image.size != (expected_w, expected_h):
            native_image = native_image.resize(
                (expected_w, expected_h),
                Image.Resampling.LANCZOS,
            )
        native_w, native_h = native_image.size
        native_out = BytesIO()
        native_image.save(native_out, format="PNG")
        native_png = native_out.getvalue()
        if (native_w, native_h) != (ai_width_px, ai_height_px):
            ai_image = native_image.resize(
                (ai_width_px, ai_height_px),
                Image.Resampling.LANCZOS,
            )
        else:
            ai_image = native_image
        if draw_ruler:
            ai_image = draw_y_ruler_on_page_image(ai_image)
        return (
            _png_bytes_from_image(ai_image),
            ai_width_px,
            ai_height_px,
            native_png,
            native_w,
            native_h,
        )
    finally:
        bitmap.close()


def render_pdf_pages_to_png(
    pdf_bytes: bytes,
    *,
    dpi: int = OVERLAY_AI_RENDER_DPI,
    max_pages: int | None = None,
    draw_ruler: bool = True,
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
            (
                png_bytes,
                width_px,
                height_px,
                native_png,
                native_w,
                native_h,
            ) = _rasterize_page_to_ai_png(
                page,
                width_pt=width_pt,
                height_pt=height_pt,
                dpi=dpi,
                ai_width_px=ai_width_px,
                ai_height_px=ai_height_px,
                draw_ruler=draw_ruler,
            )
            if native_w > 0 and native_h > 0:
                native_width_px = native_w
                native_height_px = native_h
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
                    native_png=native_png,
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


def expand_bbox_height_upward(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    min_height: float,
    image_height_px: int,
) -> tuple[float, float, float, float]:
    """Grow a thin top-left bbox upward so the bottom edge stays fixed.

    Used after the model returns ink-tight underline boxes so typing height is
    usable without shifting the field horizontally or away from the line.
    """
    if height >= min_height or width <= 0 or height <= 0:
        return x, y, width, height

    bottom = y + height
    new_height = float(min_height)
    new_y = bottom - new_height
    if new_y < 0:
        new_y = 0.0
        new_height = max(height, min(float(min_height), float(image_height_px)))
    if new_y + new_height > image_height_px:
        new_y = max(0.0, float(image_height_px) - new_height)
        if new_y + new_height > image_height_px:
            new_height = float(image_height_px) - new_y
    return x, new_y, width, max(height, new_height)


def _clamp_pdf_rect(
    x: float,
    y: float,
    width: float,
    height: float,
    page_w: float,
    page_h: float,
) -> tuple[float, float, float, float]:
    """Clamp a bottom-left PDF rectangle to page bounds (deterministic)."""
    x = x if math.isfinite(x) else 0.0
    y = y if math.isfinite(y) else 0.0
    width = width if math.isfinite(width) else 1.0
    height = height if math.isfinite(height) else 1.0
    page_w = page_w if math.isfinite(page_w) else PDF_LETTER_WIDTH
    page_h = page_h if math.isfinite(page_h) else PDF_LETTER_HEIGHT
    width = max(1.0, min(width, page_w))
    height = max(1.0, min(height, page_h))
    x = max(0.0, min(x, max(0.0, page_w - width)))
    y = max(0.0, min(y, max(0.0, page_h - height)))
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


def _snap_raster_for(render: PageRender) -> tuple[int, int, bytes | None]:
    """Pixel grid used for ink-snapping (native DPI when available)."""
    if render.native_png and render.native_width_px > 8 and render.native_height_px > 8:
        return render.native_width_px, render.native_height_px, render.native_png
    if render.image_png and len(render.image_png) > 32:
        return render.width_px, render.height_px, render.image_png
    return render.width_px, render.height_px, None


def _merge_snap_stats(into: dict[str, Any], page_stats: dict[str, Any]) -> None:
    into["rules_found"] = int(into.get("rules_found") or 0) + int(
        page_stats.get("rules_found") or 0
    )
    into["boxes_found"] = int(into.get("boxes_found") or 0) + int(
        page_stats.get("boxes_found") or 0
    )
    into["fields_snapped"] = int(into.get("fields_snapped") or 0) + int(
        page_stats.get("fields_snapped") or 0
    )
    into["fields_total"] = int(into.get("fields_total") or 0) + int(
        page_stats.get("fields_total") or 0
    )
    into["signatures_snapped"] = int(into.get("signatures_snapped") or 0) + int(
        page_stats.get("signatures_snapped") or 0
    )
    into["signatures_total"] = int(into.get("signatures_total") or 0) + int(
        page_stats.get("signatures_total") or 0
    )
    into["checkboxes_snapped"] = int(into.get("checkboxes_snapped") or 0) + int(
        page_stats.get("checkboxes_snapped") or 0
    )
    into["checkboxes_total"] = int(into.get("checkboxes_total") or 0) + int(
        page_stats.get("checkboxes_total") or 0
    )
    into["max_dx"] = max(
        float(into.get("max_dx") or 0), float(page_stats.get("max_dx") or 0)
    )
    into["max_dy"] = max(
        float(into.get("max_dy") or 0), float(page_stats.get("max_dy") or 0)
    )
    into["y_center_fallback"] = int(into.get("y_center_fallback") or 0) + int(
        page_stats.get("y_center_fallback") or 0
    )


def _geometry_snap_detected(
    detected: DetectedOverlayConfig,
    page_renders: list[PageRender],
    page_count: int,
) -> tuple[
    dict[str, dict], dict[str, dict], dict[str, dict], dict[int, tuple[int, int]], dict
]:
    """Scale AI pixel boxes to native DPI and snap x/width to printed ink."""
    from collections import defaultdict

    from src.services.overlay_ai_geometry import (
        scale_pixel_bbox,
        snap_page_fields,
    )

    space: dict[int, tuple[int, int, bytes | None]] = {}
    grouped: dict[str, dict[int, dict[str, dict]]] = {
        "fields": defaultdict(dict),
        "checkboxes": defaultdict(dict),
        "signatures": defaultdict(dict),
    }

    def add_section(section_name: str, section: dict) -> None:
        for field_id, raw_cfg in section.items():
            cfg = _cfg_to_dict(raw_cfg)
            page_idx = normalize_page_index(cfg.get("page"), page_count)
            render = _page_render_for(page_renders, page_idx)
            if page_idx not in space:
                space[page_idx] = _snap_raster_for(render)
            space_w, space_h, _png = space[page_idx]
            if section_name != "checkboxes":
                cfg = _anchor_bbox_to_underline_row(cfg, render.height_px)
            x, y, w, h = scale_pixel_bbox(
                float(cfg["x"]),
                float(cfg["y"]),
                float(cfg["width"]),
                float(cfg["height"]),
                src_w=render.width_px,
                src_h=render.height_px,
                dst_w=space_w,
                dst_h=space_h,
            )
            grouped[section_name][page_idx][field_id] = {
                **cfg,
                "page": page_idx,
                "x": x,
                "y": y,
                "width": w,
                "height": h,
            }

    add_section("fields", detected.fields)
    add_section("checkboxes", detected.checkboxes)
    add_section("signatures", detected.signatures)

    stats: dict[str, Any] = {
        "applied": False,
        "reason": "no_pages",
        "rules_found": 0,
        "boxes_found": 0,
        "fields_snapped": 0,
        "fields_total": 0,
        "signatures_snapped": 0,
        "signatures_total": 0,
        "checkboxes_snapped": 0,
        "checkboxes_total": 0,
        "max_dx": 0.0,
        "max_dy": 0.0,
        "y_center_fallback": 0,
    }
    out_fields: dict[str, dict] = {}
    out_chk: dict[str, dict] = {}
    out_sig: dict[str, dict] = {}
    dims: dict[int, tuple[int, int]] = {}

    page_indexes = sorted(
        set(grouped["fields"]) | set(grouped["checkboxes"]) | set(grouped["signatures"])
    )
    for page_idx in page_indexes:
        space_w, space_h, png = space.get(
            page_idx,
            (1, 1, None),
        )
        dims[page_idx] = (space_w, space_h)
        page_fields = dict(grouped["fields"].get(page_idx, {}))
        page_chk = dict(grouped["checkboxes"].get(page_idx, {}))
        page_sig = dict(grouped["signatures"].get(page_idx, {}))
        if png:
            page_fields, page_chk, page_sig, page_stats = snap_page_fields(
                fields=page_fields,
                checkboxes=page_chk,
                signatures=page_sig,
                png_bytes=png,
                image_width_px=space_w,
                image_height_px=space_h,
            )
            _merge_snap_stats(stats, page_stats)
        else:
            stats["fields_total"] += len(page_fields)
            stats["checkboxes_total"] += len(page_chk)
            stats["signatures_total"] += len(page_sig)
        out_fields.update(page_fields)
        out_chk.update(page_chk)
        out_sig.update(page_sig)

    stats["applied"] = bool(
        stats["fields_snapped"]
        or stats["signatures_snapped"]
        or stats["checkboxes_snapped"]
    )
    if not page_indexes:
        stats["reason"] = "no_fields"
    elif stats["applied"]:
        stats["reason"] = "ink_raster"
    elif int(stats["rules_found"] or 0) or int(stats["boxes_found"] or 0):
        stats["reason"] = "no_confident_match"
    else:
        stats["reason"] = "no_ink_marks"
    return out_fields, out_chk, out_sig, dims, stats


def _passthrough_detected(
    detected: DetectedOverlayConfig,
    page_count: int,
) -> tuple[
    dict[str, dict], dict[str, dict], dict[str, dict], dict[int, tuple[int, int]], dict
]:
    """Return detected boxes verbatim in AI pixel space (no ink snapping).

    Mirrors ``_geometry_snap_detected``'s return shape so ``normalize_detected_
    overlay`` can use either. Empty ``snap_dims`` keeps the caller working in
    each page render's own pixel space, i.e. no rescale to native DPI either.
    """
    out: list[dict[str, dict]] = []
    for section in (detected.fields, detected.checkboxes, detected.signatures):
        converted: dict[str, dict] = {}
        for field_id, raw_cfg in section.items():
            cfg = _cfg_to_dict(raw_cfg)
            cfg["page"] = normalize_page_index(cfg.get("page"), page_count)
            converted[field_id] = cfg
        out.append(converted)
    stats = {"skipped": True, "reason": "snap_disabled"}
    return out[0], out[1], out[2], {}, stats


def normalize_detected_overlay(
    detected: DetectedOverlayConfig,
    page_renders: list[PageRender],
    *,
    page_geometries: list[dict[str, float]] | None = None,
    snap: bool = True,
) -> tuple[dict, dict]:
    """Convert pixel-space AI output to stored PDF-point overlay_config.

    ``snap=False`` skips the ink-snapping pass. The hybrid engine's boxes come
    from Extend and are already pixel-exact, so nudging them onto detected ink
    can only move them off target.
    """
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

    from src.services.overlay_ai_geometry import INK_TOP_Y_KEY, sit_bbox_on_ink_top

    if snap:
        snapped_fields, snapped_chk, snapped_sig, snap_dims, snap_stats = (
            _geometry_snap_detected(detected, page_renders, page_count)
        )
    else:
        snapped_fields, snapped_chk, snapped_sig, snap_dims, snap_stats = (
            _passthrough_detected(detected, page_count)
        )

    def _space_for(page_idx: int, render: PageRender) -> tuple[int, int]:
        if page_idx in snap_dims:
            return snap_dims[page_idx]
        return render.width_px, render.height_px

    def _expand_and_sit(
        cfg: dict[str, Any],
        *,
        min_h: float,
        space_h: int,
    ) -> tuple[float, float, float, float]:
        x_px, y_px, width_px, height_px = expand_bbox_height_upward(
            float(cfg["x"]),
            float(cfg["y"]),
            float(cfg["width"]),
            float(cfg["height"]),
            min_height=min_h,
            image_height_px=space_h,
        )
        ink_top = cfg.get(INK_TOP_Y_KEY)
        if ink_top is None:
            return x_px, y_px, width_px, height_px
        return sit_bbox_on_ink_top(
            x_px,
            y_px,
            width_px,
            height_px,
            float(ink_top),
            image_height_px=space_h,
        )

    fields_out: dict[str, dict] = {}
    for field_id, cfg in snapped_fields.items():
        page_idx = normalize_page_index(cfg.get("page"), page_count)
        render = _page_render_for(page_renders, page_idx)
        space_w, space_h = _space_for(page_idx, render)
        min_h = MIN_TEXT_BBOX_HEIGHT_PX * (space_h / max(render.height_px, 1))

        x_px, y_px, width_px, height_px = _expand_and_sit(
            cfg, min_h=min_h, space_h=space_h
        )

        pdf_x, pdf_y, width_pt, height_pt = pixel_bbox_to_pdf_bottom_left(
            x_px,
            y_px,
            width_px,
            height_px,
            page_width_pt=render.width_pt,
            page_height_pt=render.height_pt,
            image_width_px=space_w,
            image_height_px=space_h,
        )
        max_lines = max(1, int(cfg.get("max_lines") or 1))
        # Snug typing line so designer boxes stay compact on underlines;
        # keep the full detected height as bbox_height for anchor.
        font_size = round(
            max(_MIN_TEXT_FONT_SIZE_PT, height_pt / _TEXT_LINE_HEIGHT_RATIO), 1
        )
        line_height = _round_pt(
            min(height_pt / max_lines, font_size * _TEXT_LINE_HEIGHT_RATIO)
        )
        max_width = max(8.0, width_pt)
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
    for field_id, cfg in snapped_chk.items():
        page_idx = normalize_page_index(cfg.get("page"), page_count)
        render = _page_render_for(page_renders, page_idx)
        space_w, space_h = _space_for(page_idx, render)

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
            image_width_px=space_w,
            image_height_px=space_h,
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
    for field_id, cfg in snapped_sig.items():
        page_idx = normalize_page_index(cfg.get("page"), page_count)
        render = _page_render_for(page_renders, page_idx)
        space_w, space_h = _space_for(page_idx, render)
        min_h = MIN_SIGNATURE_BBOX_HEIGHT_PX * (space_h / max(render.height_px, 1))

        x_px, y_px, width_px, height_px = _expand_and_sit(
            cfg, min_h=min_h, space_h=space_h
        )

        pdf_x, pdf_y, width_pt, height_pt = pixel_bbox_to_pdf_bottom_left(
            x_px,
            y_px,
            width_px,
            height_px,
            page_width_pt=render.width_pt,
            page_height_pt=render.height_pt,
            image_width_px=space_w,
            image_height_px=space_h,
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
        "geometry_version": 2,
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
        "geometry_snap": {
            **snap_stats,
            "max_dx": round(float(snap_stats.get("max_dx") or 0), 2),
            "max_dy": round(float(snap_stats.get("max_dy") or 0), 2),
        },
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
                    "underline_y": cfg.get("underline_y"),
                    "y_ratio": cfg.get("y_ratio"),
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
        f"\n\nThis request includes {len(page_renders)} page image(s).\n"
        + "\n".join(lines)
        + "\n\nReport bounding boxes as integer pixels in THIS image "
        "(top-left origin). Read y from the red ruler ticks (underline_y "
        "and y_ratio = underline_y / image_height). x and width must match "
        "the underline or box ink endpoints; keep underlines on the bottom "
        "edge of text/signature boxes."
    )


def _build_detect_user_parts(
    page_renders: list[PageRender],
    *,
    fields_definition: dict | None,
    batch_index: int,
    batch_count: int,
    pdf_page_count: int,
) -> list:
    """Build the multimodal user message for one vision batch."""
    user_parts: list = []
    for render in page_renders:
        user_parts.append(
            f"--- Page {render.page_index} (0-indexed) — "
            f"image is exactly {render.width_px}×{render.height_px} pixels "
            f"(red Y ruler: 0 at top, {render.height_px} at bottom); "
            f"read underline_y from the red tick numbers ---"
        )
        user_parts.append(
            BinaryContent(data=render.image_png, media_type="image/png"),
        )

    batch_note = ""
    if batch_count > 1:
        batch_note = (
            f"\n\nThis is batch {batch_index + 1} of {batch_count} for a "
            f"{pdf_page_count}-page PDF. Detect fields only on the page images "
            "in this batch. Keep absolute 0-indexed page numbers from the labels. "
            "Do not reuse coordinates across pages."
        )

    prompt_text = (
        "Detect every visually identifiable fillable field, checkbox square, and "
        "signature area on the page images above. Include underscore runs, thin "
        "underline strokes, label+blank gaps after colons, and hollow checkbox "
        "squares. Measure x/y/width/height tightly from visible ink — keep "
        "underline baselines on the bottom edge of text/signature boxes."
        + _format_page_image_hints(page_renders)
        + batch_note
        + "\n\nFor each field output pixel bounding boxes AND metadata: label, "
        "placeholder, description, signer_role, and auto_fill (text fields only). "
        "Omit any field you cannot visually locate."
    )

    if fields_definition:
        field_hints = _extract_field_hints(fields_definition)
        if field_hints:
            prompt_text += (
                f"\n\nExpected field IDs and labels for reference:\n{field_hints}"
                "\n\nUse these field IDs only when a visible fill area clearly matches."
            )

    user_parts.append(prompt_text)
    return user_parts


async def _fail_detect_pages(
    on_progress: OverlayAiProgressCallback | None,
    page_indexes: list[int],
    message: str,
) -> None:
    if not page_indexes:
        return
    await _emit_progress(
        on_progress,
        {
            "stage": "detecting",
            "message": message,
            "page_indexes": page_indexes,
            "page_status": "failed",
            "current_page_index": page_indexes[-1],
        },
    )


class ExtendGeometryUnavailable(Exception):
    """Extend could not supply geometry for this PDF.

    Carries the machine-readable reason recorded as ``detect_meta.
    fallback_reason`` when the engine falls back to the Claude pipeline.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


async def detect_overlay_fields(
    pdf_bytes: bytes,
    fields_definition: dict | None = None,
    *,
    on_progress: OverlayAiProgressCallback | None = None,
    usage: dict[str, int] | None = None,
    engine: str | None = None,
) -> tuple[dict, int, int, dict]:
    """Analyze a PDF and detect form fields, dispatching on the configured engine.

    ``claude`` runs the pure-vision pipeline. ``extend_hybrid`` takes geometry
    from Extend.ai and asks Claude only for e-sign semantics, falling back to
    the Claude pipeline when Extend is unavailable and
    ``ESIGN_DETECT_FALLBACK_TO_CLAUDE`` is set.

    Args:
        pdf_bytes: Raw PDF file bytes
        fields_definition: Optional fields_definition with field IDs/labels as context
        on_progress: Optional callback for per-batch UI progress updates
        usage: Optional dict updated with running ``input_tokens`` /
            ``output_tokens`` after each batch (so failed jobs still record
            partial usage)
        engine: Explicit engine override (bypasses ``ESIGN_DETECT_ENGINE``);
            used by the A/B eval script.

    Returns:
        A 4-tuple of overlay_config, input_tokens, output_tokens, metadata
    """
    from src.settings import get_settings

    settings = get_settings()
    resolved_engine = engine or get_detect_engine(settings)
    fallback_reason: str | None = None

    if resolved_engine == ENGINE_EXTEND_HYBRID:
        try:
            return await _detect_overlay_fields_hybrid(
                pdf_bytes,
                fields_definition,
                on_progress=on_progress,
                usage=usage,
            )
        except ExtendGeometryUnavailable as exc:
            if not getattr(settings, "ESIGN_DETECT_FALLBACK_TO_CLAUDE", True):
                raise
            fallback_reason = exc.reason
            logger.warning(
                "overlay_ai_extend_fallback_to_claude",
                reason=exc.reason,
            )

    (
        overlay_config,
        input_tokens,
        output_tokens,
        meta,
    ) = await _detect_overlay_fields_claude(
        pdf_bytes,
        fields_definition,
        on_progress=on_progress,
        usage=usage,
    )
    meta["engine"] = ENGINE_CLAUDE
    if fallback_reason:
        meta["fallback_reason"] = fallback_reason
    return overlay_config, input_tokens, output_tokens, meta


async def _detect_overlay_fields_claude(
    pdf_bytes: bytes,
    fields_definition: dict | None = None,
    *,
    on_progress: OverlayAiProgressCallback | None = None,
    usage: dict[str, int] | None = None,
) -> tuple[dict, int, int, dict]:
    """Pure-vision pipeline: Claude regresses pixel bboxes from page images.

    Large PDFs are processed in page batches inside this function; callers still
    receive one merged overlay_config (same API workflow as before).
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
    pages_per_batch = _coerce_positive_int(
        getattr(settings, "AI_DETECT_PAGES_PER_BATCH", None),
        DEFAULT_AI_DETECT_PAGES_PER_BATCH,
    )
    max_output_tokens = _coerce_positive_int(
        getattr(settings, "AI_DETECT_MAX_OUTPUT_TOKENS", None),
        DEFAULT_AI_DETECT_MAX_OUTPUT_TOKENS,
        minimum=4096,
    )
    pdf_page_count = count_pdf_pages(pdf_bytes)
    if pdf_page_count > max_pages:
        logger.warning(
            "overlay_ai_page_limit_exceeded",
            page_count=pdf_page_count,
            max_pages=max_pages,
        )
        raise OverlayAiPageLimitExceeded(pdf_page_count, max_pages)

    all_page_indexes = list(range(pdf_page_count))
    await _emit_progress(
        on_progress,
        {
            "stage": "rendering",
            "message": "Preparing page images…",
            "page_indexes": all_page_indexes,
            "page_status": "rendering",
            "page_count": pdf_page_count,
        },
    )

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

    agent = _get_agent(anthropic_api_key, max_output_tokens=max_output_tokens)
    batches = _chunk_page_renders(page_renders, pages_per_batch)
    batch_results: list[DetectedOverlayConfig] = []
    input_tokens = 0
    output_tokens = 0
    timed_out_pages: list[int] = []
    skipped_pages: list[int] = []
    deadline = time.monotonic() + AI_DETECT_DEADLINE_SECONDS

    def _publish_usage() -> None:
        if usage is not None:
            usage["input_tokens"] = input_tokens
            usage["output_tokens"] = output_tokens

    logger.info(
        "overlay_ai_detect_start",
        pdf_size_bytes=len(pdf_bytes),
        pdf_page_count=pdf_page_count,
        render_dpi=OVERLAY_AI_RENDER_DPI,
        pages_per_batch=pages_per_batch,
        batch_count=len(batches),
        max_output_tokens=max_output_tokens,
        has_fields_definition=fields_definition is not None,
        model=OVERLAY_AI_MODEL_SPEC,
    )

    await _emit_progress(
        on_progress,
        {
            "stage": "detecting",
            "message": "Page images ready — starting field detection…",
            "page_indexes": [r.page_index for r in page_renders],
            "page_status": "pending",
            "page_count": pdf_page_count,
        },
    )

    for batch_index, batch_renders in enumerate(batches):
        page_indexes = [r.page_index for r in batch_renders]
        page_range = _format_page_range(page_indexes)
        remaining = deadline - time.monotonic()
        if remaining < 8:
            leftover = [
                r.page_index
                for later_index, later in enumerate(batches)
                if later_index >= batch_index
                for r in later
            ]
            skipped_pages.extend(leftover)
            await _fail_detect_pages(
                on_progress,
                leftover,
                "Stopped to stay within the detection time limit",
            )
            break
        await _emit_progress(
            on_progress,
            {
                "stage": "detecting",
                "message": f"Finding fields on {page_range}…",
                "page_indexes": page_indexes,
                "page_status": "detecting",
                "current_page_index": page_indexes[0] if page_indexes else None,
            },
        )
        user_parts = _build_detect_user_parts(
            batch_renders,
            fields_definition=fields_definition,
            batch_index=batch_index,
            batch_count=len(batches),
            pdf_page_count=pdf_page_count,
        )
        logger.info(
            "overlay_ai_detect_batch_start",
            batch_index=batch_index,
            batch_count=len(batches),
            page_indexes=page_indexes,
        )
        timeout = min(AI_DETECT_BATCH_TIMEOUT_SECONDS, max(5.0, remaining - 5.0))
        try:
            async with asyncio.timeout(timeout):
                result = await agent.run(user_parts)
        except TimeoutError:
            timed_out_pages.extend(page_indexes)
            logger.warning(
                "overlay_ai_detect_batch_timeout",
                batch_index=batch_index,
                page_indexes=page_indexes,
                timeout_seconds=timeout,
            )
            await _fail_detect_pages(
                on_progress,
                page_indexes,
                f"Timed out on {page_range}",
            )
            continue
        batch_detected: DetectedOverlayConfig = result.output
        batch_results.append(batch_detected)
        batch_in, batch_out = _usage_tokens(result)
        input_tokens += batch_in
        output_tokens += batch_out
        _publish_usage()
        counts = field_counts_by_page(batch_detected)
        batch_counts = {idx: counts.get(idx, 0) for idx in page_indexes}
        logger.info(
            "overlay_ai_detect_batch_complete",
            batch_index=batch_index,
            fields_count=len(batch_detected.fields),
            checkboxes_count=len(batch_detected.checkboxes),
            signatures_count=len(batch_detected.signatures),
            input_tokens=batch_in,
            output_tokens=batch_out,
        )
        await _emit_progress(
            on_progress,
            {
                "stage": "detecting",
                "message": f"Finished {page_range}",
                "page_indexes": page_indexes,
                "page_status": "done",
                "field_counts": batch_counts,
                "current_page_index": page_indexes[-1] if page_indexes else None,
            },
        )

    await _emit_progress(
        on_progress,
        {
            "stage": "reviewing",
            "message": "Combining detected fields…",
        },
    )

    detected = merge_detected_overlay_configs(
        batch_results,
        pdf_page_count=pdf_page_count,
    )

    raw_sample = _raw_ai_sample(detected)
    logger.info("overlay_ai_raw_sample", raw_sample=raw_sample)

    overlay_config, meta = await asyncio.to_thread(
        normalize_detected_overlay,
        detected,
        page_renders,
        page_geometries=page_geometries,
    )
    overlay_config = enrich_overlay_from_field_defs(overlay_config, fields_definition)
    meta["raw_ai_sample"] = raw_sample
    meta["field_metadata"] = build_field_metadata_from_detected(
        detected,
        fields_definition,
    )
    meta["pages_per_batch"] = pages_per_batch
    meta["batch_count"] = len(batches)
    meta["timed_out_pages"] = timed_out_pages
    meta["skipped_pages"] = skipped_pages

    overlay_config["page_count"] = max(
        pdf_page_count,
        overlay_config.get("page_count", 1),
        detected.page_count,
    )

    logger.info(
        "overlay_ai_detect_complete",
        page_count=overlay_config["page_count"],
        fields_count=len(overlay_config.get("fields", {})),
        checkboxes_count=len(overlay_config.get("checkboxes", {})),
        signatures_count=len(overlay_config.get("signatures", {})),
        field_summary=meta.get("field_summary"),
        batch_count=len(batches),
        pages_per_batch=pages_per_batch,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    await _emit_progress(
        on_progress,
        {"stage": "done", "message": "Detection complete"},
    )

    _publish_usage()
    return overlay_config, input_tokens, output_tokens, meta


async def _run_extend_detect(pdf_bytes: bytes) -> Any:
    """Call Extend's detect_form for the whole PDF.

    Every reason Extend cannot answer — module missing, no API key, API error —
    is normalised to :class:`ExtendGeometryUnavailable` so the caller has a
    single fallback branch. ``table_parsing`` / ``radio_enums`` are on by
    default in the client (tables expand to per-cell boxes, radio groups come
    back per option), which is what the hybrid engine wants.
    """
    try:
        from src.services.extend_ai_client import ExtendAiClient, ExtendAiError
    except ImportError as exc:
        # ENG-634 not deployed yet: behave exactly like an unconfigured client.
        raise ExtendGeometryUnavailable("extend_client_unavailable") from exc

    client = ExtendAiClient()
    if not client.is_configured():
        raise ExtendGeometryUnavailable("extend_not_configured")

    try:
        return await client.detect_form_from_bytes(pdf_bytes, "template.pdf")
    except ExtendAiError as exc:
        raise ExtendGeometryUnavailable(f"extend_error:{type(exc).__name__}") from exc


def _adapt_extend_run(
    run: Any,
    page_geometries: list[dict[str, float]],
    page_renders: list[PageRender],
) -> tuple[DetectedOverlayConfig, dict]:
    """Convert an Extend run to render-pixel boxes via the ENG-634 adapter.

    **Space contract:** ``extend_run_to_detected_overlay`` returns boxes in
    **top-left PDF-point** space. ``normalize_detected_overlay`` expects
    **top-left AI-render pixel** space (``PageRender.width_px`` ×
    ``height_px``, i.e. after the Anthropic vision downscale), so the two are
    bridged here by :func:`_extend_points_to_render_pixels`. Both spaces share
    a top-left origin, making this a pure per-axis scale — and since normalize
    converts straight back with the same factors, the round trip is lossless
    and Extend's boxes are never actually moved.

    :func:`_validate_extend_space` then checks the result really did land in
    render-pixel space, so a future change to either side falls back to Claude
    instead of silently emitting a page of mis-placed fields.
    """
    try:
        from src.services.overlay_extend_adapter import extend_run_to_detected_overlay
    except ImportError as exc:
        raise ExtendGeometryUnavailable("extend_adapter_unavailable") from exc

    try:
        adapted = extend_run_to_detected_overlay(run, page_geometries)
    except Exception as exc:
        raise ExtendGeometryUnavailable(
            f"extend_adapter_error:{type(exc).__name__}"
        ) from exc

    if isinstance(adapted, tuple):
        detected, stats = adapted
    else:
        detected, stats = adapted, None
    if not isinstance(detected, DetectedOverlayConfig):
        raise ExtendGeometryUnavailable("extend_adapter_bad_output")

    detected = _extend_points_to_render_pixels(detected, page_renders)
    _validate_extend_space(detected, page_renders)

    stats_dict = stats.as_dict() if hasattr(stats, "as_dict") else (stats or {})
    if not isinstance(stats_dict, dict):
        stats_dict = {}
    return detected, stats_dict


def _extend_points_to_render_pixels(
    detected: DetectedOverlayConfig,
    page_renders: list[PageRender],
) -> DetectedOverlayConfig:
    """Scale top-left PDF-point boxes into top-left AI-render pixel space.

    Both spaces have their origin at the page's top-left corner, so this is a
    per-axis scale with no flip. Page metadata (label, description, …) is
    carried through untouched.
    """
    if not page_renders:
        return detected

    scale_by_page: dict[int, tuple[float, float]] = {}
    for render in page_renders:
        if render.width_pt > 0 and render.height_pt > 0:
            scale_by_page[render.page_index] = (
                render.width_px / render.width_pt,
                render.height_px / render.height_pt,
            )
    if not scale_by_page:
        return detected

    default_scale = scale_by_page[min(scale_by_page)]
    scaled = DetectedOverlayConfig(page_count=detected.page_count)

    for section_name, model_cls in (
        ("fields", DetectedTextFieldPixel),
        ("checkboxes", DetectedCheckboxFieldPixel),
        ("signatures", DetectedSignatureFieldPixel),
    ):
        dest: dict = getattr(scaled, section_name)
        for field_id, raw_cfg in getattr(detected, section_name).items():
            cfg = _cfg_to_dict(raw_cfg)
            sx, sy = scale_by_page.get(int(cfg.get("page") or 0), default_scale)
            cfg["x"] = float(cfg.get("x") or 0) * sx
            cfg["y"] = float(cfg.get("y") or 0) * sy
            cfg["width"] = max(float(cfg.get("width") or 0) * sx, 0.01)
            cfg["height"] = max(float(cfg.get("height") or 0) * sy, 0.01)
            dest[field_id] = model_cls(**cfg)

    return scaled


# A box may legitimately touch the page edge; anything well beyond it means the
# adapter handed back a different coordinate space (points, or native DPI).
_EXTEND_SPACE_TOLERANCE = 1.05


def _validate_extend_space(
    detected: DetectedOverlayConfig,
    page_renders: list[PageRender],
) -> None:
    """Reject adapter output that is not in AI-render pixel space.

    Cheap insurance against the one failure mode that would otherwise be
    invisible: every box off by the render's downscale factor, producing a
    plausible-looking but entirely mis-placed overlay.
    """
    if not page_renders:
        return
    px_by_page = {r.page_index: (r.width_px, r.height_px) for r in page_renders}

    for section in (detected.fields, detected.checkboxes, detected.signatures):
        for field_id, raw_cfg in section.items():
            cfg = _cfg_to_dict(raw_cfg)
            page_idx = int(cfg.get("page") or 0)
            width_px, height_px = px_by_page.get(page_idx, px_by_page[min(px_by_page)])
            right = float(cfg.get("x") or 0) + float(cfg.get("width") or 0)
            bottom = float(cfg.get("y") or 0) + float(cfg.get("height") or 0)
            if (
                right > width_px * _EXTEND_SPACE_TOLERANCE
                or bottom > height_px * _EXTEND_SPACE_TOLERANCE
            ):
                logger.error(
                    "overlay_ai_extend_space_mismatch",
                    field_id=field_id,
                    page_index=page_idx,
                    box_right=round(right, 1),
                    box_bottom=round(bottom, 1),
                    render_width_px=width_px,
                    render_height_px=height_px,
                )
                raise ExtendGeometryUnavailable("extend_adapter_space_mismatch")


def _extend_run_attr(run: Any, *names: str) -> Any:
    """Read the first present attribute/key from an Extend run object."""
    for name in names:
        if isinstance(run, dict) and name in run:
            return run[name]
        value = getattr(run, name, None)
        if value is not None:
            return value
    return None


async def _detect_overlay_fields_hybrid(
    pdf_bytes: bytes,
    fields_definition: dict | None = None,
    *,
    on_progress: OverlayAiProgressCallback | None = None,
    usage: dict[str, int] | None = None,
) -> tuple[dict, int, int, dict]:
    """Extend supplies geometry; Claude supplies e-sign semantics.

    Raises :class:`ExtendGeometryUnavailable` when Extend cannot answer, which
    the caller turns into a Claude fallback (or re-raises when fallback is
    disabled). ``OverlayAiPageLimitExceeded`` deliberately propagates — a PDF
    over the page guard is a user-facing error, not an engine failure.
    """
    import asyncio

    from src.services import overlay_semantic_service as semantic
    from src.settings import get_settings

    settings = get_settings()

    anthropic_api_key = _resolve_anthropic_api_key(settings)
    if not anthropic_api_key:
        raise RuntimeError(
            "Anthropic API key is not configured. "
            "Set APP_ANTHROPIC_API_KEY or include anthropic_api_key in APP_AGENTS_CONFIG."
        )

    max_pages = settings.MAX_AI_DETECT_PAGES
    extend_max_pages = _coerce_positive_int(
        getattr(settings, "EXTENDAI_MAX_DETECT_PAGES", None),
        DEFAULT_MAX_AI_DETECT_PAGES,
    )
    pages_per_batch = _coerce_positive_int(
        getattr(settings, "AI_DETECT_PAGES_PER_BATCH", None),
        DEFAULT_AI_DETECT_PAGES_PER_BATCH,
    )

    pdf_page_count = count_pdf_pages(pdf_bytes)
    if pdf_page_count > max_pages:
        raise OverlayAiPageLimitExceeded(pdf_page_count, max_pages)
    if pdf_page_count > extend_max_pages:
        logger.warning(
            "overlay_ai_extend_page_limit_exceeded",
            page_count=pdf_page_count,
            max_pages=extend_max_pages,
        )
        raise OverlayAiPageLimitExceeded(pdf_page_count, extend_max_pages)

    all_page_indexes = list(range(pdf_page_count))
    deadline = time.monotonic() + AI_DETECT_DEADLINE_SECONDS

    logger.info(
        "overlay_ai_hybrid_start",
        pdf_size_bytes=len(pdf_bytes),
        pdf_page_count=pdf_page_count,
        pages_per_batch=pages_per_batch,
    )

    await _emit_progress(
        on_progress,
        {
            "stage": "detecting",
            "message": "Locating fields (Extend)…",
            "page_indexes": all_page_indexes,
            "page_status": "detecting",
            "page_count": pdf_page_count,
        },
    )

    run = await _run_extend_detect(pdf_bytes)
    # Extend has billed these pages by now; publish immediately so a job that
    # dies later in the semantic pass still records what it spent.
    if usage is not None:
        usage["extend_pages"] = pdf_page_count

    await _emit_progress(
        on_progress,
        {
            "stage": "rendering",
            "message": "Preparing page images…",
            "page_indexes": all_page_indexes,
            "page_status": "rendering",
        },
    )

    # No Y ruler: the semantic pass never reports coordinates, so the ruler is
    # noise that also paints over ink at the page edges.
    page_renders = await asyncio.to_thread(
        render_pdf_pages_to_png,
        pdf_bytes,
        dpi=OVERLAY_AI_RENDER_DPI,
        max_pages=max_pages,
        draw_ruler=False,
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

    geometry, adapter_stats = _adapt_extend_run(run, page_geometries, page_renders)

    try:
        items = semantic.build_geometry_items(geometry)
    except Exception as exc:
        raise ExtendGeometryUnavailable(
            f"extend_geometry_error:{type(exc).__name__}"
        ) from exc

    if not items:
        # Extend found nothing. On a real form that is far more likely to be a
        # detection miss than a genuinely field-less PDF, and silently handing
        # the designer an empty template is the worst outcome — let the Claude
        # pipeline have a go instead.
        logger.warning("overlay_ai_extend_returned_no_fields")
        raise ExtendGeometryUnavailable("extend_no_fields")

    (
        labelled,
        input_tokens,
        output_tokens,
        timed_out_pages,
    ) = await semantic.run_semantic_pass(
        page_renders,
        items,
        api_key=anthropic_api_key,
        fields_definition=fields_definition,
        pages_per_batch=pages_per_batch,
        deadline=deadline,
        on_progress=on_progress,
        usage=usage,
    )

    await _emit_progress(
        on_progress,
        {"stage": "reviewing", "message": "Combining detected fields…"},
    )

    try:
        detected, required_by_id, merge_stats = semantic.merge_semantics(
            items, labelled
        )
        overlay_config, meta = await asyncio.to_thread(
            normalize_detected_overlay,
            detected,
            page_renders,
            page_geometries=page_geometries,
            snap=False,
        )
    except Exception as exc:
        # Extend answered but our own merge/normalise broke. Fallback is still
        # the better outcome than failing the job outright — the Extend pages
        # are already billed either way (see usage["extend_pages"] above).
        logger.exception("overlay_ai_hybrid_merge_failed")
        raise ExtendGeometryUnavailable(
            f"hybrid_merge_error:{type(exc).__name__}"
        ) from exc

    raw_sample = _raw_ai_sample(detected)
    overlay_config = enrich_overlay_from_field_defs(overlay_config, fields_definition)

    field_metadata = build_field_metadata_from_detected(detected, fields_definition)
    meta["field_metadata"] = semantic.apply_required_to_field_metadata(
        field_metadata,
        required_by_id,
    )
    meta["raw_ai_sample"] = raw_sample
    meta["pages_per_batch"] = pages_per_batch
    meta["batch_count"] = len(_chunk_page_renders(page_renders, pages_per_batch))
    meta["timed_out_pages"] = timed_out_pages
    meta["skipped_pages"] = []
    meta["engine"] = ENGINE_EXTEND_HYBRID
    meta["extend_run_id"] = _extend_run_attr(run, "id", "run_id")
    meta["extend_metrics"] = _extend_run_attr(run, "metrics")
    meta["extend_adapter_stats"] = adapter_stats
    meta["extend_page_count"] = pdf_page_count
    meta["semantic_prompt_version"] = semantic.SEMANTIC_PROMPT_VERSION
    meta["semantic_merge"] = merge_stats.as_dict()

    overlay_config["page_count"] = max(
        pdf_page_count,
        overlay_config.get("page_count", 1),
        detected.page_count,
    )

    logger.info(
        "overlay_ai_hybrid_complete",
        page_count=overlay_config["page_count"],
        fields_count=len(overlay_config.get("fields", {})),
        checkboxes_count=len(overlay_config.get("checkboxes", {})),
        signatures_count=len(overlay_config.get("signatures", {})),
        geometry_count=merge_stats.geometry_count,
        labelled_count=merge_stats.labelled_count,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    await _emit_progress(
        on_progress, {"stage": "done", "message": "Detection complete"}
    )

    if usage is not None:
        usage["input_tokens"] = input_tokens
        usage["output_tokens"] = output_tokens
    return overlay_config, input_tokens, output_tokens, meta


def _known_signer_roles(fields_definition: dict | None) -> set[str]:
    if not fields_definition:
        return set()
    roles: set[str] = set()
    for role in fields_definition.get("signer_roles", []) or []:
        if isinstance(role, dict) and role.get("role"):
            roles.add(str(role["role"]))
    return roles


def _infer_signer_role_from_field_id(
    field_id: str,
    known_roles: set[str],
) -> str | None:
    if field_id.endswith("_signature"):
        role = field_id[: -len("_signature")]
        if role in known_roles:
            return role
    return None


def build_field_metadata_from_detected(
    detected: DetectedOverlayConfig,
    fields_definition: dict | None,
) -> dict[str, dict[str, str]]:
    """Build per-field form metadata from AI output merged with definition hints."""
    hint_index = _build_field_meta_index(fields_definition or {})
    known_roles = _known_signer_roles(fields_definition)
    result: dict[str, dict[str, str]] = {}

    def resolve_hint(field_id: str) -> dict | None:
        hint = hint_index.get(field_id)
        if hint:
            return hint
        if "::" in field_id:
            return hint_index.get(field_id.split("::", 1)[0])
        return None

    def merge_entry(
        field_id: str,
        raw_cfg: BaseModel | dict,
        *,
        is_checkbox: bool = False,
    ) -> None:
        cfg = _cfg_to_dict(raw_cfg)
        hint = resolve_hint(field_id)
        entry: dict[str, str] = {}
        for key in FIELD_META_KEYS:
            if key == "auto_fill":
                if is_checkbox:
                    continue
                val = resolve_auto_fill(
                    ai_key=cfg.get("auto_fill"),
                    hint_key=hint.get("auto_fill") if hint else None,
                    label=cfg.get("label"),
                    hint_label=hint.get("label") if hint else None,
                    field_id=field_id,
                )
            else:
                val = cfg.get(key) or (hint.get(key) if hint else None)
                if key == "signer_role" and not val:
                    val = _infer_signer_role_from_field_id(field_id, known_roles)
            if val:
                entry[key] = str(val)
        if not entry and not is_checkbox:
            return
        storage_id = field_id.split("::", 1)[0] if "::" in field_id else field_id
        existing = result.get(storage_id, {})
        existing.update(entry)
        if is_checkbox:
            existing.pop("auto_fill", None)
        result[storage_id] = existing

    for field_id, raw_cfg in detected.fields.items():
        merge_entry(field_id, raw_cfg)
    for field_id, raw_cfg in detected.checkboxes.items():
        merge_entry(field_id, raw_cfg, is_checkbox=True)
    for field_id, raw_cfg in detected.signatures.items():
        merge_entry(field_id, raw_cfg)

    return result


def enrich_overlay_from_field_defs(
    overlay_config: dict,
    fields_definition: dict | None,
) -> dict:
    """Merge signer_role from fields_definition when IDs match."""
    if not fields_definition:
        return overlay_config

    meta_by_id = _build_field_meta_index(fields_definition)
    if not meta_by_id:
        return overlay_config

    for section in ("fields", "checkboxes", "signatures"):
        for field_id, cfg in (overlay_config.get(section) or {}).items():
            meta = meta_by_id.get(field_id)
            if not meta and section == "checkboxes" and "::" in field_id:
                group_id = field_id.split("::", 1)[0]
                meta = meta_by_id.get(group_id)
            if not meta:
                continue
            if meta.get("signer_role") and not cfg.get("signer_role"):
                cfg["signer_role"] = meta["signer_role"]

    return overlay_config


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
            parts.append(f'help="{field["description"]}"')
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

    if not lines:
        try:
            return json.dumps(fields_definition, indent=2)[:2000]
        except Exception:
            return ""

    return "\n".join(lines)
