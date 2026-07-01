"""AI-powered overlay config detection for PDF eSign templates."""

import json
from io import BytesIO

import structlog
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

logger = structlog.get_logger(__name__)

MAX_AI_DETECT_PDF_BYTES = 20 * 1024 * 1024  # 20 MB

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


_PROMPT_VERSION = 7  # bump to invalidate cached agent when prompt/coords change


class DetectedTextField(BaseModel):
    """AI-detected text/date/selection fill area."""

    page: int
    x: float
    y: float
    font_size: float = DEFAULT_FONT_SIZE
    max_width: float = DEFAULT_TEXT_MAX_WIDTH
    max_lines: int = 1
    signer_role: str | None = None


class DetectedCheckboxField(BaseModel):
    """AI-detected checkbox or radio-option square."""

    page: int
    x: float
    y: float
    size: float = DEFAULT_CHECKBOX_SIZE
    signer_role: str | None = None


class DetectedSignatureField(BaseModel):
    """AI-detected signature capture area."""

    page: int
    x: float
    y: float
    width: float = 200.0
    height: float = 50.0
    signer_role: str | None = None


class DetectedOverlayConfig(BaseModel):
    """Structured output from the AI model."""

    page_count: int
    fields: dict[str, DetectedTextField] = {}
    checkboxes: dict[str, DetectedCheckboxField] = {}
    signatures: dict[str, DetectedSignatureField] = {}


def _cfg_to_dict(cfg: BaseModel | dict) -> dict:
    """Normalize AI field config to a plain dict."""
    if isinstance(cfg, BaseModel):
        return cfg.model_dump(exclude_none=True)
    return dict(cfg)


OVERLAY_DETECTION_SYSTEM_PROMPT = """You are an expert at analyzing PDF forms and detecting form fields with pixel-accurate PDF coordinates.

You will receive a PDF document. Identify every fillable area and return structured data.

## Field categories

1. **Text fields** (`fields`): underlines, boxes, and blanks for typed entry
   - Names, addresses, phones, emails, policy numbers, motor-carrier lines
   - **Date fields**: use a shorter `max_width` (≈80–120 pt) when the line is short
   - **Multi-line** areas (addresses): set `max_lines` to 2–4 and wider `max_width`

2. **Checkboxes** (`checkboxes`): small printed squares — CRITICAL, measure carefully
   - Detect every square box, including OR/alternate rows and multi-option lists
   - Radio groups: one checkbox entry per option square (use IDs like `coverage_type_medical`)
   - Measure the **printed square** edges; `size` = side length in points (typically 10–14)
   - Place x,y at the **bottom-left corner** of the square (not the label text)

3. **Signatures** (`signatures`): signature lines and large sign-here areas
   - Include driver/lessee/lessor/contractor signatures and printed-name lines when separate
   - Set `width`/`height` to cover the full signature capture area

## Output requirements (every field)

- **field_id**: descriptive snake_case; prefer IDs from the provided field-definition hints when they match semantically
- **page**: 0-indexed (first page = 0, second = 1, …)
- **x, y**: PDF points, **bottom-left** origin, y increases upward
- **x, y** = bottom-left corner of the fill rectangle (underline, box, or signature area)
- For text: y on the **baseline** of the underline; `max_width` = horizontal span of the fill line
- For checkboxes: x,y at bottom-left of the square; `size` = measured side length
- For signatures: x,y at bottom-left; `width` and `height` span the sign area
- **signer_role**: when obvious from labels (e.g. "Driver Signature" → `driver`), or from field-definition hints
- Use **integer or one-decimal** point values measured as precisely as possible

## Coordinate system (matches overlay designer and PDF stamper)

- Origin (0,0) at **bottom-left** of each page
- Coordinates are **per-page** — never add prior page heights to y
- US Letter (612×792): visual top ≈ y 620–740; signature lines at bottom ≈ y 80–250
- Do NOT use screen/image coordinates (top-left origin, y downward)

## Multi-page PDFs

- Set the correct `page` for **every** field — scan all pages
- Reset x,y per page; fields on page 2 must not appear on page 0
- Vary page numbers across the document when fields exist on multiple pages

## Completeness

- Detect EVERY fillable underline, box, checkbox square, and signature line
- Do not skip rows; include policy numbers, enrollment dates, beneficiary lines
- Place coordinates on the **fillable area**, not on printed label text to the left

## Auto-fill hints (when field-definition context is provided)

- Match detected areas to known field IDs when labels align
- Prefer fields that have `auto_fill` mappings (e.g. driver name → `driver.fullName`)
- Signature fields for a role should use `{role}_signature` IDs when listed in hints"""


_cached_agent: Agent[None, DetectedOverlayConfig] | None = None
_cached_agent_api_key: str | None = None
_cached_prompt_version: int | None = None


def _get_agent(api_key: str) -> Agent[None, DetectedOverlayConfig]:
    """Return a cached Agent instance (avoids re-construction per call).

    The agent is rebuilt only when the API key changes, which in practice
    never happens since settings are loaded once at startup.
    """
    global _cached_agent, _cached_agent_api_key, _cached_prompt_version  # noqa: PLW0603
    if (
        _cached_agent is None
        or _cached_agent_api_key != api_key
        or _cached_prompt_version != _PROMPT_VERSION
    ):
        provider = GoogleProvider(api_key=api_key)
        model = GoogleModel("gemini-2.5-flash", provider=provider)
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
    """Return per-page width, height, and mediabox origin for coordinate mapping."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(pdf_bytes))
        geoms: list[dict[str, float]] = []
        for page in reader.pages:
            mb = page.mediabox
            geoms.append(
                {
                    "width": float(mb.width),
                    "height": float(mb.height),
                    "origin_x": float(mb.left),
                    "origin_y": float(mb.bottom),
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


def get_text_field_height(cfg: dict) -> float:
    """Match frontend ``getFieldPixelBox`` text height (line_height × max_lines)."""
    lines = int(cfg.get("max_lines") or 1)
    font_size = float(cfg.get("font_size") or DEFAULT_FONT_SIZE)
    line_height = cfg.get("line_height")
    if line_height is None:
        line_height = font_size * 1.4 if font_size else 14.0
    return lines * float(line_height)


def fold_to_page_local(value: float, page_idx: int, page_size: float) -> float:
    """Fold document-stacked coordinates into page-local space."""
    v = float(value)
    if page_idx > 0 and page_size > 0:
        while v > page_size + 10:
            v -= page_size
    return v


def page_uses_dom_coordinates(field_ys: list[float], page_h: float) -> bool:
    """True when the model returned screen-style y for a bottom-of-page cluster.

    Gemini occasionally returns DOM-style y (≈650–720) for signature blocks.
    All other output is treated as PDF coordinates and passed through.
    """
    if not field_ys:
        return False
    ymin, ymax = min(field_ys), max(field_ys)
    return ymin > page_h * 0.55 and ymax > page_h * 0.85


def dom_y_to_pdf_y(dom_y: float, page_height: float, element_height: float) -> float:
    """Convert screen top-left y to stored PDF bottom-left y (matches designer)."""
    return page_height - dom_y - element_height


def pdf_y_to_dom_y(pdf_y: float, page_height: float, element_height: float) -> float:
    """Inverse of ``dom_y_to_pdf_y`` — used in tests and diagnostics."""
    return page_height - pdf_y - element_height


def normalize_field_coordinates(
    raw_x: float,
    raw_y: float,
    *,
    page_idx: int,
    page_w: float,
    page_h: float,
    elem_w: float,
    elem_h: float,
    use_dom_y: bool,
) -> tuple[int, int]:
    """Convert raw AI coordinates to stored PDF bottom-left (designer format)."""
    x = fold_to_page_local(raw_x, page_idx, page_w)
    y = fold_to_page_local(raw_y, page_idx, page_h)

    if use_dom_y:
        y = dom_y_to_pdf_y(y, page_h, elem_h)

    x = max(0.0, min(x, page_w - elem_w - DEFAULT_PAGE_MARGIN))
    y = max(0.0, min(y, page_h - elem_h - DEFAULT_PAGE_MARGIN))
    return round(x), round(y)


def _collect_raw_ys_by_page(
    detected: DetectedOverlayConfig,
    page_count: int,
    *,
    one_indexed: bool,
    page_dimensions: list[tuple[float, float]],
) -> dict[int, list[float]]:
    by_page: dict[int, list[float]] = {}
    for section in (detected.fields, detected.checkboxes, detected.signatures):
        for raw_cfg in section.values():
            cfg = _cfg_to_dict(raw_cfg)
            page_idx = normalize_page_index(
                cfg.get("page"), page_count, one_indexed=one_indexed
            )
            _, page_h = _page_dimensions_for(page_dimensions, page_idx)
            raw_y = fold_to_page_local(float(cfg.get("y", 0)), page_idx, page_h)
            by_page.setdefault(page_idx, []).append(raw_y)
    return by_page


def detect_one_indexed_pages(raw_pages: list[int], page_count: int) -> bool:
    """Return True when AI page numbers appear to be 1-indexed.

    Ambiguous case: a single interior page value (e.g. only ``1`` on a 2-page
    doc) is valid in **both** 0-indexed (second page) and 1-indexed (first page)
    schemes — we only flip when evidence is unambiguous.
    """
    if not raw_pages or page_count <= 1:
        return False
    if 0 in raw_pages:
        return False
    max_p = max(raw_pages)
    if max_p >= page_count:
        return True
    return False


def normalize_page_index(
    raw_page: int | None,
    page_count: int,
    *,
    one_indexed: bool,
) -> int:
    """Normalize a raw AI page value to 0-indexed, clamped to valid range."""
    if raw_page is None:
        if page_count == 1:
            return 0
        logger.warning("overlay_ai_field_defaulted_to_page_zero", page_count=page_count)
        return 0
    page = int(raw_page)
    if one_indexed:
        page -= 1
    return max(0, min(page, page_count - 1))


def _collect_raw_pages(detected: DetectedOverlayConfig) -> list[int | None]:
    pages: list[int | None] = []
    for section in (detected.fields, detected.checkboxes, detected.signatures):
        for raw_cfg in section.values():
            cfg = _cfg_to_dict(raw_cfg)
            raw = cfg.get("page")
            pages.append(int(raw) if raw is not None else None)
    return pages


def _page_geometry_for(
    page_geometries: list[dict[str, float]],
    page_idx: int,
) -> dict[str, float]:
    if 0 <= page_idx < len(page_geometries):
        return page_geometries[page_idx]
    return {
        "width": PDF_LETTER_WIDTH,
        "height": PDF_LETTER_HEIGHT,
        "origin_x": 0.0,
        "origin_y": 0.0,
    }


def _page_dimensions_for(
    page_dimensions: list[tuple[float, float]],
    page_idx: int,
) -> tuple[float, float]:
    if 0 <= page_idx < len(page_dimensions):
        return page_dimensions[page_idx]
    return (PDF_LETTER_WIDTH, PDF_LETTER_HEIGHT)


def normalize_detected_overlay(
    detected: DetectedOverlayConfig,
    page_dimensions: list[tuple[float, float]],
    *,
    page_geometries: list[dict[str, float]] | None = None,
) -> tuple[dict, dict]:
    """Post-process AI output: page indices, coordinates, and bounding boxes.

    Returns:
        overlay_config dict and metadata (field_summary, page_dimensions).
    """
    page_count = max(len(page_dimensions), detected.page_count, 1)
    if page_geometries is None:
        page_geometries = [
            {
                "width": w,
                "height": h,
                "origin_x": 0.0,
                "origin_y": 0.0,
            }
            for w, h in page_dimensions
        ]

    raw_page_values = [p for p in _collect_raw_pages(detected) if p is not None]
    missing_page_count = sum(1 for p in _collect_raw_pages(detected) if p is None)
    if missing_page_count:
        logger.warning(
            "overlay_ai_missing_page_indices",
            count=missing_page_count,
            page_count=page_count,
        )

    one_indexed = detect_one_indexed_pages(raw_page_values, page_count)
    if one_indexed:
        logger.info("overlay_ai_normalizing_one_indexed_pages", page_count=page_count)

    raw_ys_by_page = _collect_raw_ys_by_page(
        detected,
        page_count,
        one_indexed=one_indexed,
        page_dimensions=page_dimensions,
    )
    page_uses_dom: dict[int, bool] = {}
    for page_idx, ys in raw_ys_by_page.items():
        _, page_h = _page_dimensions_for(page_dimensions, page_idx)
        use_dom = page_uses_dom_coordinates(ys, page_h)
        page_uses_dom[page_idx] = use_dom
        if use_dom:
            logger.info(
                "overlay_ai_dom_coordinates_detected",
                page=page_idx,
                y_min=min(ys),
                y_max=max(ys),
            )

    field_summary: dict[str, int] = {}

    def record_page(page_idx: int) -> None:
        key = str(page_idx)
        field_summary[key] = field_summary.get(key, 0) + 1

    fields_out: dict[str, dict] = {}
    for field_id, raw_cfg in detected.fields.items():
        cfg = _cfg_to_dict(raw_cfg)
        page_idx = normalize_page_index(
            cfg.get("page"), page_count, one_indexed=one_indexed
        )
        cfg["page"] = page_idx
        if cfg.get("signer_role"):
            cfg["signer_role"] = str(cfg["signer_role"])
        _, page_h = _page_dimensions_for(page_dimensions, page_idx)
        page_w, _ = _page_dimensions_for(page_dimensions, page_idx)

        font_size = float(cfg.get("font_size", DEFAULT_FONT_SIZE))
        cfg["font_size"] = font_size
        cfg.setdefault("max_lines", 1)
        if cfg.get("line_height") is None:
            cfg["line_height"] = round(font_size * 1.4, 1)

        max_width = cfg.get("max_width")
        max_width = (
            float(max_width) if max_width is not None else DEFAULT_TEXT_MAX_WIDTH
        )
        max_width = max(MIN_TEXT_MAX_WIDTH, max_width)

        elem_h = get_text_field_height(cfg)
        use_dom_y = page_uses_dom.get(page_idx, False)
        pdf_x, pdf_y = normalize_field_coordinates(
            float(cfg["x"]),
            float(cfg["y"]),
            page_idx=page_idx,
            page_w=page_w,
            page_h=page_h,
            elem_w=max_width,
            elem_h=elem_h,
            use_dom_y=use_dom_y,
        )
        cfg["x"] = pdf_x
        cfg["y"] = pdf_y
        max_width = min(max_width, page_w - cfg["x"] - DEFAULT_PAGE_MARGIN)
        cfg["max_width"] = round(max_width)

        fields_out[field_id] = cfg
        record_page(page_idx)

    checkboxes_out: dict[str, dict] = {}
    for field_id, raw_cfg in detected.checkboxes.items():
        cfg = _cfg_to_dict(raw_cfg)
        page_idx = normalize_page_index(
            cfg.get("page"), page_count, one_indexed=one_indexed
        )
        cfg["page"] = page_idx
        page_w, page_h = _page_dimensions_for(page_dimensions, page_idx)

        size = float(cfg.get("size", DEFAULT_CHECKBOX_SIZE))
        size = max(MIN_CHECKBOX_SIZE, min(MAX_CHECKBOX_SIZE, size))
        cfg["size"] = round(size)

        use_dom_y = page_uses_dom.get(page_idx, False)
        pdf_x, pdf_y = normalize_field_coordinates(
            float(cfg["x"]),
            float(cfg["y"]),
            page_idx=page_idx,
            page_w=page_w,
            page_h=page_h,
            elem_w=size,
            elem_h=size,
            use_dom_y=use_dom_y,
        )
        cfg["x"] = pdf_x
        cfg["y"] = pdf_y

        checkboxes_out[field_id] = cfg
        record_page(page_idx)

    signatures_out: dict[str, dict] = {}
    for field_id, raw_cfg in detected.signatures.items():
        cfg = _cfg_to_dict(raw_cfg)
        page_idx = normalize_page_index(
            cfg.get("page"), page_count, one_indexed=one_indexed
        )
        cfg["page"] = page_idx
        page_w, page_h = _page_dimensions_for(page_dimensions, page_idx)

        width = float(cfg.get("width", 200))
        height = float(cfg.get("height", 50))
        width = max(40.0, min(width, page_w - DEFAULT_PAGE_MARGIN))
        height = max(20.0, min(height, page_h - DEFAULT_PAGE_MARGIN))
        cfg["width"] = round(width)
        cfg["height"] = round(height)

        use_dom_y = page_uses_dom.get(page_idx, False)
        pdf_x, pdf_y = normalize_field_coordinates(
            float(cfg["x"]),
            float(cfg["y"]),
            page_idx=page_idx,
            page_w=page_w,
            page_h=page_h,
            elem_w=width,
            elem_h=height,
            use_dom_y=use_dom_y,
        )
        cfg["x"] = pdf_x
        cfg["y"] = pdf_y

        signatures_out[field_id] = cfg
        record_page(page_idx)

    overlay_config = {
        "page_count": page_count,
        "fields": fields_out,
        "checkboxes": checkboxes_out,
        "signatures": signatures_out,
    }

    meta = {
        "field_summary": field_summary,
        "page_dimensions": [
            {
                "width": g["width"],
                "height": g["height"],
                "origin_x": g["origin_x"],
                "origin_y": g["origin_y"],
            }
            for g in page_geometries
        ],
        "page_coordinate_spaces": {
            str(k): ("dom" if v else "pdf") for k, v in page_uses_dom.items()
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
                }
            )
        if rows:
            sample[section_name] = rows
    return sample


def _format_page_dimensions_hint(
    page_dimensions: list[tuple[float, float]],
) -> str:
    lines = [
        f"Page {i} (0-indexed): {w:.0f} × {h:.0f} points"
        for i, (w, h) in enumerate(page_dimensions)
    ]
    return (
        f"\n\nThis PDF has {len(page_dimensions)} page(s). Dimensions:\n"
        + "\n".join(lines)
        + "\n\nUse 0-indexed page numbers (first page = 0)."
        + "\nReport x,y in PDF bottom-left coordinates relative to each page."
    )


async def detect_overlay_fields(
    pdf_bytes: bytes,
    fields_definition: dict | None = None,
) -> tuple[dict, int, int, dict]:
    """Analyze a PDF and detect form fields using AI.

    Args:
        pdf_bytes: Raw PDF file bytes
        fields_definition: Optional fields_definition with field IDs/labels as context

    Returns:
        A 4-tuple of:
        - overlay_config dict matching the standard format
        - input_tokens consumed by the model run
        - output_tokens produced by the model run
        - metadata dict (field_summary, page_dimensions)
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

    page_geometries = extract_pdf_page_geometries(pdf_bytes)
    page_dimensions = [(g["width"], g["height"]) for g in page_geometries]
    pdf_page_count = len(page_dimensions)

    agent = _get_agent(google_api_key)

    user_parts: list = [
        BinaryContent(data=pdf_bytes, media_type="application/pdf"),
    ]

    prompt_text = (
        "Please analyze this PDF form and detect all fillable fields, "
        "checkboxes, and signature areas."
        + _format_page_dimensions_hint(page_dimensions)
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
        pdf_page_count=pdf_page_count,
        has_fields_definition=fields_definition is not None,
    )

    result = await agent.run(user_parts)
    detected: DetectedOverlayConfig = result.output

    raw_sample = _raw_ai_sample(detected)
    logger.info("overlay_ai_raw_sample", raw_sample=raw_sample)

    overlay_config, meta = normalize_detected_overlay(
        detected, page_dimensions, page_geometries=page_geometries
    )
    overlay_config = enrich_overlay_from_field_defs(overlay_config, fields_definition)
    meta["raw_ai_sample"] = raw_sample

    # Prefer PDF metadata page count when AI under-reports.
    overlay_config["page_count"] = max(
        pdf_page_count,
        overlay_config.get("page_count", 1),
        detected.page_count,
    )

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
    """Merge signer_role from fields_definition when AI omitted it but IDs match."""
    if not fields_definition:
        return overlay_config

    meta_by_id = _build_field_meta_index(fields_definition)
    if not meta_by_id:
        return overlay_config

    for section in ("fields", "checkboxes", "signatures"):
        for field_id, cfg in (overlay_config.get(section) or {}).items():
            meta = meta_by_id.get(field_id)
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
        if field.get("required"):
            parts.append("required")
        if field.get("options"):
            opts = ", ".join(str(o) for o in field["options"][:6])
            parts.append(f"options=[{opts}]")
        lines.append(" ".join(parts))

    # Standard structured format with sections
    for section in fields_definition.get("sections", []):
        for field in section.get("fields", []):
            if isinstance(field, dict):
                append_field(field)

    # Flat fields list fallback
    for field in fields_definition.get("fields", []) or []:
        if isinstance(field, dict):
            append_field(field)

    # Signer roles
    for role in fields_definition.get("signer_roles", []):
        role_id = role.get("role", "")
        role_label = role.get("label", "")
        if role_id:
            lines.append(
                f"  - {role_id}_signature (signature): {role_label} signature "
                f"[signer={role_id}]"
            )

    if not lines:
        # Fall back to dumping the raw dict as JSON hint
        try:
            return json.dumps(fields_definition, indent=2)[:2000]
        except Exception:
            return ""

    return "\n".join(lines)
