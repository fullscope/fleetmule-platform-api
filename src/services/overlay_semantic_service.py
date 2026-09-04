"""Claude semantic pass over Extend-supplied form geometry (hybrid engine).

Extend.ai's ``detect_form`` knows *where* every fillable area on a form is. It
knows nothing about e-signature semantics: which signer owns a field, whether
the value can be auto-filled from FleetMule data, what a human label for it
would be, or whether a blank is really a date / initials / radio option. This
module runs a second, much smaller Claude call that answers only those
questions.

The model never sees and never emits coordinates. It gets the page images
(rendered *without* the red Y ruler, which only exists to help the pure-vision
pipeline regress y) plus a numbered list of the boxes Extend already found, and
answers by ``ref`` — the index into that list. Geometry therefore cannot be
moved by the model: :func:`merge_semantics` only ever copies the box that came
out of the Extend adapter.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import structlog
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from src.services.esign_auto_fill_catalog import format_auto_fill_prompt_section
from src.services.overlay_ai_service import (
    AI_DETECT_BATCH_TIMEOUT_SECONDS,
    OVERLAY_AI_MODEL,
    DetectedCheckboxFieldPixel,
    DetectedOverlayConfig,
    DetectedSignatureFieldPixel,
    DetectedTextFieldPixel,
    PageRender,
    _cfg_to_dict,
    _extract_field_hints,
    _format_page_range,
    _unique_field_id,
    _usage_tokens,
)

logger = structlog.get_logger(__name__)

_SEMANTIC_PROMPT_VERSION = 1
# Public alias — reported as detect_meta.semantic_prompt_version.
SEMANTIC_PROMPT_VERSION = _SEMANTIC_PROMPT_VERSION

# Semantic answers are short, so this budget is far smaller than the vision
# pipeline's — the model emits metadata only, never boxes.
SEMANTIC_MAX_OUTPUT_TOKENS = 8192
SEMANTIC_BATCH_TIMEOUT_SECONDS = AI_DETECT_BATCH_TIMEOUT_SECONDS

TEXTAREA_MAX_LINES = 4

SectionName = Literal["fields", "checkboxes", "signatures"]

# kind -> which overlay_config structure the field belongs in.
_KIND_TO_SECTION: dict[str, SectionName] = {
    "text": "fields",
    "date": "fields",
    "textarea": "fields",
    "initials": "fields",
    "signature": "signatures",
    "checkbox": "checkboxes",
    "radio": "checkboxes",
}

# Fallback when the model did not label a field: infer kind from where the
# Extend adapter put it.
_SECTION_TO_KIND: dict[str, str] = {
    "fields": "text",
    "checkboxes": "checkbox",
    "signatures": "signature",
}


class SemanticField(BaseModel):
    """One labelled field, keyed back to the geometry list by ``ref``."""

    ref: int = Field(description="Index (#) of the field in the provided list")
    field_id: str = Field(
        description="snake_case, stable, human-meaningful id (e.g. driver_license_number)"
    )
    label: str = Field(description="Human label from the printed form text")
    placeholder: str | None = Field(
        default=None,
        description="Short format example shown inside the field while empty",
    )
    description: str | None = Field(
        default=None,
        description="One sentence of help text explaining what to enter",
    )
    kind: Literal[
        "text", "date", "textarea", "initials", "signature", "checkbox", "radio"
    ] = Field(default="text", description="What kind of input this really is")
    signer_role: str | None = Field(
        default=None,
        description="Signer role id that should complete this field",
    )
    auto_fill: str | None = Field(
        default=None,
        description="Auto-fill key from the catalog, or null",
    )
    required: bool = Field(
        default=False,
        description="True when the form marks this field mandatory",
    )
    radio_group: str | None = Field(
        default=None,
        description="For radio options: the id of the group they belong to",
    )


class SemanticOverlay(BaseModel):
    """Structured semantic output for one batch of pages."""

    fields: list[SemanticField] = []


_SEMANTIC_SYSTEM_PROMPT_TEMPLATE = """You are an expert at reading fillable forms and describing what each blank is for.

Another system has already located every fillable area on these pages and measured its exact position. Your job is **only** to explain what each one means.

## Hard rules (mandatory)

- You are given page images and a numbered list of already-detected fields. Answer for the fields in that list.
- Every field you return MUST carry the `ref` number from the list. A field without a matching `ref` is discarded.
- **Never output coordinates, positions, sizes, or page geometry of any kind.** Positions are already known and are not yours to change.
- Do not invent fields that are not in the list, and do not merge two list entries into one answer.
- If a listed field is genuinely unreadable, omit it — it keeps a default label rather than a wrong one.
- Use the page images to read the printed text *around* each listed field (its caption, its section heading, its column header) so your label and signer assignment match the form.

## What to return per field

- **field_id**: descriptive snake_case, stable and human-meaningful (e.g. `driver_license_number`, not `field_7`). Prefer IDs from field-definition hints when they clearly match.
- **label**: concise label from the printed text next to the field (e.g. "Driver License Number")
- **placeholder**: short format example the signer sees inside an empty box — e.g. "(555) 123-4567", "MM/DD/YYYY", "CA"
- **description**: one sentence of help text explaining what to enter and any format rules
- **kind**: one of `text`, `date`, `textarea`, `initials`, `signature`, `checkbox`, `radio`
  - `date` for any date blank (including day/month/year splits)
  - `initials` for initial boxes — initials, printed-name and date lines are **not** signatures
  - `signature` only for real sign-here areas ("Signature", "By:", "Contractor Signature")
  - `textarea` for multi-line explanation/comment areas
  - `radio` for one option of a mutually exclusive group; also set **radio_group** to the group id
- **required**: true when the form marks the field mandatory (asterisk, "required", "must")
- **signer_role**: which signer completes this field (see Signer assignment below)
- **auto_fill**: for text-like fields only — when the value should come from FleetMule data, use exactly one key from the list below. **Never set `auto_fill`** on checkboxes, radio options, or signatures (always omit).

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

## Field-definition hints (when provided)

- Map detected fields onto the existing field IDs whenever the label clearly matches — reuse the hinted id, signer_role and auto_fill rather than inventing new ones
- Do not attach a field to a section heading that merely contains similar words
- For radio hints with `options=[...]`, set `radio_group` to the hinted field id and `field_id` to the option"""

SEMANTIC_SYSTEM_PROMPT = _SEMANTIC_SYSTEM_PROMPT_TEMPLATE.format(
    auto_fill_section=format_auto_fill_prompt_section(),
)


_cached_semantic_agent: Agent[None, SemanticOverlay] | None = None
_cached_semantic_api_key: str | None = None
_cached_semantic_prompt_version: int | None = None


def _get_semantic_agent(api_key: str) -> Agent[None, SemanticOverlay]:
    """Return a cached labelling Agent (avoids re-construction per call)."""
    global _cached_semantic_agent, _cached_semantic_api_key  # noqa: PLW0603
    global _cached_semantic_prompt_version  # noqa: PLW0603
    from pydantic_ai.settings import ModelSettings

    if (
        _cached_semantic_agent is None
        or _cached_semantic_api_key != api_key
        or _cached_semantic_prompt_version != _SEMANTIC_PROMPT_VERSION
    ):
        provider = AnthropicProvider(api_key=api_key)
        model = AnthropicModel(OVERLAY_AI_MODEL, provider=provider)
        _cached_semantic_agent = Agent(
            model,
            output_type=SemanticOverlay,
            system_prompt=SEMANTIC_SYSTEM_PROMPT,
            retries=2,
            model_settings=ModelSettings(max_tokens=SEMANTIC_MAX_OUTPUT_TOKENS),
        )
        _cached_semantic_api_key = api_key
        _cached_semantic_prompt_version = _SEMANTIC_PROMPT_VERSION
    return _cached_semantic_agent


@dataclass(frozen=True)
class GeometryItem:
    """One box from the Extend adapter, numbered for the model to refer to."""

    ref: int
    section: SectionName
    extend_id: str
    page: int
    cfg: dict[str, Any]


@dataclass
class SemanticMergeStats:
    """Diagnostics for the geometry + semantics merge."""

    geometry_count: int = 0
    labelled_count: int = 0
    unlabelled_count: int = 0
    dropped_invented: int = 0
    duplicate_refs: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "geometry_count": self.geometry_count,
            "labelled_count": self.labelled_count,
            "unlabelled_count": self.unlabelled_count,
            "dropped_invented": self.dropped_invented,
            "duplicate_refs": self.duplicate_refs,
            "by_kind": dict(self.by_kind),
        }


_ID_SAFE_RE = re.compile(r"[^a-z0-9_:]+")


def sanitize_field_id(raw: str | None, *, fallback: str) -> str:
    """Coerce a model-supplied id to the stored ``^[a-z0-9_:]+$`` convention."""
    candidate = _ID_SAFE_RE.sub("_", str(raw or "").strip().lower()).strip("_")
    return candidate or fallback


def titleise(field_id: str) -> str:
    """Human label for a field the model never labelled ("a_b" -> "A B")."""
    cleaned = str(field_id or "").replace("::", " ").replace("_", " ").strip()
    if not cleaned:
        return "Field"
    return " ".join(part[:1].upper() + part[1:] for part in cleaned.split())


def build_geometry_items(detected: DetectedOverlayConfig) -> list[GeometryItem]:
    """Flatten adapter output into a stable, numbered list for the prompt.

    Ordered by page then section then id so ``ref`` numbers are deterministic
    for a given adapter result (the model's answers key off them).
    """
    rows: list[tuple[int, int, str, str, dict[str, Any]]] = []
    for order, (section, entries) in enumerate(
        (
            ("fields", detected.fields),
            ("checkboxes", detected.checkboxes),
            ("signatures", detected.signatures),
        )
    ):
        for extend_id, raw_cfg in entries.items():
            cfg = _cfg_to_dict(raw_cfg)
            rows.append((int(cfg.get("page") or 0), order, section, extend_id, cfg))

    rows.sort(key=lambda row: (row[0], row[1], row[3]))
    return [
        GeometryItem(
            ref=index,
            section=section,  # type: ignore[arg-type]
            extend_id=extend_id,
            page=page,
            cfg=cfg,
        )
        for index, (page, _order, section, extend_id, cfg) in enumerate(rows)
    ]


def format_geometry_listing(
    items: list[GeometryItem],
    page_renders: list[PageRender],
) -> str:
    """Render the numbered field list the model answers against.

    Boxes are quoted in PDF points purely so the model can tell two nearby
    blanks apart; it is told never to echo or change them.
    """
    scale_by_page: dict[int, tuple[float, float]] = {}
    for render in page_renders:
        if render.width_px > 0 and render.height_px > 0:
            scale_by_page[render.page_index] = (
                render.width_pt / render.width_px,
                render.height_pt / render.height_px,
            )

    lines: list[str] = []
    for item in items:
        sx, sy = scale_by_page.get(item.page, (1.0, 1.0))
        cfg = item.cfg
        left = float(cfg.get("x") or 0) * sx
        top = float(cfg.get("y") or 0) * sy
        width = float(cfg.get("width") or 0) * sx
        height = float(cfg.get("height") or 0) * sy
        parts = [
            f"#{item.ref}",
            f"type={_SECTION_TO_KIND.get(item.section, 'text')}",
            f"page={item.page}",
            f"bbox_pt=({left:.0f},{top:.0f},{width:.0f}x{height:.0f})",
            f"detected_id={item.extend_id}",
        ]
        note = cfg.get("description") or cfg.get("label")
        if note:
            parts.append(f'context="{str(note)[:160]}"')
        lines.append(" ".join(parts))
    return "\n".join(lines)


def build_semantic_user_parts(
    page_renders: list[PageRender],
    items: list[GeometryItem],
    *,
    fields_definition: dict | None,
    batch_index: int,
    batch_count: int,
) -> list:
    """Build the multimodal user message for one semantic batch."""
    user_parts: list = []
    for render in page_renders:
        user_parts.append(f"--- Page {render.page_index} (0-indexed) ---")
        user_parts.append(
            BinaryContent(data=render.image_png, media_type="image/png"),
        )

    batch_note = ""
    if batch_count > 1:
        batch_note = (
            f"\n\nThis is batch {batch_index + 1} of {batch_count}. Only the "
            "fields listed below are in scope for this request."
        )

    prompt_text = (
        "The fillable areas on the page images above have already been located "
        "and measured. Here they are, one per line:\n\n"
        + format_geometry_listing(items, page_renders)
        + "\n\nFor each entry return its `ref` number plus field_id, label, "
        "placeholder, description, kind, required, signer_role and auto_fill "
        "(text-like fields only). Do not return coordinates." + batch_note
    )

    if fields_definition:
        field_hints = _extract_field_hints(fields_definition)
        if field_hints:
            prompt_text += (
                f"\n\nExpected field IDs and labels for reference:\n{field_hints}"
                "\n\nReuse these field IDs whenever a listed field clearly matches."
            )

    user_parts.append(prompt_text)
    return user_parts


def merge_semantics(
    items: list[GeometryItem],
    semantic_fields: list[SemanticField],
) -> tuple[DetectedOverlayConfig, dict[str, bool], SemanticMergeStats]:
    """Combine Extend geometry with Claude semantics, keyed by ``ref``.

    Geometry always wins: a box is copied verbatim from its
    :class:`GeometryItem`. Semantics only decide the id, the metadata and which
    structure the field lands in.

    Returns the merged config, a ``{storage_id: required}`` map (``required``
    has no home on the pixel models, so it rides alongside), and merge stats.
    """
    by_ref: dict[int, SemanticField] = {}
    valid_refs = {item.ref for item in items}
    stats = SemanticMergeStats(geometry_count=len(items))

    for semantic in semantic_fields:
        ref = int(semantic.ref)
        if ref not in valid_refs:
            stats.dropped_invented += 1
            continue
        if ref in by_ref:
            stats.duplicate_refs += 1
            continue
        by_ref[ref] = semantic

    if stats.dropped_invented or stats.duplicate_refs:
        logger.info(
            "overlay_semantic_refs_discarded",
            invented=stats.dropped_invented,
            duplicates=stats.duplicate_refs,
            geometry_count=len(items),
        )

    merged = DetectedOverlayConfig(page_count=1)
    required_by_id: dict[str, bool] = {}
    taken: dict[str, set[str]] = {
        "fields": set(),
        "checkboxes": set(),
        "signatures": set(),
    }

    for item in items:
        semantic = by_ref.get(item.ref)
        if semantic is None:
            stats.unlabelled_count += 1
            kind = _SECTION_TO_KIND.get(item.section, "text")
            field_id = sanitize_field_id(item.extend_id, fallback=f"field_{item.ref}")
            meta: dict[str, Any] = {"label": titleise(item.extend_id)}
            required = False
        else:
            stats.labelled_count += 1
            kind = semantic.kind if semantic.kind in _KIND_TO_SECTION else "text"
            field_id = sanitize_field_id(
                semantic.field_id,
                fallback=sanitize_field_id(
                    item.extend_id, fallback=f"field_{item.ref}"
                ),
            )
            if kind == "radio" and semantic.radio_group and "::" not in field_id:
                group = sanitize_field_id(
                    semantic.radio_group, fallback=f"group_{item.ref}"
                )
                field_id = f"{group}::{field_id}"
            meta = {
                "label": semantic.label or titleise(field_id),
                "placeholder": semantic.placeholder,
                "description": semantic.description,
                "signer_role": semantic.signer_role,
                "auto_fill": semantic.auto_fill,
            }
            required = bool(semantic.required)

        section = _KIND_TO_SECTION.get(kind, "fields")
        stats.by_kind[kind] = stats.by_kind.get(kind, 0) + 1

        # Never auto-fill a tick box — matches the pure-vision pipeline's rule.
        if section == "checkboxes":
            meta.pop("auto_fill", None)

        cfg: dict[str, Any] = {
            "page": item.page,
            "x": float(item.cfg.get("x") or 0),
            "y": float(item.cfg.get("y") or 0),
            "width": float(item.cfg.get("width") or 0),
            "height": float(item.cfg.get("height") or 0),
        }
        cfg.update({key: value for key, value in meta.items() if value})

        unique_id = _unique_field_id(taken[section], field_id, item.page)
        taken[section].add(unique_id)

        if section == "signatures":
            merged.signatures[unique_id] = DetectedSignatureFieldPixel(**cfg)
        elif section == "checkboxes":
            merged.checkboxes[unique_id] = DetectedCheckboxFieldPixel(**cfg)
        else:
            cfg["max_lines"] = TEXTAREA_MAX_LINES if kind == "textarea" else 1
            merged.fields[unique_id] = DetectedTextFieldPixel(**cfg)

        if required:
            required_by_id[unique_id.split("::", 1)[0]] = True

    merged.page_count = max([1, *(item.page + 1 for item in items)])
    return merged, required_by_id, stats


def apply_required_to_field_metadata(
    field_metadata: dict[str, dict[str, Any]],
    required_by_id: dict[str, bool],
) -> dict[str, dict[str, Any]]:
    """Fold ``required`` into field_metadata built by the shared helper.

    ``required`` is not one of ``FIELD_META_KEYS`` (the pure-vision pipeline
    never produced it), so it is applied here rather than by widening the
    shared builder and changing the Claude path's output.
    """
    for storage_id, is_required in required_by_id.items():
        if not is_required:
            continue
        entry = field_metadata.setdefault(storage_id, {})
        entry["required"] = True
    return field_metadata


async def run_semantic_pass(
    page_renders: list[PageRender],
    items: list[GeometryItem],
    *,
    api_key: str,
    fields_definition: dict | None = None,
    pages_per_batch: int,
    deadline: float,
    on_progress: Any = None,
    usage: dict[str, int] | None = None,
) -> tuple[list[SemanticField], int, int, list[int]]:
    """Label Extend-detected fields in page batches.

    Mirrors the vision pipeline's batching contract: one call per
    ``pages_per_batch`` pages, a per-batch timeout, and an overall ``deadline``
    (``time.monotonic()`` based) after which remaining batches are skipped
    rather than blowing the job's time budget. Returns the labelled fields,
    accumulated input/output tokens, and the pages whose batch timed out.
    """
    import asyncio

    from src.services.overlay_ai_service import _chunk_page_renders, _emit_progress

    agent = _get_semantic_agent(api_key)
    batches = _chunk_page_renders(page_renders, pages_per_batch)
    items_by_page: dict[int, list[GeometryItem]] = {}
    for item in items:
        items_by_page.setdefault(item.page, []).append(item)

    labelled: list[SemanticField] = []
    input_tokens = 0
    output_tokens = 0
    timed_out_pages: list[int] = []

    def _publish_usage() -> None:
        # The semantic pass is the only Claude call the hybrid engine makes, so
        # its running totals ARE the job's Claude token usage. Published after
        # every batch so a job that dies mid-run still bills what it spent.
        if usage is not None:
            usage["input_tokens"] = input_tokens
            usage["output_tokens"] = output_tokens

    for batch_index, batch_renders in enumerate(batches):
        page_indexes = [r.page_index for r in batch_renders]
        batch_items = [
            item for page in page_indexes for item in items_by_page.get(page, [])
        ]
        if not batch_items:
            continue

        page_range = _format_page_range(page_indexes)
        remaining = deadline - time.monotonic()
        if remaining < 8:
            logger.warning(
                "overlay_semantic_deadline_reached",
                batch_index=batch_index,
                page_indexes=page_indexes,
            )
            timed_out_pages.extend(page_indexes)
            continue

        await _emit_progress(
            on_progress,
            {
                "stage": "detecting",
                "message": f"Labelling fields on {page_range}…",
                "page_indexes": page_indexes,
                "page_status": "detecting",
                "current_page_index": page_indexes[0] if page_indexes else None,
            },
        )

        user_parts = build_semantic_user_parts(
            batch_renders,
            batch_items,
            fields_definition=fields_definition,
            batch_index=batch_index,
            batch_count=len(batches),
        )
        timeout = min(SEMANTIC_BATCH_TIMEOUT_SECONDS, max(5.0, remaining - 5.0))
        try:
            async with asyncio.timeout(timeout):
                result = await agent.run(user_parts)
        except TimeoutError:
            timed_out_pages.extend(page_indexes)
            logger.warning(
                "overlay_semantic_batch_timeout",
                batch_index=batch_index,
                page_indexes=page_indexes,
                timeout_seconds=timeout,
            )
            await _emit_progress(
                on_progress,
                {
                    "stage": "detecting",
                    "message": f"Timed out labelling {page_range}",
                    "page_indexes": page_indexes,
                    "page_status": "failed",
                    "current_page_index": page_indexes[-1],
                },
            )
            continue

        batch_output: SemanticOverlay = result.output
        labelled.extend(batch_output.fields)
        batch_in, batch_out = _usage_tokens(result)
        input_tokens += batch_in
        output_tokens += batch_out
        _publish_usage()

        logger.info(
            "overlay_semantic_batch_complete",
            batch_index=batch_index,
            page_indexes=page_indexes,
            geometry_count=len(batch_items),
            labelled_count=len(batch_output.fields),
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
                "field_counts": {
                    page: len(items_by_page.get(page, [])) for page in page_indexes
                },
                "current_page_index": page_indexes[-1] if page_indexes else None,
            },
        )

    return labelled, input_tokens, output_tokens, timed_out_pages
