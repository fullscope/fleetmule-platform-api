"""Service for AI-powered document label and summary generation.

Generates structured labels and a plain-text summary from already-extracted
document data (not from raw image bytes).  Called after
``document_extraction_service.extract_document_data()`` has run.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import structlog
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Pydantic output models for the AI call
# ---------------------------------------------------------------------------


class GeneratedLabel(BaseModel):
    name: str = Field(
        description=("Short label text, e.g. 'CDL Expires in 12 days', 'Name Mismatch'")
    )
    severity: str = Field(
        description=(
            "'info' for positive/neutral, "
            "'warning' for needs attention, "
            "'danger' for critical issues"
        )
    )
    category: str | None = Field(
        default=None,
        description=(
            "Category: 'expiration', 'mismatch', 'compliance', "
            "'quality', 'missing_data', or null"
        ),
    )


class LabelGenerationResult(BaseModel):
    labels: list[GeneratedLabel] = Field(
        description=(
            "Document labels. Only fire warning/danger when there are real issues. "
            "At most 1-2 info labels for truly important positive findings."
        )
    )
    summary: str = Field(
        description=("1-2 sentence summary of the document contents and key details")
    )


# ---------------------------------------------------------------------------
# Entity context loader
# ---------------------------------------------------------------------------


async def load_entity_context(
    db: AsyncSession,
    entity_type: str,
    entity_id: int | None,
    client_id: int,
) -> dict | None:
    """Load contextual information about the entity for AI label generation.

    Always attempts to load the carrier/client name.  For driver/candidate and
    vehicle entities the relevant record fields are included when ``entity_id``
    is provided.

    Returns a dict such as::

        {
            "carrier_name": "Acme Trucking",
            "driver_name": "John Smith",
            "license_number": "D1234567",
            ...
        }

    Returns ``None`` when nothing useful could be loaded.
    """
    from fleetmule_core.models.client import Client
    from fleetmule_core.models.driver import Driver, Vehicle

    context: dict = {}

    # Always try to load the carrier name
    try:
        client = await Client.find(db, client_id)
        if client:
            context["carrier_name"] = client.name
            if client.usdot_number:
                context["usdot_number"] = client.usdot_number
            if client.mc_number:
                context["mc_number"] = client.mc_number
    except Exception as exc:
        logger.warning(
            "entity_context_client_load_failed",
            client_id=client_id,
            error=str(exc),
        )

    if entity_id is None:
        return context or None

    entity_type_lower = entity_type.lower() if entity_type else ""

    if entity_type_lower in ("driver", "candidate"):
        try:
            driver = await Driver.find(db, entity_id)
            if driver:
                full_name = f"{driver.first_name} {driver.last_name}".strip()
                if full_name:
                    context["driver_name"] = full_name
                if driver.license_number:
                    context["license_number"] = driver.license_number
                if driver.license_state:
                    context["license_state"] = driver.license_state
                if driver.date_of_birth:
                    dob = driver.date_of_birth
                    context["date_of_birth"] = (
                        dob.date().isoformat() if hasattr(dob, "date") else str(dob)
                    )
        except Exception as exc:
            logger.warning(
                "entity_context_driver_load_failed",
                entity_id=entity_id,
                error=str(exc),
            )

    elif entity_type_lower == "vehicle":
        try:
            vehicle = await Vehicle.find(db, entity_id)
            if vehicle:
                if vehicle.vin:
                    context["vin"] = vehicle.vin
                if vehicle.make:
                    context["make"] = vehicle.make
                if vehicle.model:
                    context["model"] = vehicle.model
                if vehicle.year:
                    context["year"] = vehicle.year
                if vehicle.unit_number:
                    context["unit_number"] = vehicle.unit_number
        except Exception as exc:
            logger.warning(
                "entity_context_vehicle_load_failed",
                entity_id=entity_id,
                error=str(exc),
            )

    return context or None


# ---------------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------------


async def generate_labels_and_summary(
    extracted_data: dict,
    document_type: str,
    entity_context: dict | None = None,
) -> tuple[list[dict], str]:
    """Use AI to generate labels and a summary for a document.

    Analyses the already-extracted fields dict — no image bytes required.

    Args:
        extracted_data: The extracted fields dict from ``process_document()``.
        document_type: Human-readable type, e.g. "CDL", "Medical Card".
        entity_context: Optional context about the owning entity (carrier name,
            driver info, vehicle info) used for mismatch detection.

    Returns:
        Tuple of ``(labels_list, summary_string)`` where each label dict has
        keys: ``name``, ``severity``, ``category``, ``source``, ``created_at``.
    """
    from src.services.agents.vision_agent import vision_agent

    today_iso = date.today().isoformat()

    extracted_json = json.dumps(extracted_data, default=str, indent=2)
    context_json = (
        json.dumps(entity_context, default=str, indent=2)
        if entity_context
        else "Not available"
    )

    prompt = f"""You are a trucking compliance assistant. Analyse the extracted data from a document and return structured labels plus a brief summary.

TODAY'S DATE: {today_iso}

DOCUMENT TYPE: {document_type}

EXTRACTED DATA:
{extracted_json}

ENTITY CONTEXT (carrier / driver / vehicle info already on file):
{context_json}

---

LABEL RULES — be CONSERVATIVE. Only create labels when something genuinely warrants attention.

1. EXPIRATION
   - If the document has an expiration_date or registration_expiry, compare it to today ({today_iso}).
   - Past: severity "danger", category "expiration"  (e.g. "CDL Expired on 2025-01-15")
   - Within 30 days: severity "danger", category "expiration"
   - 31-60 days: severity "warning", category "expiration"
   - 61-90 days: severity "warning", category "expiration"  (label optional, only if useful)
   - More than 90 days away: do NOT create an expiration label.

2. NAME MISMATCH
   - If entity_context contains a driver_name, compare it (case-insensitive, ignore middle names) to
     names extracted from the document (first_name+last_name, full_name, driver_name, owner_name, etc.).
   - Fire a "warning" label only when there is a clear mismatch (not just formatting differences).
   - category: "mismatch"

3. MISSING CRITICAL FIELDS
   - Only flag truly critical null fields for this document type (e.g. license_number on a CDL).
   - severity "warning", category "missing_data"
   - Do NOT flag optional or cosmetic fields.

4. LOW CONFIDENCE
   - If confidence_score < 0.7, create one "warning" label: "Low extraction confidence (<the score>)"
   - category: "quality"

5. QUALITY ISSUES
   - If quality_issues list is non-empty, create one "warning" label summarising the issues.
   - category: "quality"

6. LIMITED TERM CDL
   - If is_limited_term is true, create one "warning" label: "Limited Term CDL"
   - category: "compliance"

7. MEDICAL CARD — non-qualified determination
   - If determination is not null and not "qualified" (case-insensitive), fire a "danger" label.
   - category: "compliance"

8. INFO LABELS
   - At most 1-2 info labels for genuinely important positive findings (e.g. "Valid through 2028", "All fields extracted").
   - If the document looks fine and nothing stands out, return 0 info labels.

CRITICAL: Do NOT spam labels. If everything looks good, returning 0-1 labels is perfectly fine.

SUMMARY RULES
- 1-2 factual sentences describing what the document is and its key details.
- Include names, dates, numbers where relevant.
- Do NOT editorialize or repeat the label content.

Return JSON matching the required output schema.
"""

    result = await vision_agent.run(prompt, output_type=LabelGenerationResult)
    parsed: LabelGenerationResult = result.output

    now_iso = datetime.now(UTC).isoformat()
    labels_list: list[dict] = [
        {
            "name": lbl.name,
            "severity": lbl.severity,
            "category": lbl.category,
            "source": "ai",
            "created_at": now_iso,
        }
        for lbl in parsed.labels
    ]

    logger.info(
        "label_generation_complete",
        document_type=document_type,
        label_count=len(labels_list),
    )

    return labels_list, parsed.summary
