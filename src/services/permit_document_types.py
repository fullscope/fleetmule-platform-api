"""Canonical ``document_type`` names for vehicle permit documents.

Single source of truth for mapping a ``VehiclePermit.permit_type`` value
(e.g. ``"oregon"``, ``"new_york"``) to the human-readable
``EntityDocument.document_type`` string that gets stored when a permit
document is attached to a vehicle.

Previously this mapping was duplicated in three places (with different
fallback behaviour when a permit_type had no canonical entry):

- ``src/services/permit_document_service.py`` wrote the raw snake_case
  ``f"{permit.permit_type} Permit"`` (e.g. ``"new_york Permit"``).
- ``src/workers/tasks/permit_automation.py`` had its own
  ``_PERMIT_DOC_TYPE_MAP`` with a portal-display-name fallback.
- ``src/api/v1/endpoints/vehicles.py`` defined the *canonical* names (mirrors
  the frontend's ``VehiclePermitsTab.PERMIT_DOC_TYPE_BY_PERMIT``) used to
  match a vehicle's existing documents against configured permit portals.

This module consolidates all three. The canonical names below MUST stay in
sync with the frontend's ``PERMIT_DOC_TYPE_BY_PERMIT`` map — do not rename
values here without a corresponding frontend change.
"""

from __future__ import annotations

# Canonical permit document_type names by permit_type — mirrors the frontend
# VehiclePermitsTab.PERMIT_DOC_TYPE_BY_PERMIT and the get-document flow. A
# vehicle "has" a portal's permit when it carries an EntityDocument whose type
# matches the canonical name OR the legacy "{permit_type} Permit" form. A
# "{portal} permit attempt" proof intentionally does NOT match.
PERMIT_CANONICAL_DOC_TYPE: dict[str, str] = {
    "oregon": "Oregon weight-mile tax permit",
    "kentucky": "Kentucky weight-distance tax permit",
    "new_mexico": "New Mexico weight-distance tax permit",
    "new_york": "New York highway use tax permit",
    "connecticut": "Connecticut carrier tax permit",
    "california_ctc": "California carrier transport certificate",
}


def canonical_permit_document_type(permit_type: str) -> str:
    """Canonical ``EntityDocument.document_type`` for a permit_type.

    Falls back to a humanized title-case form (``"New York Permit"``) for
    permit types with no canonical entry above, rather than the raw
    snake_case ``permit_type`` (``"new_york Permit"``).
    """
    canonical = PERMIT_CANONICAL_DOC_TYPE.get(permit_type)
    if canonical:
        return canonical
    return f"{permit_type.replace('_', ' ').title()} Permit"


def permit_doc_types_for(permit_type: str) -> set[str]:
    """Lowercased ``document_type`` strings that count as a real permit doc
    for this ``permit_type`` — the canonical name plus the legacy
    ``"{permit_type} Permit"`` form written by older code (and any documents
    already stored in the DB using that form).
    """
    forms = {f"{permit_type.lower()} permit"}
    canonical = PERMIT_CANONICAL_DOC_TYPE.get(permit_type)
    if canonical:
        forms.add(canonical.lower())
    return forms
