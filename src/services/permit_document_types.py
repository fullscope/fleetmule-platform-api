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

from fleetmule_core.integrations.permits.registry import PORTAL_REGISTRY
from fleetmule_core.models.permit import PermitType

# Canonical permit document_type names by permit_type — mirrors the frontend
# VehiclePermitsTab.PERMIT_DOC_TYPE_BY_PERMIT and the get-document flow. This
# is what every write path stores; see permit_doc_types_for() below for the
# full set of names that count as "this vehicle has the permit" on read.
PERMIT_CANONICAL_DOC_TYPE: dict[str, str] = {
    "oregon": "Oregon weight-mile tax permit",
    "kentucky": "Kentucky weight-distance tax permit",
    "new_mexico": "New Mexico weight-distance tax permit",
    "new_york": "New York highway use tax permit",
    "connecticut": "Connecticut carrier tax permit",
    "california_ctc": "California carrier transport certificate",
}

# Additional required-document names that are the SAME real-world document as a
# portal's permit, and so must count as "this vehicle has that permit".
#
# california_ctc: the portal is CARB Clean Truck Check
# (https://cleantruckcheck.arb.ca.gov — see california_ctc_constants.py), and
# the PDF it issues is California's clean-air compliance certificate. The
# vehicle required-documents list (fleetmule_core.constants.required_documents)
# has carried a generic "Clean air emissions certificate" entry since long
# before the CTC portal existed, so operators and the AI classifier file the
# certificate there rather than under the canonical name above — which is
# itself derived from a stale expansion of "CTC" as "Carrier Transport
# Certificate". Documents filed under the clean-air name were invisible to the
# permits count, which is what made a fully-permitted vehicle read "4 / 5".
#
# Note this is deliberately two-way-lossy: a vehicle carrying a CARB clean-air
# certificate obtained OUTSIDE the CTC portal now also counts as CTC-ready.
# That is the intended reading — the column answers "is this vehicle's
# California clean-air compliance on file?", not "did we fetch it ourselves".
PERMIT_DOC_TYPE_ALIASES: dict[str, set[str]] = {
    "california_ctc": {"Clean air emissions certificate"},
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


def portal_display_name(permit_type: str) -> str | None:
    """Registry display name for a permit_type (``"Kentucky KYU"``), or None.

    Returns None for permit types with no portal registry entry (e.g. the
    hypothetical ``"connecticut"``, which has a canonical document_type but no
    portal integration).
    """
    try:
        info = PORTAL_REGISTRY.get(PermitType(permit_type))
    except ValueError:
        return None
    return info.name if info else None


def permit_doc_types_for(permit_type: str, *, include_aliases: bool = True) -> set[str]:
    """Lowercased ``document_type`` strings that count as a real permit doc
    for this ``permit_type``.

    Four accepted forms, all of which exist in the wild:

    * the canonical name (``"Kentucky weight-distance tax permit"``) — what
      every current write path stores;
    * the legacy ``"{permit_type} Permit"`` form (``"kentucky Permit"``);
    * the legacy ``"{portal display name} Permit"`` form
      (``"Kentucky KYU Permit"``) written by the permit automation task before
      the canonical mapping landed, and still written by the dormant sync-HTTP
      branch of ``get_permit_document``;
    * any alias in ``PERMIT_DOC_TYPE_ALIASES`` — a differently-named required
      document that is the same real-world artifact as the portal's permit
      (``"Clean air emissions certificate"`` for CARB Clean Truck Check).

    Documents stored under the last two forms were previously invisible to
    every "does this vehicle have the permit?" check, which is what made the
    vehicle-list Permits column under-count.

    A ``"{portal display name} permit attempt"`` failure proof intentionally
    does NOT match — matching is on the exact (lowercased) string, and
    ``"kentucky kyu permit attempt"`` is not ``"kentucky kyu permit"``.

    Pass ``include_aliases=False`` for write-side callers that mutate the
    documents they match. Aliases name documents this system never wrote — an
    operator's own upload under a different required-document card — and
    superseding one would silently expire a document nobody asked us to touch.
    """
    forms = {f"{permit_type.lower()} permit"}
    canonical = PERMIT_CANONICAL_DOC_TYPE.get(permit_type)
    if canonical:
        forms.add(canonical.lower())
    display_name = portal_display_name(permit_type)
    if display_name:
        forms.add(f"{display_name.lower()} permit")
    if include_aliases:
        forms.update(a.lower() for a in PERMIT_DOC_TYPE_ALIASES.get(permit_type, ()))
    return forms
