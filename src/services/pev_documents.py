"""Where a Previous Employment Verification file is filed.

Two writers file one: the employer's signed PEV form (``public.py``) and the
attempt-log report generated from the PEV tab (``pev.py``). Both ask here
rather than deciding for themselves, because a Documents tab only shows a file
filed against its own entity type, and puts any type missing from the carrier's
required list under "Other" — which is where the report sat while it was filed
as its own ``"PEV Report"`` type (ENG-774).
"""

from __future__ import annotations

from typing import Any

from fleetmule_core.constants.required_documents import (
    match_document_type,
    resolve_effective_required_types,
)
from fleetmule_core.models.document import EntityType
from fleetmule_core.models.driver import Driver
from fleetmule_core.services.hiring_service import PIPELINE_STAGES

#: The slot's name in every platform default list.
PEV_DOC_TYPE = "Pre-employment verification"

# Spellings that name the same slot, in preference order. PEV reads as
# "Previous Employment Verification" across the product, so a carrier whose
# list carries that name means this slot.
_PEV_SLOT_SPELLINGS: tuple[str, ...] = (
    PEV_DOC_TYPE,
    "Previous employment verification",
)


def pev_document_entity_type(driver: Driver) -> EntityType:
    """File against the candidate while the record is in hiring, the driver after.

    The candidate and driver profiles each list one entity type, and hiring
    re-files a candidate's documents as the driver's only at the moment of
    hire. The PEV tab is on the driver profile too, and an employer can answer
    after the start date, so a file written as ``candidate`` for someone
    already hired would show on neither profile.
    """
    if driver.lifecycle_stage in PIPELINE_STAGES:
        return EntityType.candidate
    return EntityType.driver


def pev_document_type(settings: dict[str, Any] | None, entity_type: EntityType) -> str:
    """Return the carrier's spelling of the PEV slot for *entity_type*.

    Falls back to ``PEV_DOC_TYPE`` when the carrier's list carries none of the
    spellings, so the file lands where every default carrier keeps it rather
    than under a name nobody configured.
    """
    available = resolve_effective_required_types(settings, entity_type.value)
    for spelling in _PEV_SLOT_SPELLINGS:
        matched = match_document_type(available, spelling)
        if matched is not None:
            return matched
    return PEV_DOC_TYPE
