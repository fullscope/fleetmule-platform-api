"""FMCSA National Registry medical-examiner lookup.

``GET /carriers/{client_id}/medical-examiners/{registry_number}`` checks the
number printed on a driver's DOT medical certificate against the FMCSA
National Registry of Certified Medical Examiners, and optionally whether the
examiner was certified on the exam date.

**Permission.** ``documents.upload``: this is a live lookup and every cold
one is a paid captcha solve, so it needs the permission to file documents
rather than the read-only ``documents.view``. Persisted results are readable
with ``documents.view`` through the document routes
(``GET /documents/{document_id}/examiner-verification`` and the
``examiner_verification`` field of a document).

**No ``agent:*`` tag.** The registry is an unofficial API protected by a
captcha we solve through a paid service; it is kept to people checking a
certificate until someone decides a model should call it too.
"""

from datetime import date
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fleetmule_core.integrations.nrcme import (
    MedicalExaminerVerification,
    NrcmeError,
    NrcmeInvalidRegistryNumberError,
)

from src.api.deps import ClientDep
from src.deps.rbac import require_carrier_permission
from src.services import nrcme as nrcme_service

logger = structlog.get_logger(__name__)

router = APIRouter()


@router.get(
    "/{registry_number}",
    response_model=MedicalExaminerVerification,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="verify_medical_examiner",
    responses={
        502: {"description": "The FMCSA National Registry could not be reached."}
    },
)
async def verify_medical_examiner(
    client: ClientDep,
    registry_number: Annotated[
        str,
        Path(
            pattern=r"^\d{10}$",
            description="10-digit National Registry number from the medical "
            "certificate.",
        ),
    ],
    exam_date: Annotated[
        date | None,
        Query(
            description="Exam date (YYYY-MM-DD). When given, "
            "`certified_on_date` says whether the examiner was certified then."
        ),
    ] = None,
) -> Any:
    """Look a medical examiner up on the FMCSA National Registry.

    ``found`` is false when the registry has no examiner with this number.
    ``examiner.status`` is ``certified``, ``certified_not_accepting`` or
    ``removed``; ``certified_on_date`` is null unless ``exam_date`` is given.
    """
    client_id = client.id
    try:
        return await nrcme_service.verify_examiner(registry_number, exam_date=exam_date)
    except NrcmeInvalidRegistryNumberError as exc:
        raise HTTPException(status_code=422, detail=exc.user_message) from exc
    except NrcmeError as exc:
        logger.warning(
            "nrcme_lookup_failed",
            client_id=client_id,
            error=type(exc).__name__,
            detail=exc.detail,
        )
        raise HTTPException(status_code=502, detail=exc.user_message) from exc
