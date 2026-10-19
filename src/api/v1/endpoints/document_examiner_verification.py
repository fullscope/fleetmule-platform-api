"""National Registry verification of a medical card's examiner.

``POST /carriers/{client_id}/documents/{document_id}/examiner-verification``
runs a live registry lookup (a paid captcha solve), persists the result and
files the combined verification PDF as the driver's "FMCSA National Registry"
document. ``GET`` on the same path reads the latest persisted result and never
calls the registry.

**Permissions.** POST needs ``documents.upload`` (live, paid lookup); GET needs
``documents.view``.

**No ``agent:*`` tag**, for the reason given in ``medical_examiners.py``.

Requires fleetmule-core >= the release that ships ``integrations.nrcme`` and
``medical_examiner_verifications``.
"""

from datetime import date
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fleetmule_core.exceptions import ValidationError as CoreValidationError
from fleetmule_core.integrations.nrcme import (
    NrcmeError,
    NrcmeInvalidRegistryNumberError,
)
from fleetmule_core.models.medical_examiner_verification import (
    ExaminerVerificationSource,
)
from fleetmule_core.schemas.medical_examiner_verification import (
    MedicalExaminerVerificationRead,
)
from fleetmule_core.services import medical_examiner_verification_service as store
from pydantic import BaseModel, ConfigDict

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser, DocumentDep
from src.deps.rbac import require_carrier_permission
from src.services.compliance_rescan import dispatch_compliance_rescan
from src.services.examiner_verification import (
    ExaminerVerificationNotApplicable,
    verify_document_examiner,
)

logger = structlog.get_logger(__name__)

router = APIRouter()


class VerifyExaminerRequest(BaseModel):
    """Optional overrides for the number/date read off the card."""

    model_config = ConfigDict(extra="ignore")

    registry_number: str | None = None
    exam_date: date | None = None


@router.post(
    "",
    response_model=MedicalExaminerVerificationRead,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="verify_document_medical_examiner",
    responses={
        422: {
            "description": (
                "Not a medical card, no valid registry number, or the number "
                "needs review and none was entered."
            )
        },
        502: {"description": "The FMCSA National Registry could not be reached."},
    },
)
async def verify_document_medical_examiner(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    document: DocumentDep,
    body: VerifyExaminerRequest | None = None,
) -> Any:
    """Check the medical card's examiner on the FMCSA National Registry now.

    Always a fresh live lookup. A ``registry_number`` or ``exam_date`` that
    differs from what was read off the card (or a number typed to confirm a
    reading flagged for review) is first written back onto the card, with
    confidence 1.0 and a ``registry_number_corrected`` marker, and committed
    before the lookup: if the registry then cannot be reached (502) the
    correction stays and no verification row is stored. A card whose number
    needs review and a body with no number is a 422 with no lookup. The result
    is stored once per (document, registry number, exam date); a re-check updates that row and adds a new
    file to the already-filed "FMCSA National Registry" document.
    """
    client_id = client.id
    try:
        row = await verify_document_examiner(
            db,
            client=client,
            document=document,
            source=ExaminerVerificationSource.manual,
            user=current_user,
            force_lookup=True,
            registry_number=body.registry_number if body else None,
            exam_date=body.exam_date if body else None,
        )
    except ExaminerVerificationNotApplicable as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NrcmeInvalidRegistryNumberError as exc:
        raise HTTPException(status_code=422, detail=exc.user_message) from exc
    except CoreValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NrcmeError as exc:
        logger.warning(
            "nrcme_lookup_failed",
            client_id=client_id,
            error=type(exc).__name__,
            detail=exc.detail,
        )
        raise HTTPException(status_code=502, detail=exc.user_message) from exc

    result = store.to_read(row)
    await db.commit()
    dispatch_compliance_rescan(client_id)
    return result


@router.get(
    "",
    response_model=MedicalExaminerVerificationRead | None,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="get_document_medical_examiner_verification",
)
async def get_document_medical_examiner_verification(
    db: AsyncSessionDep,
    client: ClientDep,
    document: DocumentDep,
) -> Any:
    """Latest stored verification for this document; ``null`` if none.

    Matches the checked medical card and the generated "FMCSA National
    Registry" document. Never calls the registry.
    """
    latest = await store.latest_for_document_ids(
        db, client_id=client.id, document_ids=[document.id]
    )
    row = latest.get(document.id)
    return store.to_read(row) if row else None
