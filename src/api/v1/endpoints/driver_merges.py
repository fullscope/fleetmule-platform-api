"""Merge a second record for the same person into a driver or candidate.

The duplicate banner on both profiles (``possible-duplicates``) says a
person's history is split across two rows; these routes are how the carrier
folds them together. Same prefixes as the driver and candidate routers, but
mounted without an ``agent:*`` tag: a merge archives a record for good and
moves its whole history on a judgement that two records are one person, which
is the carrier's call rather than a tool for a model. The work is
``fleetmule_core.services.driver_merge_service.merge_drivers``; see
``src.services.record_merge`` for the HTTP mapping.

Mounted only once the ``fleetmule-core`` pin carries the merge service — see
``_DRIVER_MERGE_IN_CORE`` in ``api.py``.
"""

from typing import Any

from fastapi import APIRouter, Depends

from src.api.deps import AsyncSessionDep, CandidateDep, CurrentUser, DriverDep
from src.deps.rbac import require_carrier_permission
from src.schemas.driver import DriverMergeRead, DriverMergeRequest
from src.services import record_merge

drivers_router = APIRouter()
candidates_router = APIRouter()


@drivers_router.post(
    "/{driver_id}/merge",
    response_model=DriverMergeRead,
    dependencies=[Depends(require_carrier_permission("drivers.delete"))],
    operation_id="merge_driver_records",
)
async def merge_driver_records(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
    body: DriverMergeRequest,
) -> Any:
    """Merge another record for the same person into this driver.

    This driver keeps its id, stage and every value it has; its blank fields
    are filled from the other record, and the other record's application,
    documents, PEV, activity and history move here. The other record is then
    archived and cannot be restored. Gated on ``drivers.delete``, the
    permission that archives a driver — and, when the other record is still a
    candidate, on ``hiring.manage`` too (``record_merge``).
    """
    return await record_merge.merge_into(
        db, actor=current_user, survivor=driver, duplicate_id=body.duplicate_id
    )


@candidates_router.post(
    "/{candidate_id}/merge",
    response_model=DriverMergeRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="merge_candidate_records",
)
async def merge_candidate_records(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: CandidateDep,
    body: DriverMergeRequest,
) -> Any:
    """Merge another record for the same person into this candidate.

    Same as the driver route, gated on ``hiring.manage``, the permission that
    archives a candidate — and, when either record is already a driver, on
    ``drivers.delete`` too (``record_merge``).
    """
    return await record_merge.merge_into(
        db, actor=current_user, survivor=candidate, duplicate_id=body.duplicate_id
    )
