"""HTTP half of "merge this person's second record into this one".

The candidate and driver profiles both show the duplicate banner, and a
candidate becomes a driver without the question changing, so both routes land
here (same reasoning as ``duplicate_read``). The merge itself is
``fleetmule_core.services.driver_merge_service.merge_drivers``.
"""

from fastapi import HTTPException, status
from fleetmule_core.exceptions import PermissionDenied as DomainPermissionDenied
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.services import driver_archive, driver_merge_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.schemas.driver import DriverMergeRead

#: Stages in which a record is a candidate: hiring owns it, and archiving it
#: takes ``hiring.manage``. Past them it is a driver, and archiving it takes
#: ``drivers.delete``. Same split as platform-web's ``PIPELINE_STAGES``, which
#: decides which of the two profiles a record opens on.
_HIRING_STAGES = frozenset(
    {
        DriverStatus.lead,
        DriverStatus.screening,
        DriverStatus.background_check,
        DriverStatus.offer,
        DriverStatus.onboarding,
    }
)


async def archive_permission(db: AsyncSession, driver: Driver) -> str:
    """The permission that archives ``driver`` directly, by what it is now.

    An archived record is what it was archived as: an archived candidate (a
    re-applicant's old record, which possible-duplicates offers on purpose)
    is hiring's; an archived driver, or one with no archive entry, is not.
    """
    if driver.status is None or driver.status in _HIRING_STAGES:
        return "hiring.manage"
    if driver.status == DriverStatus.archived:
        if await driver_archive.archived_from(db, driver) in _HIRING_STAGES:
            return "hiring.manage"
    return "drivers.delete"


async def _require_archive_permission(
    db: AsyncSession, actor: User, survivor: Driver, duplicate: Driver
) -> None:
    """403 unless ``actor`` could archive each of the two records directly.

    A merge archives the duplicate for good and rewrites the survivor, so it
    asks for what archiving each one asks for. The route's own gate is not
    enough: neither ``CandidateDep`` nor ``DriverDep`` looks at the stage, so
    the candidate route alone let a recruiter (``hiring.manage``, no
    ``drivers.delete``) archive a hired driver by naming it as the duplicate,
    and the driver route let ``driver_ops`` do the same to a candidate.
    """
    keys = {
        await archive_permission(db, survivor),
        await archive_permission(db, duplicate),
    }
    for key in sorted(keys):
        if not await has_carrier_permission(db, actor, survivor.client_id, key):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="Permission denied"
            )


async def merge_into(
    db: AsyncSession, *, actor: User, survivor: Driver, duplicate_id: int
) -> DriverMergeRead:
    """Merge record ``duplicate_id`` into ``survivor`` (already carrier-checked).

    404 when the duplicate is not a record of the survivor's carrier — the same
    answer as for a record that does not exist, so the id space of other
    carriers is not probeable. 403 unless the caller holds the archive
    permission for both records' kinds (:func:`_require_archive_permission`).
    400 for the refusals the merge explains itself (same record, archived
    survivor, already merged, an order still out).
    """
    duplicate = await Driver.find(db, duplicate_id)
    if duplicate is None or duplicate.client_id != survivor.client_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Record not found"
        )
    await _require_archive_permission(db, actor, survivor, duplicate)
    try:
        result = await driver_merge_service.merge_drivers(
            db,
            actor=actor,
            client_id=survivor.client_id,
            survivor=survivor,
            duplicate=duplicate,
        )
    except DomainPermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Record not found"
        ) from exc
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    await db.commit()
    return DriverMergeRead(
        survivor_id=result.survivor.id,
        merged_id=result.merged.id,
        filled_fields=result.filled_fields,
        moved=result.moved,
    )
