"""HTTP half of "merge this person's second record into this one".

The candidate and driver profiles both show the duplicate banner, and a
candidate becomes a driver without the question changing, so both routes land
here (same reasoning as ``duplicate_read``). The merge itself is
``fleetmule_core.services.driver_merge_service.merge_drivers``.
"""

from fastapi import HTTPException, status
from fleetmule_core.exceptions import PermissionDenied as DomainPermissionDenied
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.user import User
from fleetmule_core.services import driver_merge_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.schemas.driver import DriverMergeRead


async def merge_into(
    db: AsyncSession, *, actor: User, survivor: Driver, duplicate_id: int
) -> DriverMergeRead:
    """Merge record ``duplicate_id`` into ``survivor`` (already carrier-checked).

    404 when the duplicate is not a record of the survivor's carrier — the same
    answer as for a record that does not exist, so the id space of other
    carriers is not probeable. 400 for the refusals the merge explains itself
    (same record, archived survivor, already merged, an order still out).
    """
    duplicate = await Driver.find(db, duplicate_id)
    if duplicate is None or duplicate.client_id != survivor.client_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Record not found"
        )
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
