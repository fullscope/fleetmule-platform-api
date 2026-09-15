"""Read-assembly for "this person also exists under another record".

Both the candidate profile and the driver profile show the same warning, and a
candidate becomes a driver without the question changing, so the assembly lives
here rather than in one of those two endpoint modules (same reasoning as
``attribution_read``).

Read-only.  Nothing is merged or moved — see
``fleetmule_core.services.driver_service.find_possible_duplicates`` for why the
split happens in the first place.
"""

from fleetmule_core.models.driver import Driver
from fleetmule_core.services import driver_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.schemas.driver import PossibleDuplicateRead


async def list_possible_duplicates(
    db: AsyncSession, driver: Driver
) -> list[PossibleDuplicateRead]:
    """Return the other live records at this carrier that look like ``driver``."""
    others = await driver_service.find_possible_duplicates(db, driver=driver)
    return [
        PossibleDuplicateRead(
            id=other.id,
            first_name=other.first_name,
            last_name=other.last_name,
            email=other.email,
            license_number=other.license_number,
            lifecycle_stage=(
                other.lifecycle_stage.value if other.lifecycle_stage else None
            ),
            status=other.status.value if other.status else None,
            created_at=other.created_at,
            match_reasons=driver_service.duplicate_match_reasons(driver, other),
        )
        for other in others
    ]
