"""The application percentage a recruiter sees, recalculated in one place.

``Driver.application_progress`` is written from three sides: the driver
portal while the driver fills in their profile, a recruiter editing the
carrier's copy of the application, and the public consent page. The last two
each recalculated it from the carrier's copy, and disagreed about what to do
with the portal's number — the candidate routes kept the higher of the two,
the public routes overwrote it — so a driver at 80% on the portal dropped to
the near-empty copy's percentage the moment they signed an emailed consent
form. Both now use this.
"""

from fleetmule_core.models.driver import ApplicationStatus, Driver
from sqlalchemy.ext.asyncio import AsyncSession

_SUBMITTED = (ApplicationStatus.submitted, ApplicationStatus.approved)


async def persist_progress(candidate: Driver, app, db: AsyncSession) -> None:
    """Recalculate application progress and persist it on the candidate.

    While the driver is still filling in their application on the driver
    portal, the portal's number is how close they are to applying, and an
    edit made here must not knock it back to what the carrier's own copy
    holds — so the higher of the two stands until the portal reports again.

    A submitted application does not go back down either. The portal judges
    completeness on the driver's profile, not on this copy, so the copy of an
    application submitted there can read short of 100 with nothing missing.
    """
    progress, _, _ = app.get_progress()
    if candidate.portal_progress:
        progress = max(progress, candidate.portal_progress.get("progress") or 0)
    if candidate.application_status in _SUBMITTED:
        progress = max(progress, candidate.application_progress or 0)
    candidate.application_progress = progress
    await candidate.save(db)
