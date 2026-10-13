"""``archived_at`` / ``archived_reason`` on driver and candidate responses.

Neither is a column: when and why a record was archived are on its archive
activity (``fleetmule_core.services.driver_archive``). These fill the two
response fields for the archived rows of a page, in one query.
"""

from typing import Any

from fleetmule_core.models.driver import DriverStatus
from fleetmule_core.services import driver_archive
from sqlmodel.ext.asyncio.session import AsyncSession


async def fill_archive_fields(db: AsyncSession, rows: list[dict[str, Any]]) -> None:
    """Set the two fields on each archived row dict; leave the rest alone."""
    ids = [r["id"] for r in rows if r.get("status") == DriverStatus.archived]
    details = await driver_archive.archive_details(db, ids)
    for row in rows:
        detail = details.get(row["id"])
        if detail is not None:
            row["archived_at"] = detail.archived_at
            row["archived_reason"] = detail.reason


async def fill_archive_fields_on(db: AsyncSession, read: Any) -> None:
    """The same for one response model built from a single record."""
    if getattr(read, "status", None) != DriverStatus.archived:
        return
    detail = (await driver_archive.archive_details(db, [read.id])).get(read.id)
    if detail is not None:
        read.archived_at = detail.archived_at
        read.archived_reason = detail.reason
