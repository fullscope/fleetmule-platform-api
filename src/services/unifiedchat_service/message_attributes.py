"""Read-modify-write of a message's ``content_attributes``.

``content_attributes`` is one JSON value, so every write replaces all of it.
A call message has several writers that run at once around the end of a call —
the status callback, the recording callbacks, transcription, the summary — and
each rewrites the value it read. Read without a lock, the last commit wins and
silently drops what the others wrote: a recording URL lost under a status
update, a transcript reset to "processing".
"""

from __future__ import annotations

from fleetmule_core.models.uc_message import UcMessage
from sqlmodel.ext.asyncio.session import AsyncSession


async def reread_for_update(db: AsyncSession, message: UcMessage) -> None:
    """Reload ``message``'s attributes and status, locking its row.

    Call it immediately before building the new value, and commit soon after:
    the lock is held until the transaction ends, so nothing slow — a provider
    call, a model call — belongs between this and the commit. A plain
    ``select`` is no substitute: the session hands back the instance it
    already holds, attributes unchanged.
    """
    await db.refresh(
        message,
        attribute_names=["content_attributes", "status"],
        with_for_update=True,
    )
