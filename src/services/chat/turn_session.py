"""The database session of one web chat turn (SR-17).

The turn's in-process tools (carrier memories, ``upload_file_to_platform``,
escalation audit rows, ...) write through ``deps.db``. The request's session is
the wrong one: ``get_db`` never commits, and a ``StreamingResponse`` may outlive
it. So a turn opens a session of its own and this object settles it:

* the turn ends (``on_done``, or ``on_failed`` for a ``Failed``, a crash or Stop)
  -> ``settle()`` commits. A write a tool already reported to the person must not
  roll back silently, so a failed turn commits too (Telegram does the same: its
  handler commits after a handled failure and rolls back only on an escaping
  exception);
* the session is in a failed state (a flush error left it needing a rollback), or
  the commit itself raises -> roll back and log;
* the session is closed on every path: ``settle()`` closes it, and ``aclose()``
  (the stream's done callback, or a request that never produced a stream) is the
  backstop for a turn that ended without either hook.

Everything is idempotent and never raises.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from fleetmule_core.db.session import AsyncSessionPool

logger = structlog.get_logger(__name__)

#: Close tasks started from a synchronous done callback, held until they finish.
_closing: set[asyncio.Task[None]] = set()


class TurnDb:
    def __init__(self, conversation_id: Any) -> None:
        self.conversation_id = conversation_id
        #: Lazy: no connection is taken until a tool (or the user lookup) uses it.
        self.session = AsyncSessionPool()
        self._closed = False

    async def release_connection(self) -> None:
        """End the transaction the setup reads opened (user lookup, deps), so no
        connection sits idle-in-transaction for the whole turn. The session
        takes a new one when a tool next uses it. Never raises."""
        if self._closed:
            return
        try:
            await self.session.commit()
        except Exception:
            logger.warning(
                "chat_turn_db_release_failed",
                conversation_id=str(self.conversation_id),
                exc_info=True,
            )

    async def settle(self) -> None:
        """Commit what the turn wrote (roll back if the session is failed), then
        close. Call from the turn's ``on_done`` / ``on_failed``."""
        if self._closed:
            return
        try:
            if not self.session.is_active:
                # A flush error rolled the inner transaction back on its own.
                logger.warning(
                    "chat_turn_db_rolled_back",
                    conversation_id=str(self.conversation_id),
                    reason="session_in_failed_state",
                )
                await self.session.rollback()
            else:
                await self.session.commit()
        except Exception:
            logger.warning(
                "chat_turn_db_commit_failed",
                conversation_id=str(self.conversation_id),
                exc_info=True,
            )
            try:
                await self.session.rollback()
            except Exception:
                logger.warning(
                    "chat_turn_db_rollback_failed",
                    conversation_id=str(self.conversation_id),
                    exc_info=True,
                )
        await self.aclose()

    async def aclose(self) -> None:
        """Close the session (rolls back anything not committed)."""
        if self._closed:
            return
        self._closed = True
        try:
            await self.session.close()
        except Exception:
            logger.warning(
                "chat_turn_db_close_failed",
                conversation_id=str(self.conversation_id),
                exc_info=True,
            )

    def close_soon(self) -> None:
        """``aclose`` from a synchronous callback (the stream's done callback)."""
        if self._closed:
            return
        task = asyncio.get_running_loop().create_task(self.aclose())
        _closing.add(task)
        task.add_done_callback(_closing.discard)
