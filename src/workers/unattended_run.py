"""The one place an unattended Molly run is made (CS-20).

``agent_runner`` and ``event_agent_runner`` each make **one**
``Molly.run_unattended`` call; everything between the prompt and the outcome is
``fleetmule_agents``' (the chat turn runner: its limits, retries, wrap-up at the
usage budget and error table). This module holds the three host pieces that call
needs and nothing else:

* :func:`get_unattended_molly`, the worker's ``Molly`` per usage source;
* :class:`UnattendedUsageSink`, which books the run's usage row (core's
  ``WebChatUsageSink`` under the source the runners always wrote);
* :class:`UnattendedRunFailed`, what a ``Failed`` turn becomes so each runner's
  existing failure path records it on the run row.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import TYPE_CHECKING, Any

import structlog
from fleetmule_core.services.chat import WebChatUsageSink

if TYPE_CHECKING:
    from fleetmule_agents import Failed, Molly

logger = structlog.get_logger()

#: The run's time budget. Under the Celery soft limit (1500s) so the turn ends
#: itself with a tagged failure, and its wrap-up has time to report, before Celery
#: interrupts it.
RUN_BUDGET_SECONDS = 1400.0

#: ``usage_metadata`` key naming whom the run's usage row is booked to. A run that
#: acts as Molly's service user is still billed to the person whose automation it
#: is; the sink moves it out of the row's metadata onto ``user_id``.
BILLED_USER_KEY = "billed_user_id"


class UnattendedRunFailed(RuntimeError):
    """The run ended without an outcome (``Failed``); the message is for the run
    row and the automations UI, so it names the cause rather than the tag alone."""


def failure_message(failed: Failed) -> str:
    """What to record on the run row for a turn that ended in ``Failed``."""
    detail = (failed.detail or "").strip()
    return f"{failed.tag}: {detail}" if detail else failed.tag


class UnattendedUsageSink(WebChatUsageSink):
    """Core's web-chat sink, booking under *source* and to the run's owner."""

    async def record(self, usage: Any) -> None:
        metadata = dict(getattr(usage, "metadata", None) or {})
        if BILLED_USER_KEY in metadata:
            # Even ``None``: a platform-seeded trigger has no author, and its rows
            # have never named a user.
            billed = metadata.pop(BILLED_USER_KEY)
            usage = dataclasses.replace(usage, user_id=billed, metadata=metadata)
        await super().record(usage)


_mollys: dict[str, Molly] = {}
_loop_id: int | None = None


def get_unattended_molly(source: str) -> Molly:
    """This worker's ``Molly`` for runs booked under *source*.

    One per source (the sink carries it) and per event loop: a Celery task runs on
    ``run_async``'s persistent loop, but if that loop is ever replaced, a model
    chain cached on the old one holds HTTP clients bound to a loop that is gone.
    A new loop therefore drops the cached Mollys and the model cache with them.
    """
    global _loop_id
    from fleetmule_agents import UNATTENDED_SURFACE, Molly
    from fleetmule_agents.core.model_factory import clear_model_cache

    loop_id = id(asyncio.get_running_loop())
    if _loop_id is not None and _loop_id != loop_id:
        logger.info("unattended_molly_loop_changed")
        _mollys.clear()
        clear_model_cache()
    _loop_id = loop_id
    if source not in _mollys:
        _mollys[source] = Molly(
            surface=UNATTENDED_SURFACE, usage=UnattendedUsageSink(source=source)
        )
    return _mollys[source]
