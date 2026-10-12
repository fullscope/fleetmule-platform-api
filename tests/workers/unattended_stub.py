"""A stand-in for the worker's ``Molly`` (CS-20).

An unattended run is one ``Molly.run_unattended`` call, so the runner tests stub
``get_unattended_molly(...)`` and hand back the turn's end: a ``Done`` carrying
the outcome the model chose, or a ``Failed``. Everything else the runners do
(identity, membership, credit, the run row, the owned task, delivery) stays
real.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from fleetmule_agents import Done, Failed
from fleetmule_agents.core.turn_notice import TurnNotice
from fleetmule_agents.unattended import Done as DoneOutcome
from fleetmule_agents.unattended import render
from pydantic_ai.usage import RunUsage

REPORT = "Driver report: all CDLs current, no expirations found this period."


def turn_done(
    output: Any = None,
    *,
    reply: str | None = None,
    input_tokens: int = 10,
    output_tokens: int = 20,
    stopped_at_budget: bool = False,
) -> Done:
    """The end of a turn that chose *output* (default: a ``Done`` outcome)."""
    output = output if output is not None else DoneOutcome(report=REPORT)
    return Done(
        reply=reply if reply is not None else render(output),
        output=output,
        usage=RunUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        stopped_at_budget=stopped_at_budget,
    )


def turn_failed(tag: str = "model_error", detail: str = "provider fell over") -> Failed:
    return Failed(tag=tag, notice=TurnNotice.INTERRUPTED, detail=detail)


def fake_molly(end: Any) -> MagicMock:
    """A ``Molly`` whose ``run_unattended`` ends in *end* (or raises it)."""
    molly = MagicMock(name="molly")
    if isinstance(end, BaseException):
        molly.run_unattended = AsyncMock(side_effect=end)
    else:
        molly.run_unattended = AsyncMock(return_value=end)
    return molly


def request_of(molly: MagicMock) -> Any:
    """The ``UnattendedRequest`` the runner made, asserting it made one."""
    assert molly.run_unattended.await_args is not None, (
        "Molly was never run - a preflight failed first"
    )
    return molly.run_unattended.await_args.args[0]
