"""Every pydantic-ai run in ``src/`` is bounded by a usage limit, or says why not.

A run with no ``usage_limits`` is bounded only by the model deciding to stop.
Web chat was one (``adapter.run_stream_native`` with none), and cron runs that
*did* have one died at it with nothing delivered (PAI-B2). The check is a walk
over ``src/``: any ``.run`` / ``.run_sync`` / ``.run_stream*`` / ``.iter`` call in
a module that imports ``pydantic_ai`` must pass ``usage_limits=``, unless it is
listed below with the reason it is safe.

The allowed exceptions are all the same kind: a single-shot agent with no tools.
Its request count is bounded by its output retries, there is no tool loop to
compound context, and a token cap on one request only discards a paid answer.
Adding a tool to one of them removes it from this list.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

RUN_METHODS = {
    "run",
    "run_sync",
    "run_stream",
    "run_stream_sync",
    "run_stream_events",
    "run_stream_native",
    "iter",
}

_SINGLE_SHOT = "tool-less single-shot agent; no tool loop, requests bounded by retries"

#: (path under src/, receiver as written) -> why it passes no ``usage_limits``.
ALLOWED_EXCEPTIONS: dict[tuple[str, str], str] = {
    ("services/claim_analysis.py", "_analysis_agent"): _SINGLE_SHOT,
    ("services/incident_scan.py", "vision_agent"): _SINGLE_SHOT,
    ("services/overlay_ai_service.py", "agent"): _SINGLE_SHOT,
    (
        "services/unifiedchat_service/calls/audio_transcription.py",
        "_transcription_agent",
    ): _SINGLE_SHOT,
    (
        "services/unifiedchat_service/calls/summary.py",
        "_summary_agent",
    ): _SINGLE_SHOT,
    (
        "services/unifiedchat_service/conversation/voice_transcription.py",
        "_get_agent()",
    ): _SINGLE_SHOT,
    ("workers/tasks/agent_digests.py", "agent"): _SINGLE_SHOT,
}


def _imports_pydantic_ai(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "pydantic_ai"
        ):
            return True
        if isinstance(node, ast.Import) and any(
            a.name.startswith("pydantic_ai") for a in node.names
        ):
            return True
    return False


def _runs() -> list[tuple[str, str, int, bool]]:
    """(path, receiver, line, passes usage_limits) for every agent run in src."""
    found = []
    for path in sorted(SRC.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        if not _imports_pydantic_ai(tree):
            continue
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in RUN_METHODS
            ):
                continue
            receiver = ast.get_source_segment(source, node.func.value) or "?"
            passes = any(kw.arg == "usage_limits" for kw in node.keywords)
            found.append(
                (path.relative_to(SRC).as_posix(), receiver, node.lineno, passes)
            )
    return found


class TestEveryRunHasUsageLimits:
    def test_every_run_passes_limits_or_is_a_listed_exception(self):
        unlisted = [
            f"{path}:{line} {receiver}.run(...)"
            for path, receiver, line, passes in _runs()
            if not passes and (path, receiver) not in ALLOWED_EXCEPTIONS
        ]

        assert not unlisted, (
            "agent runs with no usage_limits (pass one from "
            "fleetmule_agents.core.limits, or list the exception with its reason "
            "in ALLOWED_EXCEPTIONS):\n" + "\n".join(unlisted)
        )

    def test_the_exception_list_has_no_stale_entries(self):
        present = {(p, r) for p, r, _, passes in _runs() if not passes}

        stale = sorted(set(ALLOWED_EXCEPTIONS) - present)

        assert not stale, f"no longer an unlimited run, remove: {stale}"
