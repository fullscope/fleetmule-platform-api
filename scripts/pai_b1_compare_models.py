"""Before/after comparison for PAI-B1 (one model factory), for a human to run.

Acceptance criterion: *screening review, conversation analysis and the
autopilot classifier give unchanged outputs on a fixed sample of 20 inputs
each after moving behind the model factory.*  This script runs each input
twice -- through the **legacy** construction (a bare provider model with the
exact id and settings the call site used before PAI-B1) and through the **new**
path (the module's own agent, built from its factory profile) -- and prints a
redacted diff summary.

It calls real models and reads real documents, so it is **not** run by CI and
**not** run by the agent that wrote it: a human with staging access runs it.

Inputs
------
A JSONL file, one object per line::

    {"id": "case-001", "prompt": "<the exact user prompt the job would send>"}

Build the prompts with the job's own prompt builder on staging records; the
file stays on the operator's machine.  Nothing from it is written to the
output.  The sample is the first N of a seeded shuffle, so a re-run (and the
legacy/new halves) see the same inputs in the same order.

Usage (from fleetmule-platform-api/, with APP_GOOGLE_API_KEY set)::

    python -m scripts.pai_b1_compare_models --job screening_review \\
        --inputs staging_screening.jsonl --n 20 --seed 17 --out screening.json
    python -m scripts.pai_b1_compare_models --job classifier  --inputs ...
    python -m scripts.pai_b1_compare_models --job analysis    --inputs ...

``analysis`` compares the summary-only agent (the tool-free half; the roster
tools need a live carrier and are compared by the integration suite).

Reading the result
------------------
``identical`` counts inputs whose structured output matches field for field.
Model output is not bit-stable even at temperature 0 for the jobs that do not
set it, so a difference is a prompt to *look*, not proof of a regression: the
summary lists, per differing input, the field names that differ and a short
hash of each value, never the values.  Expect free-text fields (summary,
reasoning) to vary most; a differing ``decision``/``category``/``verdict`` is
the one that matters.  The answering model of the new path is reported per
input -- if it is not the profile's primary, a fallback answered.

Exit status is 0 when every input compared (whatever the diff), 1 when an
input errored on either side.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

JOBS = ("screening_review", "classifier", "analysis")


def load_inputs(path: Path) -> list[dict[str, str]]:
    """Read ``{"id", "prompt"}`` objects from a JSONL file."""
    rows: list[dict[str, str]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "prompt" not in row:
            raise SystemExit(f"{path}:{line_no}: every line needs a 'prompt'")
        row.setdefault("id", f"line-{line_no}")
        rows.append(row)
    return rows


def sample(rows: list[dict[str, str]], n: int, seed: int) -> list[dict[str, str]]:
    """The first *n* of a seeded shuffle -- stable across runs and machines."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:n]


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str).encode()
    ).hexdigest()[:8]


def diff_fields(before: dict[str, Any], after: dict[str, Any]) -> dict[str, list[str]]:
    """Fields whose values differ, as ``{field: [before_hash, after_hash]}``.

    Hashes, not values: the output of a screening review about a named driver
    must not reach a ticket.
    """
    return {
        key: [_digest(before.get(key)), _digest(after.get(key))]
        for key in sorted(set(before) | set(after))
        if before.get(key) != after.get(key)
    }


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    compared = [r for r in results if "error" not in r]
    differing = [r for r in compared if r["diff"]]
    field_counts: dict[str, int] = {}
    for r in differing:
        for field in r["diff"]:
            field_counts[field] = field_counts.get(field, 0) + 1
    models: dict[str, int] = {}
    for r in compared:
        models[r["answered_by"]] = models.get(r["answered_by"], 0) + 1
    return {
        "inputs": len(results),
        "compared": len(compared),
        "errors": len(results) - len(compared),
        "identical": len(compared) - len(differing),
        "differing": len(differing),
        "differing_fields": dict(sorted(field_counts.items(), key=lambda kv: -kv[1])),
        "new_path_answered_by": models,
    }


# -- the three jobs ----------------------------------------------------------


def _legacy_model(model_id: str, **settings: Any):
    """A bare Gemini model exactly as the call sites built it before PAI-B1."""
    from fleetmule_core.settings import get_settings
    from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
    from pydantic_ai.providers.google import GoogleProvider

    key = get_settings().GOOGLE_API_KEY
    if not key:
        raise SystemExit("APP_GOOGLE_API_KEY must be set")
    return GoogleModel(
        model_id,
        provider=GoogleProvider(api_key=key),
        settings=GoogleModelSettings(**settings) if settings else None,
    )


def build_job(job: str) -> tuple[Any, Callable[[], Any]]:
    """``(legacy_agent, new_agent_factory)`` for *job*."""
    from pydantic_ai import Agent

    if job == "screening_review":
        from fleetmule_core.services.screening_review import service
        from fleetmule_core.services.screening_review.models import (
            ScreeningReviewResult,
        )

        legacy = Agent(
            _legacy_model(service.MODEL_NAME),
            system_prompt=service._SYSTEM_PROMPT,
            output_type=ScreeningReviewResult,
            retries=2,
            model_settings={"temperature": 0.0},
        )

        def new():
            from fleetmule_core.settings import get_settings

            service._agents.clear()
            return service._get_agent(get_settings().GOOGLE_API_KEY)

        return legacy, new

    if job == "classifier":
        from src.services.autopilot import classifier

        legacy = Agent(
            _legacy_model(classifier.CLASSIFIER_MODEL_SPEC),
            output_type=classifier.MessageTriageOutput,
            system_prompt=classifier._SYSTEM_PROMPT,
        )
        return legacy, lambda: classifier._get_agent()

    if job == "analysis":
        from src.services.unifiedchat_service.conversation import analysis

        legacy = Agent(
            _legacy_model(analysis.ANALYSIS_MODEL_SPEC),
            output_type=analysis.ConversationSummaryOutput,
            system_prompt=analysis._SUMMARY_ONLY_SYSTEM_PROMPT,
        )
        return legacy, lambda: analysis._get_summary_agent()

    raise SystemExit(f"unknown job {job!r}; choose from {JOBS}")


async def compare(job: str, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    from fleetmule_core.services.usage.llm_usage import answering_model_spec

    legacy, new_factory = build_job(job)
    new = new_factory()
    results: list[dict[str, Any]] = []
    for row in rows:
        try:
            before = await legacy.run(row["prompt"])
            after = await new.run(row["prompt"])
            results.append(
                {
                    "id": row["id"],
                    "diff": diff_fields(
                        before.output.model_dump(mode="json"),
                        after.output.model_dump(mode="json"),
                    ),
                    "answered_by": answering_model_spec(after) or "unknown",
                }
            )
        except Exception as exc:  # report, keep going: one bad input is data
            results.append({"id": row["id"], "error": type(exc).__name__})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--job", required=True, choices=JOBS)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, help="write the summary JSON here too")
    args = parser.parse_args(argv)

    rows = sample(load_inputs(args.inputs), args.n, args.seed)
    if len(rows) < args.n:
        print(f"warning: only {len(rows)} inputs available, wanted {args.n}")
    results = asyncio.run(compare(args.job, rows))
    report = {
        "job": args.job,
        "seed": args.seed,
        **summarise(results),
        "per_input": results,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
