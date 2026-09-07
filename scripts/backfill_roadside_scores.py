"""Find and correct fabricated roadside-inspection scores on non-archived drivers.

``compute_roadside_inspection_score`` used to return a flat ``85`` for a driver
with no inspections to score. It returns ``None`` now (fleetmule-core, 2026-07-25:
"return None instead of fabricated 85 when driver has no inspections"), so the
component drops out of the composite instead of inventing a number.

**Read the counts before running this with ``--execute``.** The nightly batch
(``driver_scoring_sync.nightly_recompute_driver_scores``, 02:00 UTC) already
recomputes every non-archived driver through ``update_driver_all_scores``, which
overwrites this exact field — and the deployed core pin has carried the fix since
well before the current release. If that job has been running, the fabricated
values are already gone and the dry run below will report zero. A non-zero count
means something stopped the nightly from doing its job, which is worth
understanding before overwriting rows.

**85 is also a reachable computed score**, so "score == 85" is not the query.
A fabricated value is one where the score is 85 *and* the driver has no
inspection in the scoring window — exactly the input that used to produce the
default. Anything else scoring 85 earned it, and must not be touched.

The correction is not a hand-written UPDATE: it calls ``update_driver_all_scores``,
the same entry point the nightly and the single-driver task use, so the composite
and every sibling sub-score stay consistent with the field being cleared.

Usage (from fleetmule-platform-api/):
    python -m scripts.backfill_roadside_scores              # dry run — counts only
    python -m scripts.backfill_roadside_scores --execute    # recompute the affected
    python -m scripts.backfill_roadside_scores --client-id 62
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from fleetmule_core.models.driver import Driver  # noqa: E402
from fleetmule_core.models.fmcsa import FmcsaInspection  # noqa: E402
from fleetmule_core.services.driver_scoring_service import (  # noqa: E402
    update_driver_all_scores,
)
from sqlmodel import select  # noqa: E402

from src.workers.async_bridge import get_async_db  # noqa: E402

#: The value the old no-data branch wrote. Only meaningful together with the
#: "no inspections in the window" condition below.
_FABRICATED = 85

#: Mirrors compute_roadside_inspection_score's 24-month window. If that window
#: changes, this script stops agreeing with the function it is correcting for —
#: which is why the value is derived the same way rather than hardcoded as a date.
_WINDOW_DAYS = 24 * 30

#: Drivers per session. ``get_async_db`` builds a fresh engine per call, so one
#: session per driver would mean one engine per driver — the cost the nightly
#: batch's chunking exists to avoid. Same size, same reason.
_CHUNK_SIZE = 250


async def _scored_driver_ids_with_inspections(db, driver_ids: list[int]) -> set[int]:
    """Driver ids having at least one inspection inside the scoring window."""
    if not driver_ids:
        return set()
    cutoff = datetime.now(UTC).date() - timedelta(days=_WINDOW_DAYS)
    rows = await db.exec(
        select(FmcsaInspection.driver_id).where(
            FmcsaInspection.driver_id.in_(driver_ids),
            FmcsaInspection.inspection_date >= cutoff,
        )
    )
    return {r for r in rows.all() if r is not None}


async def _find_fabricated(db, client_id: int | None) -> list[int]:
    stmt = select(Driver.id).where(
        Driver.archived_at.is_(None),
        Driver.safety_score_roadside_inspection == _FABRICATED,
    )
    if client_id is not None:
        stmt = stmt.where(Driver.client_id == client_id)
    candidates = list((await db.exec(stmt)).all())

    # An 85 earned from real inspections is a correct score — exclude it.
    with_data = await _scored_driver_ids_with_inspections(db, candidates)
    return [d for d in candidates if d not in with_data]


async def _run(client_id: int | None, execute: bool) -> int:
    async with get_async_db() as db:
        affected = await _find_fabricated(db, client_id)

    scope = f"carrier {client_id}" if client_id is not None else "all carriers"
    print(f"scope                     : {scope}")
    print(f"non-archived drivers with : {len(affected)}")
    print("  a fabricated 85 (score 85 and no inspection in the scoring window)")

    if not affected:
        print("\nNothing to correct. If you expected a non-zero count, check that")
        print("the nightly recompute is running — it overwrites this field daily.")
        return 0

    if not execute:
        print(f"\nDry run. Re-run with --execute to recompute {len(affected)} drivers.")
        print("Sample ids:", affected[:20])
        return 0

    corrected = failed = 0
    chunks = [
        affected[i : i + _CHUNK_SIZE] for i in range(0, len(affected), _CHUNK_SIZE)
    ]
    for index, chunk in enumerate(chunks, start=1):
        chunk_ok = 0
        chunk_bad = 0
        try:
            async with get_async_db() as db:
                for driver_id in chunk:
                    try:
                        # Per-driver SAVEPOINT so one bad row rolls back alone
                        # and leaves the shared chunk session usable — the same
                        # two-layer isolation the nightly batch uses.
                        async with db.begin_nested():
                            await update_driver_all_scores(db, driver_id)
                        chunk_ok += 1
                    except Exception as exc:  # noqa: BLE001 — report and continue
                        chunk_bad += 1
                        print(f"  driver {driver_id}: {type(exc).__name__}: {exc}")
                await db.commit()
        except Exception as exc:  # noqa: BLE001 — nothing in this chunk landed
            # A released SAVEPOINT is not durable until the enclosing commit, so
            # a failure acquiring the session or committing means every row in
            # this chunk was rolled back with it — including the ones counted
            # above. Report them as failed rather than as corrected.
            print(f"  chunk {index}: {type(exc).__name__}: {exc}")
            failed += len(chunk)
            continue
        corrected += chunk_ok
        failed += chunk_bad

    print(f"\ncorrected: {corrected}   failed: {failed}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="apply changes")
    parser.add_argument(
        "--client-id", type=int, default=None, help="scope to one carrier"
    )
    args = parser.parse_args()
    return asyncio.run(_run(args.client_id, args.execute))


if __name__ == "__main__":
    raise SystemExit(main())
