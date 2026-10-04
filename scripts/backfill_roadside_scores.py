"""Find and correct fabricated roadside-inspection scores on non-archived drivers.

``compute_roadside_inspection_score`` used to return a flat ``85`` for a driver
with no inspections to score. It returns ``None`` now (fleetmule-core, 2026-07-25:
"return None instead of fabricated 85 when driver has no inspections"), so the
component drops out of the composite instead of inventing a number. Rows written
before that may still carry the old value.

**Read the count before running with ``--execute``.** The nightly batch
(``driver_scoring_sync.nightly_recompute_driver_scores``, 02:00 UTC) already
recomputes every non-archived driver through ``update_driver_all_scores``, which
overwrites this exact field, and the deployed core pin has carried the fix since
v0.32.1. If that job has been running, the fabricated values are already gone and
the dry run reports zero. A non-zero count means something stopped the nightly,
which is the more interesting problem and worth understanding before overwriting
rows.

**85 is also a reachable computed score**, so ``score == 85`` is not the query —
selecting on it alone would overwrite scores drivers earned. A value is fabricated
only when the scorer, run today, declines to produce one: the script asks
``compute_roadside_inspection_score`` itself rather than re-deriving its "no
inspections in the window" rule, so a change to that window cannot leave this
script quietly disagreeing with the function it exists to clean up after.

The correction is not a hand-written UPDATE either: it calls
``update_driver_all_scores``, the same entry point the nightly and the
single-driver task use, so the composite and every sibling sub-score stay
consistent with the field being cleared. It passes each driver's own carrier
weights, because the composite is weighted per carrier and recomputing without
them would write a number the nightly would never write.

Exit status is 0 for a clean dry run or a fully successful ``--execute``, and 1
when at least one driver could not be recomputed. A dry run that *finds* rows
still exits 0 — it reports, it does not gate.

Usage (from fleetmule-platform-api/):
    python -m scripts.backfill_roadside_scores              # dry run — count only
    python -m scripts.backfill_roadside_scores --execute    # recompute the affected
    python -m scripts.backfill_roadside_scores --client-id 62

Against a deployed environment it runs as a one-off ECS task on the API task
definition, so it reaches the real database with the deployed image's config —
``scripts/ecs_run_oneoff.sh`` wraps that. Staging first, and the dry run first:

    scripts/ecs_run_oneoff.sh staging    python -m scripts.backfill_roadside_scores
    scripts/ecs_run_oneoff.sh production python -m scripts.backfill_roadside_scores
    scripts/ecs_run_oneoff.sh production python -m scripts.backfill_roadside_scores --execute
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from fleetmule_core.models.driver import Driver, DriverStatus  # noqa: E402
from fleetmule_core.services.driver_scoring_service import (  # noqa: E402
    compute_roadside_inspection_score,
    update_driver_all_scores,
)
from sqlmodel import select  # noqa: E402
from sqlmodel.ext.asyncio.session import AsyncSession  # noqa: E402

from src.workers.async_bridge import get_async_db  # noqa: E402

# Imported rather than reimplemented: the composite is weighted per carrier
# (``carrier.settings["driver_score_weights"]``), and recomputing with default
# weights would overwrite overall_driver_score with a number the nightly would
# never write — silently wrong data, which is the failure this script exists to
# clean up. Sharing the nightly's loader is what keeps the two in agreement.
#
# Yes, it is a private name. The alternative worth having is promoting it into
# fleetmule-core beside ``update_driver_all_scores``, which is a cross-repo
# change and a release; renaming it here would only move the smell. Reaching in
# from a script that ships with this app is the smaller cost of the two.
from src.workers.tasks.driver_scoring_sync import (  # noqa: E402
    _load_carrier_weights,
)

#: The value the old no-data branch wrote. Narrows the scan to plausible rows;
#: it is not on its own evidence that a row is wrong (see the module docstring).
_FABRICATED = 85

#: Drivers per session on the write pass. ``get_async_db`` builds a fresh engine
#: per call, so one session per driver would mean one engine per driver — the
#: cost the nightly batch's chunking exists to avoid. Same size, same reason.
_CHUNK_SIZE = 250


def _describe(exc: BaseException) -> str:
    """Render an exception for an operator reading a run's output.

    ``str(exc)`` is empty for several of the failures this script is most likely
    to hit — a connection or statement timeout raises a bare ``TimeoutError`` —
    and ``f"{type(exc).__name__}: {exc}"`` then prints "TimeoutError: ", which
    names nothing at exactly the moment someone needs to know what went wrong.
    """
    detail = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {detail}" if detail else name


async def _find_fabricated(
    db: AsyncSession, client_id: int | None
) -> list[tuple[int, int | None]]:
    """Non-archived drivers whose stored 85 the scorer would no longer produce.

    Returns ``(driver_id, client_id)`` pairs — the carrier is needed on the write
    pass to load that carrier's score weights.

    Read-only. ``compute_roadside_inspection_score`` is a pure read, so asking it
    per candidate costs a couple of queries each and buys the exact definition of
    "fabricated" instead of a second copy of its windowing rule.
    """
    stmt = select(Driver.id, Driver.client_id).where(
        Driver.status != DriverStatus.archived,
        Driver.safety_score_roadside_inspection == _FABRICATED,
    )
    if client_id is not None:
        stmt = stmt.where(Driver.client_id == client_id)

    fabricated: list[tuple[int, int | None]] = []
    for driver_id, driver_client_id in (await db.exec(stmt)).all():
        if await compute_roadside_inspection_score(db, driver_id) is None:
            fabricated.append((driver_id, driver_client_id))
    return fabricated


async def _weights_for(
    db: AsyncSession,
    client_id: int | None,
    cache: dict[int | None, dict[str, float] | None],
) -> dict[str, float] | None:
    """This carrier's score weights, read once per carrier.

    ``not in`` rather than ``.get()``: ``None`` is a real cached value here,
    meaning "this carrier has no custom weights" — not "not looked up yet".
    """
    if client_id not in cache:
        cache[client_id] = await _load_carrier_weights(db, client_id)
    return cache[client_id]


async def _recompute(affected: list[tuple[int, int | None]]) -> tuple[int, int]:
    """Recompute each driver's scores. Returns ``(corrected, failed)``."""
    corrected = failed = 0
    # Cached across chunks like the nightly does: the value is a plain dict, not
    # bound to the session it was loaded through, so it outlives the chunk.
    weights_cache: dict[int | None, dict[str, float] | None] = {}
    chunks = [
        affected[i : i + _CHUNK_SIZE] for i in range(0, len(affected), _CHUNK_SIZE)
    ]
    for index, chunk in enumerate(chunks, start=1):
        chunk_ok = chunk_bad = 0
        try:
            async with get_async_db() as db:
                for driver_id, driver_client_id in chunk:
                    try:
                        # Per-driver SAVEPOINT so one bad row rolls back alone
                        # and leaves the shared chunk session usable — the same
                        # two-layer isolation the nightly batch uses. The weight
                        # lookup is inside it because it is a query too: outside,
                        # a failed read would leave the transaction aborted and
                        # take the rest of the chunk down with it.
                        async with db.begin_nested():
                            weights = await _weights_for(
                                db, driver_client_id, weights_cache
                            )
                            await update_driver_all_scores(
                                db, driver_id, weights=weights
                            )
                        chunk_ok += 1
                    except Exception as exc:  # noqa: BLE001 — report and continue
                        chunk_bad += 1
                        print(f"  driver {driver_id}: {_describe(exc)}")
                await db.commit()
        except Exception as exc:  # noqa: BLE001 — nothing in this chunk landed
            # A released SAVEPOINT is not durable until the enclosing commit, so
            # a failure acquiring the session or committing rolls back every row
            # in the chunk, including the ones counted above. Report the whole
            # chunk failed rather than claiming rows that were rolled back.
            print(f"  chunk {index}: {_describe(exc)}")
            failed += len(chunk)
            continue
        corrected += chunk_ok
        failed += chunk_bad
    return corrected, failed


async def _run(client_id: int | None, execute: bool) -> int:
    async with get_async_db() as db:
        affected = await _find_fabricated(db, client_id)

    scope = f"carrier {client_id}" if client_id is not None else "all carriers"
    print(f"scope    : {scope}")
    print(
        f"affected : {len(affected)} non-archived drivers store an 85 the scorer "
        "would not produce"
    )

    if not affected:
        print("\nNothing to correct. If you expected a non-zero count, check that")
        print("the nightly recompute is running — it overwrites this field daily.")
        return 0

    if not execute:
        print(f"\nDry run. Re-run with --execute to recompute {len(affected)} drivers.")
        print("Sample ids:", [d for d, _ in affected[:20]])
        return 0

    corrected, failed = await _recompute(affected)
    print(f"\ncorrected: {corrected}   failed: {failed}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Report, and optionally correct, roadside scores that the scorer "
            "would no longer produce. Dry run by default."
        )
    )
    parser.add_argument(
        "--execute", action="store_true", help="apply the recompute (default: dry run)"
    )
    parser.add_argument(
        "--client-id", type=int, default=None, help="scope to a single carrier"
    )
    args = parser.parse_args()
    return asyncio.run(_run(args.client_id, args.execute))


if __name__ == "__main__":
    raise SystemExit(main())
