"""One-time cleanup: close stale ``pending`` scheduled_task_runs.

The recurring beat sweeper (``sweep_stale_pending_runs``) does this every five
minutes once deployed; this script is for a human to clear the backlog (the 237
rows left by the 2026-09-23/24 outage) on demand, or to preview it first.

Runs in **dry-run** mode by default: it lists what it would close and writes
nothing. Pass ``--execute`` to commit. NEVER run against production without
review; a human runs it, deliberately, against the intended database.

Usage (from fleetmule-api/):
    python -m scripts.close_stale_pending_runs
    python -m scripts.close_stale_pending_runs --older-than-hours 6 --execute
    python -m scripts.close_stale_pending_runs --client-id 42 --execute
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import timedelta
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from src.services.stale_pending_runs import (  # noqa: E402
    STALE_PENDING_ERROR_MESSAGE,
    close_stale_pending_runs,
    find_stale_pending_run_ids,
)
from src.settings.infra import (  # noqa: E402
    MIN_STALE_PENDING_RUN_HOURS as MIN_OLDER_THAN_HOURS,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--older-than-hours",
        type=float,
        default=6.0,
        help="Close pending runs created more than this long ago (default 6).",
    )
    parser.add_argument("--client-id", type=int, default=None)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform the update. Without it the script only reports.",
    )
    args = parser.parse_args(argv)
    if args.older_than_hours < MIN_OLDER_THAN_HOURS:
        parser.error(
            f"--older-than-hours must be at least {MIN_OLDER_THAN_HOURS} "
            "(longest legitimate countdown is 1 h)"
        )
    return args


async def run(
    db, *, older_than_hours: float, client_id: int | None, execute: bool
) -> list[int]:
    """Report (and with *execute*, close) stale pending runs. Returns the ids."""
    older_than = timedelta(hours=older_than_hours)
    if not execute:
        ids = await find_stale_pending_run_ids(
            db, older_than=older_than, client_id=client_id
        )
        print(f"[DRY RUN] {len(ids)} stale pending run(s): {ids[:100]}")
        print("Pass --execute to mark them failed.")
        return ids

    ids = await close_stale_pending_runs(db, older_than=older_than, client_id=client_id)
    await db.commit()
    print(f"[OK] Closed {len(ids)} run(s) as: {STALE_PENDING_ERROR_MESSAGE!r}")
    return ids


async def main(args: argparse.Namespace) -> None:
    from fleetmule_core.db.session import AsyncSessionPool

    async with AsyncSessionPool() as db:
        await run(
            db,
            older_than_hours=args.older_than_hours,
            client_id=args.client_id,
            execute=args.execute,
        )


if __name__ == "__main__":
    asyncio.run(main(_parse_args()))
