"""Backfill the shipped event triggers onto existing carriers (P4R-04).

The app already does this on every startup through
``ensure_system_automations_for_existing_carriers``; this script is the same
routine for an operator who wants to look first, or to run it on one carrier,
without waiting for a deploy.

By default it is a **dry run**: it only reports which non-deleted carriers are
missing which catalog rows. Pass ``--execute`` to seed them. Seeding is
idempotent and never touches an existing row, so a paused trigger stays paused.

NOT to be run against production by an agent. A human runs it, read-only first.

Usage (from fleetmule-api/):
    python -m scripts.backfill_event_triggers
    python -m scripts.backfill_event_triggers --client-id 42
    python -m scripts.backfill_event_triggers --execute
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from fleetmule_core.models.carrier import Carrier  # noqa: E402
from fleetmule_core.models.scheduled_task import (  # noqa: E402
    ScheduledTask,
    ScheduledTaskType,
)
from sqlmodel import col, select  # noqa: E402


async def missing_catalog_keys(db, client_id: int) -> set[str]:
    """Catalog rows this deploy can run that the carrier does not hold yet."""
    from fleetmule_core.services.agent_trigger_catalog import CATALOG

    from src.workers.tasks.event_handlers import EVENT_HANDLERS

    rows = (
        await db.exec(
            select(ScheduledTask).where(
                col(ScheduledTask.client_id) == client_id,
                col(ScheduledTask.task_type) == ScheduledTaskType.event_agent,
                col(ScheduledTask.is_system).is_(True),
            )
        )
    ).all()
    held = {(r.config or {}).get("catalog_key") for r in rows}
    wanted = {
        e.key
        for e in CATALOG
        if not e.config.handler or e.config.handler in EVENT_HANDLERS
    }
    return wanted - held


async def backfill(db, *, client_id: int | None, execute: bool) -> dict[int, set[str]]:
    """Return ``{carrier_id: missing keys}``; seed them when *execute*."""
    from src.services.system_automations import seed_default_event_triggers

    query = select(Carrier.id).where(col(Carrier.deleted_at).is_(None))
    if client_id is not None:
        query = query.where(col(Carrier.id) == client_id)
    carrier_ids = list((await db.exec(query)).all())

    report: dict[int, set[str]] = {}
    for cid in carrier_ids:
        missing = await missing_catalog_keys(db, cid)
        if not missing:
            continue
        report[cid] = missing
        if execute:
            # Per-carrier commit: one carrier's failure must not discard the rest.
            try:
                await seed_default_event_triggers(db, cid)
                await db.commit()
            except Exception as exc:
                await db.rollback()
                print(f"carrier {cid}: FAILED {exc!r}")  # noqa: T201
    return report


async def _main(args: argparse.Namespace) -> int:
    from fleetmule_core.db.session import AsyncSessionPool

    async with AsyncSessionPool() as db:
        report = await backfill(db, client_id=args.client_id, execute=args.execute)

    verb = "seeded" if args.execute else "would seed"
    for cid, keys in sorted(report.items()):
        print(f"carrier {cid}: {verb} {sorted(keys)}")  # noqa: T201
    print(f"{len(report)} carrier(s) {verb}")  # noqa: T201
    if not args.execute:
        print("dry run - pass --execute to apply")  # noqa: T201
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--client-id", type=int, default=None)
    parser.add_argument("--execute", action="store_true")
    return asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
