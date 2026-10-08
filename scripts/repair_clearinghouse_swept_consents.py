"""Put Clearinghouse full queries the old 7-day sweep gave up on back under watch.

Until the B3-01 fix, the consent poll's 7-day sweep set full queries that were
still waiting on driver consent to ``error``. It left ``result = pending`` and
wrote no reason (114 rows in production on 2026-10-08). The query was still open
at FMCSA, but the poll stopped watching it, it could not be cancelled, and
re-running filed a second query.

For each such row this script:

  1. sets the status back to ``consent_requested``, so the poll checks it again
     and records a late consent, a refusal or a portal cancellation; the
     recruiter can cancel it from the screening panel;
  2. adds a ``clearinghouse_tracking_resumed`` timeline entry saying so.

It also lists **orphaned queries**: earlier full queries on the same driver that
the sweep gave up on and a later re-run replaced. Nothing tracks those any more,
so they may still be open at FMCSA. They are only listed, with the portal link
that cancels each. The cancel task cannot be used for them: on success it
resets the driver's *current* full query.

Dry-run by default. Rows are selected by state alone (``error`` + ``pending`` on
the full-query columns), which only the sweep produced: ``pending`` is stored
only after a query was filed at FMCSA, and every other path that writes
``error`` leaves the result as it was before the dispatch.

Usage (from fleetmule-platform-api/):
    python -m scripts.repair_clearinghouse_swept_consents
    python -m scripts.repair_clearinghouse_swept_consents --client-id 63
    python -m scripts.repair_clearinghouse_swept_consents --execute

Against production, through the deployed image:
    scripts/ecs_run_oneoff.sh production \\
        python -m scripts.repair_clearinghouse_swept_consents --execute
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass, field
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from fleetmule_core.models.candidate import CandidateActivity  # noqa: E402
from fleetmule_core.models.driver import (  # noqa: E402
    ClearinghouseResult,
    ClearinghouseStatus,
    ClearinghouseSubmissionStatus,
    Driver,
)
from sqlmodel import select  # noqa: E402

PORTAL_CANCEL_URL = "https://clearinghouse.fmcsa.dot.gov/Query/Delete?queryId={}"

RESUMED_ACTIVITY = "clearinghouse_tracking_resumed"
RESUMED_DESCRIPTION = (
    "Resumed checking this Clearinghouse query on FMCSA. It had been marked "
    "failed after 7 days, but it is still waiting on the driver's consent."
)


@dataclass
class Orphan:
    driver_id: int
    query_id: str

    @property
    def cancel_url(self) -> str:
        return PORTAL_CANCEL_URL.format(self.query_id)


@dataclass
class RepairPlan:
    drivers: list[Driver] = field(default_factory=list)
    orphans: list[Orphan] = field(default_factory=list)


async def find_repairs(
    db, *, client_id: int | None = None, driver_id: int | None = None
) -> RepairPlan:
    """Rows the sweep stopped tracking, plus the orphaned queries beside them."""
    stmt = select(Driver).where(
        Driver.clearinghouse_submission_status == ClearinghouseSubmissionStatus.error,
        Driver.clearinghouse_result == ClearinghouseResult.pending,
    )
    if client_id is not None:
        stmt = stmt.where(Driver.client_id == client_id)
    if driver_id is not None:
        stmt = stmt.where(Driver.id == driver_id)
    drivers = list((await db.exec(stmt.order_by(Driver.id))).all())

    plan = RepairPlan(drivers=drivers)
    if not drivers:
        return plan

    activities = (
        await db.exec(
            select(CandidateActivity)
            .where(
                CandidateActivity.driver_id.in_([d.id for d in drivers]),
                CandidateActivity.type.in_(
                    ["clearinghouse_expired", "clearinghouse_query_cancelled"]
                ),
            )
            .order_by(CandidateActivity.id)
        )
    ).all()

    swept: dict[int, list[str]] = {}
    cancelled: set[tuple[int, str]] = set()
    for activity in activities:
        meta = activity.metadata_ or {}
        query_id = meta.get("query_id")
        if not query_id:
            continue
        if activity.type == "clearinghouse_query_cancelled":
            if meta.get("success"):
                cancelled.add((activity.driver_id, query_id))
        elif "consent_requested" in str(meta.get("previous_status", "")):
            swept.setdefault(activity.driver_id, []).append(query_id)

    for driver in drivers:
        seen: set[str] = set()
        for query_id in swept.get(driver.id, []):
            if (
                query_id == driver.clearinghouse_query_id
                or query_id in seen
                or (driver.id, query_id) in cancelled
            ):
                continue
            seen.add(query_id)
            plan.orphans.append(Orphan(driver_id=driver.id, query_id=query_id))
    return plan


async def apply_repairs(db, drivers: list[Driver]) -> int:
    """Resume tracking for each driver. Commits once, after every row."""
    for driver in drivers:
        driver.clearinghouse_submission_status = (
            ClearinghouseSubmissionStatus.consent_requested
        )
        driver.clearinghouse_status = ClearinghouseStatus.consent_requested
        driver.clearinghouse_error_message = None
        db.add(driver)
        db.add(
            CandidateActivity(
                driver_id=driver.id,
                type=RESUMED_ACTIVITY,
                description=RESUMED_DESCRIPTION,
                metadata_={
                    "query_id": driver.clearinghouse_query_id,
                    "method": "repair_clearinghouse_swept_consents",
                },
            )
        )
    await db.commit()
    return len(drivers)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resume tracking of Clearinghouse full queries the old 7-day sweep "
            "marked as failed. Dry-run by default."
        )
    )
    parser.add_argument("--client-id", type=int, default=None, metavar="ID")
    parser.add_argument("--driver-id", type=int, default=None, metavar="ID")
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Write the changes. Without this flag nothing is changed.",
    )
    return parser.parse_args()


async def main(client_id: int | None, driver_id: int | None, execute: bool) -> None:
    from fleetmule_core.db.session import AsyncSessionPool

    async with AsyncSessionPool() as db:
        plan = await find_repairs(db, client_id=client_id, driver_id=driver_id)

        print("=" * 60)
        print("Clearinghouse: resume tracking of swept consent waits")
        print("=" * 60)
        print(f"\nRows to resume: {len(plan.drivers)}")
        for driver in plan.drivers:
            print(
                f"  driver_id={driver.id} client_id={driver.client_id} "
                f"query_id={driver.clearinghouse_query_id or '(none, reconciled by poll)'} "
                f"requested_at={driver.clearinghouse_requested_at} "
                f"archived={'yes' if driver.archived_at else 'no'}"
            )

        print(f"\nOrphaned queries (cancel by hand on the portal): {len(plan.orphans)}")
        for orphan in plan.orphans:
            print(f"  driver_id={orphan.driver_id} {orphan.cancel_url}")

        if not plan.drivers:
            print("\nNothing to resume.")
            return
        if not execute:
            print("\n[DRY RUN] Pass --execute to resume tracking.")
            return

        resumed = await apply_repairs(db, plan.drivers)
        print(f"\n[OK] Resumed tracking for {resumed} row(s).")


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        main(client_id=args.client_id, driver_id=args.driver_id, execute=args.execute)
    )
