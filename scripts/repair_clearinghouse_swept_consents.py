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

It also reports full queries that may still be open at FMCSA with nothing
tracking them, for every driver in scope — not only the rows it resumes. A
driver swept and then re-run usually sits in some other state now (waiting
again, completed), and the swept query beside it is just as open:

- **Orphaned queries** — swept from ``consent_requested`` and since replaced on
  the row, and never cancelled or resolved on record. Listed with the portal
  link that cancels each. The cancel task cannot be used for them: on success
  it resets the driver's *current* full query.
- **Unrecorded submissions** — more full consent requests went out for a driver
  than query ids appear anywhere in their history. The submit activity does not
  record the id, so a query replaced without being swept first (a second run
  during a consent wait, which nothing used to refuse) is named by no record
  at all. Those can only be counted; find them on the portal by driver.

The orphan list is therefore a lower bound, and the count is what says where
it is incomplete.

Dry-run by default. Rows are selected by state alone (``error`` + ``pending`` on
the full-query columns), which only the sweep produced: ``pending`` is stored
only after a query was filed at FMCSA, and every other path that writes
``error`` leaves the result as it was before the dispatch.

Run it only once the consent poll that no longer expires consent waits is live
on the browser worker. The old poll's sweep would set every resumed row back to
``error`` within one cycle, since their ``queried_at`` is already past 7 days.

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
    # driver id -> full consent requests whose query id no record names
    unrecorded: dict[int, int] = field(default_factory=dict)


# Activities that name a full query's id, and what each says about it.
_SWEPT = "clearinghouse_expired"
_CLOSED_TYPES = (
    "clearinghouse_query_cancelled",  # cancelled through our cancel (if success)
    "clearinghouse_consent_resolved",  # a result came back
    "clearinghouse_consent_refused",  # FMCSA closed it: driver refused
    "clearinghouse_query_cancelled_on_portal",  # FMCSA closed it: cancelled there
)
_RECONCILED = "clearinghouse_query_id_reconciled"
# Written on every submit, but without the query id.
_SUBMITTED = "clearinghouse_queried"


async def find_repairs(
    db, *, client_id: int | None = None, driver_id: int | None = None
) -> RepairPlan:
    """Rows the sweep stopped tracking, plus untracked queries across the scope."""

    def _scoped(stmt):
        if client_id is not None:
            stmt = stmt.where(Driver.client_id == client_id)
        if driver_id is not None:
            stmt = stmt.where(Driver.id == driver_id)
        return stmt

    resumable = _scoped(
        select(Driver).where(
            Driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.error,
            Driver.clearinghouse_result == ClearinghouseResult.pending,
        )
    )
    plan = RepairPlan(
        drivers=list((await db.exec(resumable.order_by(Driver.id))).all())
    )

    # The history is read for every driver in scope, whatever state the row is
    # in now — a driver swept and re-run has moved on, and its old query has not.
    history = (
        await db.exec(
            _scoped(
                select(CandidateActivity, Driver)
                .join(Driver, Driver.id == CandidateActivity.driver_id)
                .where(
                    CandidateActivity.type.in_(
                        [_SWEPT, _RECONCILED, _SUBMITTED, *_CLOSED_TYPES]
                    )
                )
            ).order_by(CandidateActivity.driver_id, CandidateActivity.id)
        )
    ).all()

    swept: dict[int, list[str]] = {}
    closed: dict[int, set[str]] = {}
    named: dict[int, set[str]] = {}
    submitted: dict[int, int] = {}
    rows: dict[int, Driver] = {}
    for activity, driver in history:
        rows[driver.id] = driver
        meta = activity.metadata_ or {}
        query_id = meta.get("query_id")

        if activity.type == _SUBMITTED:
            if meta.get("query_type") == "full" and meta.get(
                "submission_status"
            ) not in (None, "completed"):
                submitted[driver.id] = submitted.get(driver.id, 0) + 1
            continue
        # Only full queries are counted against full consent requests. The
        # portal-cancel activity is written for limited queries too, and a
        # limited id counted here would hide an untracked full query.
        if not query_id or meta.get("query_type") == "limited":
            continue
        named.setdefault(driver.id, set()).add(query_id)
        if activity.type == _SWEPT:
            if "consent_requested" in str(meta.get("previous_status", "")):
                swept.setdefault(driver.id, []).append(query_id)
        elif activity.type in _CLOSED_TYPES:
            if activity.type != "clearinghouse_query_cancelled" or meta.get("success"):
                closed.setdefault(driver.id, set()).add(query_id)

    for row_id in sorted(rows):
        driver = rows[row_id]
        current = driver.clearinghouse_query_id
        seen: set[str] = set()
        for query_id in swept.get(row_id, []):
            if (
                query_id == current
                or query_id in seen
                or query_id in closed.get(row_id, set())
            ):
                continue
            seen.add(query_id)
            plan.orphans.append(Orphan(driver_id=row_id, query_id=query_id))

        accounted = set(named.get(row_id, set()))
        if current and (
            current in accounted
            or driver.clearinghouse_submission_status
            != ClearinghouseSubmissionStatus.completed
        ):
            accounted.add(current)
        missing = submitted.get(row_id, 0) - len(accounted)
        if missing > 0:
            plan.unrecorded[row_id] = missing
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

        print(
            "\nDrivers with consent requests no record names "
            f"(look them up on the portal by name/CDL): {len(plan.unrecorded)}"
        )
        for row_id, missing in sorted(plan.unrecorded.items()):
            print(f"  driver_id={row_id} unrecorded_requests={missing}")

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
