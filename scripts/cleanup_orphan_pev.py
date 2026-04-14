"""Cleanup script for orphan/broken PevRequest rows.

Identifies and optionally deletes PevRequest rows that are in one of three
broken states:

  1. NULL FK + pending  — employment_history_id is NULL and status is pending.
     These arise when an EmploymentHistory entry is deleted after the FK was
     already SET NULL by the DB cascade but before the lazy-sync pruning ran.

  2. Empty employer_name + pending  — employer_name is NULL or empty string
     and status is pending.  These can't be sent and usually indicate leftover
     rows from pre-rename code paths.

  3. Stale FK  — employment_history_id points to an EmploymentHistory row that
     no longer exists in the database (i.e. the FK value is non-NULL but the
     referenced row is gone).  This should not happen under normal operation
     (the DB cascade sets it to NULL), but can arise from direct DB edits or
     migration edge-cases.

By default the script runs in **dry-run** mode: it prints what it would delete
without making any changes.  Pass ``--execute`` to perform actual deletes.

Usage (from fleetmule-api/):
    python -m scripts.cleanup_orphan_pev
    python -m scripts.cleanup_orphan_pev --execute
    python -m scripts.cleanup_orphan_pev --client-id 42 --execute
    python -m scripts.cleanup_orphan_pev --driver-id 7 --include-non-pending
    python -m scripts.cleanup_orphan_pev --pev-id 123 --execute
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Allow running as a plain script outside a module context.
_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from sqlmodel import select  # noqa: E402

from fleetmule_core.models.driver_application import EmploymentHistory  # noqa: E402
from fleetmule_core.models.pev import PevRequest, PevRequestStatus  # noqa: E402

# ---------------------------------------------------------------------------
# Core selection logic (factored out for testability)
# ---------------------------------------------------------------------------


@dataclass
class OrphanPevResult:
    """Container for rows found by find_orphan_pev_rows."""

    null_fk_pending: list[PevRequest] = field(default_factory=list)
    empty_employer_name_pending: list[PevRequest] = field(default_factory=list)
    stale_fk: list[PevRequest] = field(default_factory=list)

    @property
    def all_rows(self) -> list[PevRequest]:
        """Deduplicated union of all three buckets."""
        seen: set[int] = set()
        out: list[PevRequest] = []
        for row in (
            self.null_fk_pending + self.empty_employer_name_pending + self.stale_fk
        ):
            if row.id not in seen:
                seen.add(row.id)  # type: ignore[arg-type]
                out.append(row)
        return out


async def find_orphan_pev_rows(
    db,
    *,
    client_id: int | None = None,
    driver_id: int | None = None,
    pev_id: int | None = None,
    include_non_pending: bool = False,
) -> OrphanPevResult:
    """Find PevRequest rows that are orphaned or broken.

    Parameters
    ----------
    db:
        An open async DB session (SQLModel/SQLAlchemy ``AsyncSession``).
    client_id:
        Restrict search to a specific carrier.
    driver_id:
        Restrict search to a specific driver.
    pev_id:
        Restrict search to a single PEV request ID.
    include_non_pending:
        When True, buckets 1 and 2 also include rows whose status is not
        ``pending`` (sent, completed, voided).  Bucket 3 (stale FK) always
        includes all statuses because the FK is never valid regardless.

    Returns
    -------
    OrphanPevResult
        Three buckets of matching rows.
    """
    result = OrphanPevResult()

    # Build base filter predicates shared across all queries
    def _base_filters(q):
        if client_id is not None:
            q = q.where(PevRequest.client_id == client_id)
        if driver_id is not None:
            q = q.where(PevRequest.driver_id == driver_id)
        if pev_id is not None:
            q = q.where(PevRequest.id == pev_id)
        return q

    # Bucket 1: NULL FK
    q1 = select(PevRequest).where(PevRequest.employment_history_id.is_(None))
    if not include_non_pending:
        q1 = q1.where(PevRequest.status == PevRequestStatus.pending)
    q1 = _base_filters(q1)
    rows1 = (await db.execute(q1)).scalars().all()
    result.null_fk_pending = list(rows1)

    # Bucket 2: empty/NULL employer_name
    q2 = select(PevRequest).where(
        (PevRequest.employer_name.is_(None)) | (PevRequest.employer_name == "")
    )
    if not include_non_pending:
        q2 = q2.where(PevRequest.status == PevRequestStatus.pending)
    q2 = _base_filters(q2)
    rows2 = (await db.execute(q2)).scalars().all()
    result.empty_employer_name_pending = list(rows2)

    # Bucket 3: stale FK (employment_history_id is set but the row is missing)
    q3 = select(PevRequest).where(PevRequest.employment_history_id.is_not(None))
    q3 = _base_filters(q3)
    candidate_rows = (await db.execute(q3)).scalars().all()

    stale: list[PevRequest] = []
    for row in candidate_rows:
        entry = await db.get(EmploymentHistory, row.employment_history_id)
        if entry is None:
            stale.append(row)
    result.stale_fk = stale

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find (and optionally delete) orphan/broken PevRequest rows. "
            "Runs in dry-run mode by default."
        )
    )
    parser.add_argument(
        "--client-id",
        type=int,
        default=None,
        metavar="ID",
        help="Restrict to a specific carrier client.",
    )
    parser.add_argument(
        "--driver-id",
        type=int,
        default=None,
        metavar="ID",
        help="Restrict to a specific driver.",
    )
    parser.add_argument(
        "--pev-id",
        type=int,
        default=None,
        metavar="ID",
        help="Restrict to a single PevRequest row.",
    )
    parser.add_argument(
        "--include-non-pending",
        action="store_true",
        default=False,
        help=(
            "Also include sent/completed/voided rows in buckets 1 and 2 "
            "(NULL FK and empty employer_name).  Stale-FK rows (bucket 3) "
            "are always included regardless of status."
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Actually delete the rows.  Without this flag, the script is a dry-run.",
    )
    return parser.parse_args()


def _print_row(pev: PevRequest) -> None:
    print(
        f"  pev_id={pev.id} driver_id={pev.driver_id} client_id={pev.client_id} "
        f"status={pev.status.value} employer_name={pev.employer_name!r} "
        f"employment_history_id={pev.employment_history_id}"
    )


async def main(
    client_id: int | None,
    driver_id: int | None,
    pev_id: int | None,
    include_non_pending: bool,
    execute: bool,
) -> None:
    from fleetmule_core.db.session import AsyncSessionPool

    async with AsyncSessionPool() as db:
        found = await find_orphan_pev_rows(
            db,
            client_id=client_id,
            driver_id=driver_id,
            pev_id=pev_id,
            include_non_pending=include_non_pending,
        )

        print("=" * 60)
        print("PEV Orphan Cleanup")
        print("=" * 60)

        print(
            f"\n[Bucket 1] NULL employment_history_id: {len(found.null_fk_pending)} row(s)"
        )
        for row in found.null_fk_pending:
            _print_row(row)

        print(
            f"\n[Bucket 2] NULL/empty employer_name: {len(found.empty_employer_name_pending)} row(s)"
        )
        for row in found.empty_employer_name_pending:
            _print_row(row)

        print(
            f"\n[Bucket 3] Stale FK (dangling employment_history_id): {len(found.stale_fk)} row(s)"
        )
        for row in found.stale_fk:
            _print_row(row)

        all_rows = found.all_rows
        print(
            f"\nTotal unique rows to {'delete' if execute else 'delete (dry-run)'}: {len(all_rows)}"
        )

        if not all_rows:
            print("\nNothing to do.")
            return

        if not execute:
            print("\n[DRY RUN] Pass --execute to perform actual deletes.")
            return

        deleted = 0
        for row in all_rows:
            await db.delete(row)
            deleted += 1

        await db.commit()
        print(f"\n[OK] Deleted {deleted} PevRequest row(s).")


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        main(
            client_id=args.client_id,
            driver_id=args.driver_id,
            pev_id=args.pev_id,
            include_non_pending=args.include_non_pending,
            execute=args.execute,
        )
    )
