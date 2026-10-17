r"""One-time backfill: assign open, unassigned termination and PSP-audit tasks.

P4R-06. Before the fix, termination follow-ups ("Final pay / AP closeout",
"Remove ... from insurance") and PSP-vs-application audit tasks were created
with nobody assigned. This applies the same interim rule the producers now use
(terminating user / driver's recruiter if still a member, else the carrier
owners) to the tasks that are already open.

No per-task notification is sent: each assignee gets at most ONE in-app summary
per carrier ("N follow-up tasks were assigned to you"), keyed so a re-run adds
nothing. Idempotent: an assigned task is never selected again.

Runs in **dry-run** mode by default (prints the plan, writes nothing). Pass
``--execute`` to commit. **A human runs this, deliberately, against the intended
database; never run it against production unreviewed.**

Needs the fleetmule-core release carrying
``agent_task_service.backfill_unassigned_followup_tasks`` (merge order: core,
tag + pin bump, then this).

Usage (from fleetmule-api/):
    python -m scripts.backfill_followup_assignees
    python -m scripts.backfill_followup_assignees --client-id 42
    python -m scripts.backfill_followup_assignees --execute

After running, a human verifies (read-only) that these return 0 unassigned:
    SELECT split_part(ai_dedup_key, ':', 1) AS producer,
           count(*) FILTER (WHERE assignee_ids = '[]' OR assignee_ids IS NULL)
    FROM tasks
    WHERE status IN ('todo','in_progress')
      AND (ai_dedup_key LIKE 'driver:termination:ap\_followup:driver:%'
        OR ai_dedup_key LIKE 'driver:termination:insurance\_followup:driver:%'
        OR ai_dedup_key LIKE 'psp-employment-audit:driver:%:order:%')
    GROUP BY 1
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--client-id", type=int, default=None)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform the writes. Without it the script only reports.",
    )
    return parser.parse_args(argv)


async def run(db, *, client_id: int | None, execute: bool):
    """Plan (and with *execute*, apply) the backfill. Returns the result."""
    from fleetmule_core.services import agent_task_service

    result = await agent_task_service.backfill_unassigned_followup_tasks(
        db, client_id=client_id, dry_run=not execute
    )
    mode = "[OK]" if execute else "[DRY RUN]"
    print(
        f"{mode} tasks to assign: {result.assigned}; "
        f"left alone (carrier has no active owner): {result.unassignable}"
    )
    for (carrier_id, user_id), count in sorted(result.per_user.items()):
        print(f"  carrier {carrier_id} -> user {user_id}: {count} task(s)")
    if execute:
        await db.commit()
        print(f"Summary notifications sent: {result.summaries_sent}")
    else:
        print("Pass --execute to assign them.")
    return result


async def main(args: argparse.Namespace) -> None:
    from fleetmule_core.db.session import AsyncSessionPool

    async with AsyncSessionPool() as db:
        await run(db, client_id=args.client_id, execute=args.execute)


if __name__ == "__main__":
    asyncio.run(main(_parse_args()))
