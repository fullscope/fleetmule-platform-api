"""Switch off emailed temporary passwords nobody has used, and email a link
instead (ENG-1026).

Until ENG-1026 an invited person — and anyone an admin created — got a working
password by email that never expired and was never forced to change. Those
already sent are still sitting in inboxes. This finds the accounts that look
untouched since, replaces their password with one nobody knows, and emails each
a link to choose their own (valid seven days; forgot-password works after).

An account is selected when it is active, a person (not a service account),
holds a password, and shows no sign of anyone having signed in: never opened
the web app (``last_active_at``, written by ``GET /users/me`` on every load),
no Google login, no Telegram link, no two-factor setup. No account gets a
password any other way — there is no self-registration — so a password on such
an account is one somebody else chose for it.

``last_active_at`` only exists from 2026-03-10, so an account created before
then with it empty may simply have been used earlier. Those are not changed;
the run prints their ids as "not checked" for a person to review and pass to
``--user-id``.

By default the script runs in **dry-run** mode and prints only how many
accounts it would change and their ids. Pass ``--execute`` to change them.
Each account is committed before its email is sent, so a failed send leaves
it switched off with no link; the ids are printed, and rerunning with
``--user-id`` sends a fresh one.

Usage (from fleetmule-platform-api/):
    python -m scripts.disable_temporary_passwords
    python -m scripts.disable_temporary_passwords --execute
    python -m scripts.disable_temporary_passwords --user-id 42 --execute
    scripts/ecs_run_oneoff.sh <env> "python -m scripts.disable_temporary_passwords"
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from fleetmule_core.models.user import User  # noqa: E402
from sqlmodel import col, select  # noqa: E402

from src.services import account_links  # noqa: E402

#: When ``users.last_active_at`` was added. Before it, "never active" says nothing.
ACTIVITY_TRACKED_SINCE = datetime(2026, 3, 10, tzinfo=UTC)


def untouched_password_accounts_stmt(
    user_ids: list[int] | None = None, *, tracked: bool = True
):
    """Accounts holding a password somebody else chose and never used.

    ``tracked`` picks the accounts created since activity was recorded (the
    ones that can be changed); ``False`` picks the older ones that otherwise
    match, which only a person can judge.
    """
    stmt = (
        select(User)
        .where(
            User.is_active == True,  # noqa: E712
            User.is_service == False,  # noqa: E712
            col(User.hashed_password).is_not(None),
            col(User.last_active_at).is_(None),
            col(User.google_id).is_(None),
            col(User.telegram_chat_id).is_(None),
            User.totp_enabled == False,  # noqa: E712
            (
                col(User.created_at) >= ACTIVITY_TRACKED_SINCE
                if tracked
                else col(User.created_at) < ACTIVITY_TRACKED_SINCE
            ),
        )
        .order_by(User.id)
    )
    if user_ids:
        stmt = stmt.where(col(User.id).in_(user_ids))
    return stmt


@dataclass
class Outcome:
    selected: list[int] = field(default_factory=list)
    not_checked: list[int] = field(default_factory=list)
    sent: list[int] = field(default_factory=list)
    send_failed: list[int] = field(default_factory=list)


async def disable_temporary_passwords(
    db, *, execute: bool, user_ids: list[int] | None = None
) -> Outcome:
    outcome = Outcome()
    users = (await db.exec(untouched_password_accounts_stmt(user_ids))).all()
    outcome.selected = [u.id for u in users]
    outcome.not_checked = [
        u.id
        for u in (
            await db.exec(untouched_password_accounts_stmt(user_ids, tracked=False))
        ).all()
    ]
    if not execute:
        return outcome

    for user in users:
        user_id, email, first_name = user.id, user.email, user.first_name
        user.hashed_password = account_links.unusable_password_hash()
        db.add(user)
        await db.commit()
        # Built from the hash just committed: the link is single-use through
        # that fingerprint, so a link minted from the old hash would not work.
        url = account_links.set_password_url(user)
        try:
            account_links.send_set_password_link(
                email=email, first_name=first_name, url=url
            )
        except Exception:
            outcome.send_failed.append(user_id)
        else:
            outcome.sent.append(user_id)
    return outcome


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Change the accounts and send the emails (default: dry run).",
    )
    parser.add_argument(
        "--user-id",
        type=int,
        action="append",
        dest="user_ids",
        help="Only this account, if it qualifies. Repeatable.",
    )
    return parser.parse_args()


async def main(*, execute: bool, user_ids: list[int] | None) -> None:
    from fleetmule_core.db.session import AsyncSessionPool

    async with AsyncSessionPool() as db:
        outcome = await disable_temporary_passwords(
            db, execute=execute, user_ids=user_ids
        )
    # Ids only: an address is personal data and this output lands in the
    # task's log.
    print(f"selected: {len(outcome.selected)} {outcome.selected}")
    print(
        f"not checked (created before activity was recorded): "
        f"{len(outcome.not_checked)} {outcome.not_checked}"
    )
    if not execute:
        print("dry run — nothing changed. Pass --execute to apply.")
        return
    print(f"link sent: {len(outcome.sent)}")
    if outcome.send_failed:
        print(
            f"switched off but the email failed: {len(outcome.send_failed)} "
            f"{outcome.send_failed} — rerun with --user-id for each"
        )


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(main(execute=args.execute, user_ids=args.user_ids))
