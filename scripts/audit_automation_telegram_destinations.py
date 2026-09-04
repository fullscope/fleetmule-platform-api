"""Read-only audit of notification-automation Telegram destinations.

Reports every ``uc_automation_rules`` row whose ``notify_channels`` action
names a Telegram chat the owning carrier is not connected to. Those ids are
now dropped at delivery (``services/telegram_destination_service``), so this
is how you find out, *before* deploying, which rules will stop delivering to
which chats — and which of them are genuinely misdirected.

The script only reads. There is no ``--execute`` mode: a stale destination is
either a chat that should be connected to the carrier or a rule that should
be edited, and neither call belongs to a script.

Expect a rule aimed at somebody's personal chat to show up here. A member's
own linked chat is not a connection — see the note on ``users.telegram_chat_id``
in ``services/telegram_destination_service`` — so that rule needs the person
on the DM whitelist, or needs repointing at a connected group.

Usage (from fleetmule-platform-api/):
    python -m scripts.audit_automation_telegram_destinations
    python -m scripts.audit_automation_telegram_destinations --client-id 42
    python -m scripts.audit_automation_telegram_destinations --include-inactive
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running as a plain script outside a module context.
_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from fleetmule_core.models.uc_automation_rule import UcAutomationRule  # noqa: E402
from sqlmodel import select  # noqa: E402

from src.services.telegram_destination_service import (  # noqa: E402
    get_connected_chat_ids,
    split_connected,
)

# ---------------------------------------------------------------------------
# Core audit logic (factored out for testability)
# ---------------------------------------------------------------------------


@dataclass
class UnconnectedDestination:
    """One rule that names chat ids its carrier is not connected to."""

    rule_id: int
    rule_name: str
    carrier_id: int
    active: bool
    event_names: list[str]
    connected_chat_ids: list[Any]
    unconnected_chat_ids: list[Any]


async def find_unconnected_destinations(
    db,
    *,
    client_id: int | None = None,
    include_inactive: bool = False,
) -> list[UnconnectedDestination]:
    """Find rules whose ``notify_channels`` chat ids are not carrier-connected.

    A carrier's connected-chat set is resolved once per carrier, not once
    per rule, so a workspace-wide run costs two queries per carrier rather
    than two per rule.

    Args:
        db: An open async DB session.
        client_id: Restrict the audit to a single carrier.
        include_inactive: Also audit rules with ``active = False``. Those do
            not deliver today, so they are skipped by default — but they can
            be switched back on, so they are worth a look before a cleanup.

    Returns:
        One entry per rule that has at least one unconnected chat id,
        ordered by carrier then rule id.
    """
    stmt = select(UcAutomationRule)
    if client_id is not None:
        stmt = stmt.where(UcAutomationRule.carrier_id == client_id)
    if not include_inactive:
        stmt = stmt.where(UcAutomationRule.active.is_(True))
    rules = list((await db.exec(stmt)).all())

    connected_by_carrier: dict[int, set[str]] = {}
    findings: list[UnconnectedDestination] = []

    for rule in sorted(rules, key=lambda r: (r.carrier_id, r.id or 0)):
        actions = rule.actions or {}
        if actions.get("type") != "notify_channels":
            continue
        chat_ids = actions.get("telegram_chat_ids") or []
        if not chat_ids:
            continue

        if rule.carrier_id not in connected_by_carrier:
            connected_by_carrier[rule.carrier_id] = await get_connected_chat_ids(
                db, rule.carrier_id
            )

        # The same comparison the delivery paths run, not a copy of it.
        connected, unconnected = split_connected(
            chat_ids, connected_by_carrier[rule.carrier_id]
        )
        if not unconnected:
            continue

        findings.append(
            UnconnectedDestination(
                rule_id=rule.id,
                rule_name=rule.name,
                carrier_id=rule.carrier_id,
                active=rule.active,
                event_names=list(rule.event_names or [rule.event_name]),
                connected_chat_ids=connected,
                unconnected_chat_ids=unconnected,
            )
        )

    return findings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit notification-automation Telegram destinations against each "
            "carrier's connected chats. Read-only."
        )
    )
    parser.add_argument(
        "--client-id",
        type=int,
        default=None,
        help="Restrict the audit to a single carrier.",
    )
    parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Also audit rules that are currently inactive.",
    )
    return parser.parse_args()


def _join(chat_ids: list[Any]) -> str:
    """Render stored chat ids for the report.

    Coerces each entry: these come straight out of a JSON column, so a row
    written by hand can hold a number, and a bare ``", ".join`` would crash
    the audit on exactly the malformed row it exists to surface.
    """
    return ", ".join(str(chat_id) for chat_id in chat_ids)


def _print_finding(finding: UnconnectedDestination) -> None:
    state = "active" if finding.active else "inactive"
    print(
        f"  rule #{finding.rule_id} ({state}) {finding.rule_name!r} "
        f"— events: {', '.join(finding.event_names)}"
    )
    print(f"      not connected: {_join(finding.unconnected_chat_ids)}")
    if finding.connected_chat_ids:
        print(f"      still delivers: {_join(finding.connected_chat_ids)}")
    else:
        print("      still delivers: (none — this rule loses Telegram delivery)")


async def main(*, client_id: int | None, include_inactive: bool) -> None:
    from fleetmule_core.db.session import AsyncSessionPool

    async with AsyncSessionPool() as db:
        findings = await find_unconnected_destinations(
            db, client_id=client_id, include_inactive=include_inactive
        )

        scope = f"carrier {client_id}" if client_id is not None else "all carriers"
        rule_state = "all" if include_inactive else "active"
        print(f"Auditing {rule_state} notify_channels automation rules for {scope}.\n")

        if not findings:
            print("No unconnected Telegram destinations found.")
            return

        current_carrier: int | None = None
        for finding in findings:
            if finding.carrier_id != current_carrier:
                current_carrier = finding.carrier_id
                print(f"Carrier {current_carrier}:")
            _print_finding(finding)

        total_ids = sum(len(f.unconnected_chat_ids) for f in findings)
        losing_all = sum(1 for f in findings if not f.connected_chat_ids)
        print(
            f"\n{len(findings)} rule(s) name {total_ids} unconnected chat id(s); "
            f"{losing_all} lose Telegram delivery entirely."
        )
        print(
            "Each one is either a chat the carrier should connect (a group via "
            "the Molly connect link, a person via the DM whitelist) or a rule "
            "that should be edited. This script changes nothing."
        )


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(main(client_id=args.client_id, include_inactive=args.include_inactive))
