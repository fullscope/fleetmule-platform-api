"""Integration tests for scripts/audit_automation_telegram_destinations.py.

Tests call ``find_unconnected_destinations()`` directly rather than through a
subprocess — it is pure async and runs against the same in-memory SQLite
session as the rest of the suite.

The audit is what sizes the blast radius before delivery-time enforcement is
deployed, so what matters is that it finds exactly the rules that will start
dropping destinations, and separates a rule that loses one chat from a rule
that loses Telegram delivery entirely.
"""

from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_automation_rule import UcAutomationRule
from sqlalchemy.ext.asyncio import AsyncSession

from scripts.audit_automation_telegram_destinations import (
    _print_finding,
    find_unconnected_destinations,
)


async def _make_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name=f"Carrier {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


async def _connect_group(db: AsyncSession, carrier: Client, group_id: str) -> None:
    group = BotAllowedGroup(
        telegram_group_id=group_id,
        telegram_group_title="Group",
        client_id=carrier.id,
        is_active=True,
    )
    await group.save(db)


async def _make_rule(
    db: AsyncSession,
    carrier: Client,
    *,
    telegram_chat_ids: list[str],
    name: str = "Rule",
    active: bool = True,
    action_type: str = "notify_channels",
) -> UcAutomationRule:
    rule = UcAutomationRule(
        carrier_id=carrier.id,
        name=name,
        event_name="safety_event_created",
        event_names=["safety_event_created"],
        conditions={},
        actions={
            "type": action_type,
            "emails": [],
            "telegram_chat_ids": telegram_chat_ids,
        },
        active=active,
    )
    await rule.save(db)
    return rule


class TestFindUnconnectedDestinations:
    async def test_fully_connected_rule_is_not_reported(self, db: AsyncSession):
        carrier = await _make_carrier(db, "7770001")
        await _connect_group(db, carrier, "-100ok")
        await _make_rule(db, carrier, telegram_chat_ids=["-100ok"])

        assert await find_unconnected_destinations(db) == []

    async def test_reports_partial_loss_separately_from_total_loss(
        self, db: AsyncSession
    ):
        carrier = await _make_carrier(db, "7770002")
        await _connect_group(db, carrier, "-100ok")
        await _make_rule(
            db, carrier, telegram_chat_ids=["-100ok", "-100gone"], name="Partial"
        )
        await _make_rule(db, carrier, telegram_chat_ids=["-100gone"], name="Total")

        findings = await find_unconnected_destinations(db, client_id=carrier.id)

        by_name = {f.rule_name: f for f in findings}
        assert set(by_name) == {"Partial", "Total"}
        assert by_name["Partial"].unconnected_chat_ids == ["-100gone"]
        assert by_name["Partial"].connected_chat_ids == ["-100ok"]
        # An empty connected list is the "loses Telegram entirely" signal.
        assert by_name["Total"].connected_chat_ids == []

    async def test_client_id_scopes_the_audit(self, db: AsyncSession):
        carrier_a = await _make_carrier(db, "7770003")
        carrier_b = await _make_carrier(db, "7770004")
        await _make_rule(db, carrier_a, telegram_chat_ids=["-100a"], name="A")
        await _make_rule(db, carrier_b, telegram_chat_ids=["-100b"], name="B")

        findings = await find_unconnected_destinations(db, client_id=carrier_a.id)

        assert [f.rule_name for f in findings] == ["A"]

    async def test_inactive_rules_are_excluded_unless_asked_for(self, db: AsyncSession):
        carrier = await _make_carrier(db, "7770005")
        await _make_rule(
            db, carrier, telegram_chat_ids=["-100gone"], name="Off", active=False
        )

        assert await find_unconnected_destinations(db, client_id=carrier.id) == []

        findings = await find_unconnected_destinations(
            db, client_id=carrier.id, include_inactive=True
        )
        assert [f.rule_name for f in findings] == ["Off"]
        assert findings[0].active is False

    async def test_non_notify_channels_rules_are_ignored(self, db: AsyncSession):
        carrier = await _make_carrier(db, "7770006")
        await _make_rule(
            db,
            carrier,
            telegram_chat_ids=["-100gone"],
            name="Log Rule",
            action_type="log",
        )

        assert await find_unconnected_destinations(db, client_id=carrier.id) == []

    async def test_another_carriers_connected_group_does_not_count(
        self, db: AsyncSession
    ):
        """The audit must not credit carrier A for a group connected to B —
        that is the misdirection it exists to find."""
        carrier_a = await _make_carrier(db, "7770007")
        carrier_b = await _make_carrier(db, "7770008")
        await _connect_group(db, carrier_b, "-100b_group")
        await _make_rule(db, carrier_a, telegram_chat_ids=["-100b_group"], name="Leak")

        findings = await find_unconnected_destinations(db, client_id=carrier_a.id)

        assert [f.unconnected_chat_ids for f in findings] == [["-100b_group"]]


class TestBlankStoredChatIds:
    async def test_a_rule_holding_only_blanks_is_not_reported(self, db: AsyncSession):
        """Same rule as delivery: a blank is not a lost destination."""
        carrier = await _make_carrier(db, "7770009")
        await _make_rule(db, carrier, telegram_chat_ids=["", "  "], name="Blanks")

        assert await find_unconnected_destinations(db, client_id=carrier.id) == []


class TestNumericStoredChatIds:
    async def test_a_numeric_id_is_reported_without_crashing(
        self, db: AsyncSession, capsys
    ):
        """A hand-written row can hold the id as a number.

        The report must survive exactly the malformed row it exists to
        surface, so the finding is rendered from the real function rather
        than a hand-built one.
        """
        carrier = await _make_carrier(db, "7770010")
        await _make_rule(db, carrier, telegram_chat_ids=[-100123], name="Numeric")

        findings = await find_unconnected_destinations(db, client_id=carrier.id)

        assert [f.unconnected_chat_ids for f in findings] == [[-100123]]
        _print_finding(findings[0])
        assert "-100123" in capsys.readouterr().out
