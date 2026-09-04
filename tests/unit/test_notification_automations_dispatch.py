"""Unit tests for the ``notify_channels`` automation action executor.

Covers Phase 2 of the "Notification Automations" feature
(fleetmule-core#150): ``_execute_automation_rule`` must call
``deliver_to_custom_channels`` (from fleetmule-core) with the
``emails``/``telegram_chat_ids`` configured on the rule's ``actions`` dict
when ``actions["type"] == "notify_channels"``.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.workers.tasks.notification_dispatch import _execute_automation_rule


def _make_rule(
    *,
    conditions: dict | None = None,
    actions: dict | None = None,
    rule_id: int = 1,
    name: str = "Notify Ops Team",
    carrier_id: int = 42,
) -> MagicMock:
    """Stand in for a ``UcAutomationRule`` row.

    ``carrier_id`` is set because the executor reads it — it is NOT NULL on
    the model, so leaving it as a bare ``MagicMock`` attribute would let a
    test pass on a value production can never see.
    """
    rule = MagicMock()
    rule.id = rule_id
    rule.name = name
    rule.carrier_id = carrier_id
    rule.conditions = conditions or {}
    rule.actions = actions or {}
    return rule


@pytest.mark.asyncio
async def test_execute_automation_rule_notify_channels_calls_deliver():
    """notify_channels action calls deliver_to_custom_channels with configured
    emails/telegram_chat_ids from the rule's actions dict."""
    payload = {
        "event_type": "document_expiring_soon",
        "client_id": 42,
        "title": "Document Expiring",
        "message": "A document is expiring soon.",
    }
    rule = _make_rule(
        actions={
            "type": "notify_channels",
            "emails": ["ops@example.com", "safety@example.com"],
            "telegram_chat_ids": ["chat_1"],
        }
    )

    mock_deliver = AsyncMock(
        return_value={"emails_sent": 2, "telegram_sent": 1, "failures": []}
    )
    mock_db = AsyncMock()
    mock_db.get = AsyncMock(return_value=None)

    with (
        patch(
            "src.workers.tasks.notification_dispatch.deliver_to_custom_channels",
            mock_deliver,
        ),
        patch(
            "src.workers.tasks.notification_dispatch.drop_unconnected_chat_ids",
            AsyncMock(return_value=["chat_1"]),
        ),
    ):
        await _execute_automation_rule(rule, payload, db=mock_db)

    mock_deliver.assert_awaited_once_with(
        payload,
        ["ops@example.com", "safety@example.com"],
        ["chat_1"],
        carrier_name=None,
    )


@pytest.mark.asyncio
async def test_execute_automation_rule_drops_unconnected_telegram_chat_ids():
    """A stored chat id the carrier is not connected to never reaches
    delivery — emails on the same rule still go out."""
    payload = {
        "event_type": "safety_event_created",
        "client_id": 42,
        "title": "Harsh Braking",
        "message": "A safety event was recorded.",
    }
    rule = _make_rule(
        actions={
            "type": "notify_channels",
            "emails": ["ops@example.com"],
            "telegram_chat_ids": ["connected_chat", "someone_elses_chat"],
        }
    )

    mock_deliver = AsyncMock(
        return_value={"emails_sent": 1, "telegram_sent": 1, "failures": []}
    )
    mock_filter = AsyncMock(return_value=["connected_chat"])
    mock_db = AsyncMock()
    mock_db.get = AsyncMock(return_value=None)

    with (
        patch(
            "src.workers.tasks.notification_dispatch.deliver_to_custom_channels",
            mock_deliver,
        ),
        patch(
            "src.workers.tasks.notification_dispatch.drop_unconnected_chat_ids",
            mock_filter,
        ),
    ):
        await _execute_automation_rule(rule, payload, db=mock_db)

    # The rule's raw list is what gets handed to the filter...
    assert mock_filter.await_args.args[2] == ["connected_chat", "someone_elses_chat"]
    assert mock_filter.await_args.kwargs["rule_id"] == rule.id
    # ...checked against the RULE's carrier, not whatever the payload names.
    assert mock_filter.await_args.args[1] == rule.carrier_id
    # ...and only the surviving id reaches the sender.
    mock_deliver.assert_awaited_once_with(
        payload,
        ["ops@example.com"],
        ["connected_chat"],
        carrier_name=None,
    )


@pytest.mark.asyncio
async def test_execute_automation_rule_without_db_drops_all_telegram_chat_ids():
    """No session means the connected set cannot be read, so every chat id is
    dropped rather than sent unverified. Emails are unaffected."""
    payload = {
        "event_type": "document_expiring_soon",
        "client_id": 42,
        "title": "Document Expiring",
        "message": "A document is expiring soon.",
    }
    rule = _make_rule(
        actions={
            "type": "notify_channels",
            "emails": ["ops@example.com"],
            "telegram_chat_ids": ["chat_1"],
        }
    )

    mock_deliver = AsyncMock(
        return_value={"emails_sent": 1, "telegram_sent": 0, "failures": []}
    )

    with patch(
        "src.workers.tasks.notification_dispatch.deliver_to_custom_channels",
        mock_deliver,
    ):
        await _execute_automation_rule(rule, payload, db=None)

    mock_deliver.assert_awaited_once_with(
        payload,
        ["ops@example.com"],
        [],
        carrier_name=None,
    )


@pytest.mark.asyncio
async def test_execute_automation_rule_notify_channels_resolves_carrier_name():
    """When a db session is supplied, the carrier name is looked up by the
    rule's carrier_id and passed through to deliver_to_custom_channels."""
    payload = {
        "event_type": "document_expiring_soon",
        "client_id": 42,
        "title": "Document Expiring",
        "message": "A document is expiring soon.",
    }
    rule = _make_rule(
        actions={
            "type": "notify_channels",
            "emails": ["ops@example.com"],
            "telegram_chat_ids": [],
        }
    )

    mock_carrier = MagicMock()
    mock_carrier.name = "Acme Trucking"
    mock_db = AsyncMock()
    mock_db.get = AsyncMock(return_value=mock_carrier)

    mock_deliver = AsyncMock(
        return_value={"emails_sent": 1, "telegram_sent": 0, "failures": []}
    )

    with patch(
        "src.workers.tasks.notification_dispatch.deliver_to_custom_channels",
        mock_deliver,
    ):
        await _execute_automation_rule(rule, payload, db=mock_db)

    mock_deliver.assert_awaited_once_with(
        payload,
        ["ops@example.com"],
        [],
        carrier_name="Acme Trucking",
    )


@pytest.mark.asyncio
async def test_execute_automation_rule_notify_channels_condition_not_met_skips():
    """If conditions don't match the payload, deliver_to_custom_channels is
    never called (fallthrough behaviour must be preserved)."""
    payload = {
        "event_type": "document_expiring_soon",
        "client_id": 42,
        "some_field": "actual_value",
    }
    rule = _make_rule(
        conditions={"some_field": "expected_value"},
        actions={
            "type": "notify_channels",
            "emails": ["ops@example.com"],
            "telegram_chat_ids": [],
        },
    )

    mock_deliver = AsyncMock()

    with patch(
        "src.workers.tasks.notification_dispatch.deliver_to_custom_channels",
        mock_deliver,
    ):
        await _execute_automation_rule(rule, payload, db=None)

    mock_deliver.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_automation_rule_checks_the_rules_carrier_not_the_payloads():
    """The rule's carrier authorises the rule's destinations.

    The dispatcher only pairs a rule with its own carrier's payload, so the
    two agree in production. Driving them apart here pins which one the check
    reads: keyed on the payload, a rule could be validated against a carrier
    that never connected the chat.
    """
    payload = {
        "event_type": "safety_event_created",
        "client_id": 999,
        "title": "Harsh Braking",
        "message": "A safety event was recorded.",
    }
    rule = _make_rule(
        carrier_id=42,
        actions={
            "type": "notify_channels",
            "emails": [],
            "telegram_chat_ids": ["-100group"],
        },
    )

    mock_filter = AsyncMock(return_value=[])
    mock_db = AsyncMock()
    mock_db.get = AsyncMock(return_value=None)

    with (
        patch(
            "src.workers.tasks.notification_dispatch.deliver_to_custom_channels",
            AsyncMock(
                return_value={"emails_sent": 0, "telegram_sent": 0, "failures": []}
            ),
        ),
        patch(
            "src.workers.tasks.notification_dispatch.drop_unconnected_chat_ids",
            mock_filter,
        ),
    ):
        await _execute_automation_rule(rule, payload, db=mock_db)

    assert mock_filter.await_args.args[1] == 42
    mock_db.get.assert_awaited_once()
    assert mock_db.get.await_args.args[1] == 42
