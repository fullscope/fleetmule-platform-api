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
) -> MagicMock:
    rule = MagicMock()
    rule.id = rule_id
    rule.name = name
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

    with patch(
        "src.workers.tasks.notification_dispatch.deliver_to_custom_channels",
        mock_deliver,
    ):
        await _execute_automation_rule(rule, payload, db=None)

    mock_deliver.assert_awaited_once_with(
        payload,
        ["ops@example.com", "safety@example.com"],
        ["chat_1"],
        carrier_name=None,
    )


@pytest.mark.asyncio
async def test_execute_automation_rule_notify_channels_resolves_carrier_name():
    """When a db session is supplied, the carrier name is looked up via
    payload['client_id'] and passed through to deliver_to_custom_channels."""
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
