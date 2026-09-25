"""Agent-action events: what the socket subscribes to, and how the API publishes."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.api.v1.endpoints.uc_ws import _CHANNELS, _event_visible_to
from src.events.types import AgentEventType
from src.services.agent_actions import realtime
from tests.conftest import requires_approval_surfaces_core


def _app_with_redis() -> MagicMock:
    app = MagicMock()
    app.state.unifiedchat_redis.publish = AsyncMock()
    return app


class TestTheSocket:
    def test_it_subscribes_to_every_agent_channel(self) -> None:
        assert {event.value for event in AgentEventType} <= set(_CHANNELS)

    def test_an_event_reaches_only_members_of_its_carrier(self) -> None:
        event = {"carrier_id": 7, "action_id": 3, "status": "proposed"}
        channel = AgentEventType.ACTION_PROPOSED.value

        assert _event_visible_to(event, {7}, False, channel=channel, user_id=5) is True
        assert _event_visible_to(event, {8}, True, channel=channel, user_id=5) is False

    def test_a_digest_reaches_its_reader_and_nobody_else_at_the_carrier(self) -> None:
        """A digest is one person's, down to which records it lists, so a
        colleague's browser is told nothing of it."""
        event = {"carrier_id": 7, "digest_id": 3, "user_id": 5}
        channel = AgentEventType.DIGEST_READY.value

        assert _event_visible_to(event, {7}, False, channel=channel, user_id=5) is True
        assert _event_visible_to(event, {7}, False, channel=channel, user_id=6) is False
        # And still only where they are a member.
        assert _event_visible_to(event, {8}, True, channel=channel, user_id=5) is False


class TestPublishing:
    @requires_approval_surfaces_core
    def test_the_channels_are_the_ones_core_publishes_on(self) -> None:
        from fleetmule_core.services.agent_actions.events import (
            AgentEventType as CoreEventType,
        )

        assert {event.value for event in AgentEventType} == {
            event.value for event in CoreEventType
        }

    @requires_approval_surfaces_core
    @pytest.mark.asyncio
    async def test_a_request_publishes_on_the_app_s_redis(self) -> None:
        app = _app_with_redis()

        await realtime.publish_from_app(
            app,
            AgentEventType.ACTION_DECIDED,
            carrier_id=7,
            action_id=3,
            status="approved",
        )

        channel, body = app.state.unifiedchat_redis.publish.await_args.args
        assert channel == "agent.action.decided"
        assert json.loads(body) == {
            "carrier_id": 7,
            "action_id": 3,
            "status": "approved",
        }

    @pytest.mark.asyncio
    async def test_a_core_that_predates_the_events_publishes_nothing(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(realtime, "APPROVAL_SURFACES_IN_CORE", False)
        app = _app_with_redis()

        await realtime.publish_from_app(
            app,
            AgentEventType.ACTION_DECIDED,
            carrier_id=7,
            action_id=3,
            status="approved",
        )

        app.state.unifiedchat_redis.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_app_without_unifiedchat_publishes_nothing(self) -> None:
        class _State:
            pass

        app = MagicMock()
        app.state = _State()

        await realtime.publish_from_app(
            app,
            AgentEventType.ACTION_DECIDED,
            carrier_id=7,
            action_id=3,
            status="approved",
        )
