"""Unit tests for UcEventDispatcher."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from src.events.dispatcher import UcEventContext, UcEventDispatcher
from src.events.types import UcEventType


class TestEventDispatcher:
    async def test_dispatch_calls_registered_listeners(self):
        redis = AsyncMock()
        dispatcher = UcEventDispatcher(redis=redis, db_session_factory=MagicMock())

        listener1 = AsyncMock()
        listener2 = AsyncMock()
        dispatcher.register(UcEventType.MESSAGE_CREATED, listener1)
        dispatcher.register(UcEventType.MESSAGE_CREATED, listener2)

        payload = {"message_id": 1}
        await dispatcher.dispatch(UcEventType.MESSAGE_CREATED, payload)

        listener1.assert_called_once()
        listener2.assert_called_once()
        call_args = listener1.call_args
        assert call_args[0][0] == payload
        assert isinstance(call_args[0][1], UcEventContext)
        assert call_args[0][1].event_type == UcEventType.MESSAGE_CREATED

    async def test_dispatch_isolates_listener_errors(self):
        redis = AsyncMock()
        dispatcher = UcEventDispatcher(redis=redis, db_session_factory=MagicMock())

        failing_listener = AsyncMock(side_effect=RuntimeError("boom"))
        surviving_listener = AsyncMock()

        dispatcher.register(UcEventType.MESSAGE_CREATED, failing_listener)
        dispatcher.register(UcEventType.MESSAGE_CREATED, surviving_listener)

        await dispatcher.dispatch(UcEventType.MESSAGE_CREATED, {"id": 1})

        failing_listener.assert_called_once()
        surviving_listener.assert_called_once()

    async def test_dispatch_with_no_listeners_does_not_error(self):
        redis = AsyncMock()
        dispatcher = UcEventDispatcher(redis=redis, db_session_factory=MagicMock())
        await dispatcher.dispatch(UcEventType.INBOX_UPDATED, {"inbox_id": 1})

    async def test_register_multiple_event_types(self):
        redis = AsyncMock()
        dispatcher = UcEventDispatcher(redis=redis, db_session_factory=MagicMock())

        listener_a = AsyncMock()
        listener_b = AsyncMock()
        dispatcher.register(UcEventType.MESSAGE_CREATED, listener_a)
        dispatcher.register(UcEventType.CONVERSATION_CREATED, listener_b)

        await dispatcher.dispatch(UcEventType.MESSAGE_CREATED, {})
        await dispatcher.dispatch(UcEventType.CONVERSATION_CREATED, {})

        listener_a.assert_called_once()
        listener_b.assert_called_once()

    async def test_listeners_receive_only_their_event_type(self):
        """A listener registered for MESSAGE_CREATED should not fire when
        CONVERSATION_CREATED is dispatched."""
        redis = AsyncMock()
        dispatcher = UcEventDispatcher(redis=redis, db_session_factory=MagicMock())

        wrong_listener = AsyncMock()
        right_listener = AsyncMock()
        dispatcher.register(UcEventType.MESSAGE_CREATED, wrong_listener)
        dispatcher.register(UcEventType.CONVERSATION_CREATED, right_listener)

        await dispatcher.dispatch(UcEventType.CONVERSATION_CREATED, {})

        wrong_listener.assert_not_called()
        right_listener.assert_called_once()

    async def test_context_includes_celery(self):
        redis = AsyncMock()
        celery = MagicMock()
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=MagicMock(), celery=celery
        )

        listener = AsyncMock()
        dispatcher.register(UcEventType.INBOX_UPDATED, listener)

        await dispatcher.dispatch(UcEventType.INBOX_UPDATED, {})

        ctx = listener.call_args[0][1]
        assert ctx.celery is celery
        assert ctx.redis is redis
