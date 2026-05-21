"""Unit tests for the conversation-summary listener.

The listener is invoked by ``UcEventDispatcher`` for MESSAGE_CREATED and
MESSAGE_UPDATED events. Its job is to filter out non-summarisable events
and, when valid, enqueue a debounced Celery task. These tests mock Redis
and Celery so we can verify gating without a real broker.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.events.dispatcher import UcEventContext
from src.events.listeners import conversation_summary as listener_mod
from src.events.listeners.conversation_summary import (
    DEBOUNCE_KEY_TEMPLATE,
    SUMMARIZE_TASK_NAME,
    on_message_event_for_summary,
)
from src.events.types import UcEventType

pytestmark = pytest.mark.asyncio


def _make_ctx(
    *,
    event_type: UcEventType = UcEventType.MESSAGE_CREATED,
    redis_set_returns: bool = True,
    has_celery: bool = True,
) -> tuple[UcEventContext, MagicMock]:
    redis = AsyncMock()
    redis.set = AsyncMock(return_value=redis_set_returns)
    redis.delete = AsyncMock(return_value=1)

    @asynccontextmanager
    async def _session_factory():
        yield AsyncMock()

    celery = MagicMock() if has_celery else None
    if celery is not None:
        celery.send_task = MagicMock()

    ctx = UcEventContext(
        redis=redis,
        db_session_factory=_session_factory,
        celery=celery,
        event_type=event_type,
    )
    return ctx, celery


@pytest.fixture
def patched_db_lookup():
    """Patch the conversation/contact lookups inside the listener."""
    with (
        patch.object(listener_mod, "UcConversation") as MConv,
        patch.object(listener_mod, "UcContact") as MContact,
    ):
        MConv.find = AsyncMock()
        MContact.find = AsyncMock()
        yield {"UcConversation": MConv, "UcContact": MContact}


class TestListenerFastFilters:
    async def test_skips_when_missing_conversation_id(self):
        ctx, celery = _make_ctx()
        await on_message_event_for_summary({"message_id": 1}, ctx)
        assert celery.send_task.call_count == 0

    async def test_skips_when_missing_message_id(self):
        ctx, celery = _make_ctx()
        await on_message_event_for_summary({"conversation_id": 5}, ctx)
        assert celery.send_task.call_count == 0

    async def test_skips_activity_message_type(self):
        ctx, celery = _make_ctx()
        payload = {
            "conversation_id": 5,
            "message_id": 1,
            "message_type": "activity",
        }
        await on_message_event_for_summary(payload, ctx)
        assert celery.send_task.call_count == 0

    async def test_skips_message_updated_without_content_attributes(self):
        ctx, celery = _make_ctx(event_type=UcEventType.MESSAGE_UPDATED)
        # A bare status flip (delivered → read) has no content_attributes.
        payload = {
            "conversation_id": 5,
            "message_id": 1,
            "status": "read",
        }
        await on_message_event_for_summary(payload, ctx)
        assert celery.send_task.call_count == 0


class TestListenerDriverLinkGate:
    async def test_skips_when_contact_has_no_driver(self, patched_db_lookup):
        ctx, celery = _make_ctx()
        conv = MagicMock()
        conv.contact_id = 20
        contact = MagicMock()
        contact.driver_id = None
        patched_db_lookup["UcConversation"].find.return_value = conv
        patched_db_lookup["UcContact"].find.return_value = contact

        await on_message_event_for_summary({"conversation_id": 5, "message_id": 1}, ctx)

        assert celery.send_task.call_count == 0
        ctx.redis.set.assert_not_awaited()

    async def test_skips_when_conversation_missing(self, patched_db_lookup):
        ctx, celery = _make_ctx()
        patched_db_lookup["UcConversation"].find.return_value = None

        await on_message_event_for_summary({"conversation_id": 5, "message_id": 1}, ctx)

        assert celery.send_task.call_count == 0


class TestListenerDebounceAndDispatch:
    async def test_enqueues_celery_task_on_first_event_in_window(
        self, patched_db_lookup
    ):
        ctx, celery = _make_ctx()
        conv = MagicMock()
        conv.contact_id = 20
        contact = MagicMock()
        contact.driver_id = 42
        patched_db_lookup["UcConversation"].find.return_value = conv
        patched_db_lookup["UcContact"].find.return_value = contact

        await on_message_event_for_summary({"conversation_id": 5, "message_id": 7}, ctx)

        ctx.redis.set.assert_awaited_once_with(
            DEBOUNCE_KEY_TEMPLATE.format(conversation_id=5),
            "1",
            nx=True,
            ex=30,
        )
        celery.send_task.assert_called_once()
        call_args = celery.send_task.call_args
        assert call_args.args[0] == SUMMARIZE_TASK_NAME
        sent_payload = call_args.kwargs["args"][0]
        assert sent_payload == {
            "conversation_id": 5,
            "trigger_message_id": 7,
        }
        assert call_args.kwargs["countdown"] == 20

    async def test_skips_celery_when_debounce_key_already_set(self, patched_db_lookup):
        ctx, celery = _make_ctx(redis_set_returns=False)
        conv = MagicMock()
        conv.contact_id = 20
        contact = MagicMock()
        contact.driver_id = 42
        patched_db_lookup["UcConversation"].find.return_value = conv
        patched_db_lookup["UcContact"].find.return_value = contact

        await on_message_event_for_summary({"conversation_id": 5, "message_id": 7}, ctx)

        celery.send_task.assert_not_called()

    async def test_falls_back_to_module_level_celery_when_ctx_has_none(
        self, patched_db_lookup
    ):
        """Inbound flows run inside a Celery worker where ctx.celery is None.

        We must still summarise — fall back to the module-level Celery
        app rather than swallowing the event.
        """
        ctx, _celery = _make_ctx(has_celery=False)
        conv = MagicMock()
        conv.contact_id = 20
        contact = MagicMock()
        contact.driver_id = 42
        patched_db_lookup["UcConversation"].find.return_value = conv
        patched_db_lookup["UcContact"].find.return_value = contact

        from src.workers import celery_app as celery_app_mod

        with patch.object(celery_app_mod, "app") as mock_app:
            mock_app.send_task = MagicMock()
            await on_message_event_for_summary(
                {"conversation_id": 5, "message_id": 7}, ctx
            )
            mock_app.send_task.assert_called_once()
            assert mock_app.send_task.call_args.args[0] == SUMMARIZE_TASK_NAME

    async def test_message_updated_with_content_attributes_proceeds(
        self, patched_db_lookup
    ):
        """Voice-call transcript writes arrive as MESSAGE_UPDATED with content_attributes."""
        ctx, celery = _make_ctx(event_type=UcEventType.MESSAGE_UPDATED)
        conv = MagicMock()
        conv.contact_id = 20
        contact = MagicMock()
        contact.driver_id = 42
        patched_db_lookup["UcConversation"].find.return_value = conv
        patched_db_lookup["UcContact"].find.return_value = contact

        payload = {
            "conversation_id": 5,
            "message_id": 7,
            "content_attributes": {"data": {"transcript": {"status": "ready"}}},
        }
        await on_message_event_for_summary(payload, ctx)

        celery.send_task.assert_called_once()
