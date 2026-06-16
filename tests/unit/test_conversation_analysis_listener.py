"""Unit tests for the unified conversation-analysis listener.

The listener is invoked by ``UcEventDispatcher`` for MESSAGE_CREATED and
MESSAGE_UPDATED events. Its job is to filter out non-analysable events and,
when valid, enqueue a single debounced Celery task. These tests mock Redis and
Celery so we can verify gating without a real broker.

The eligibility gate accepts a conversation with EITHER a carrier OR a linked
driver (the worker derives the carrier from the driver), unifying what used to
be two separate listeners with a driver gate and a carrier gate respectively.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.events.dispatcher import UcEventContext
from src.events.listeners import conversation_analysis as listener_mod
from src.events.listeners.conversation_analysis import (
    ANALYSIS_TASK_NAME,
    DEBOUNCE_KEY_TEMPLATE,
    DEBOUNCE_TTL_SECONDS,
    TASK_COUNTDOWN_SECONDS,
    on_message_event_for_analysis,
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


def _conv(
    *, carrier_id=None, contact_id=20, ai_task_creation_enabled=True
) -> MagicMock:
    conv = MagicMock()
    conv.carrier_id = carrier_id
    conv.contact_id = contact_id
    conv.ai_task_creation_enabled = ai_task_creation_enabled
    return conv


def _contact(driver_id) -> MagicMock:
    c = MagicMock()
    c.driver_id = driver_id
    return c


class TestListenerFastFilters:
    async def test_skips_when_missing_conversation_id(self):
        ctx, celery = _make_ctx()
        await on_message_event_for_analysis({"message_id": 1}, ctx)
        assert celery.send_task.call_count == 0

    async def test_skips_when_missing_message_id(self):
        ctx, celery = _make_ctx()
        await on_message_event_for_analysis({"conversation_id": 5}, ctx)
        assert celery.send_task.call_count == 0

    async def test_skips_activity_message_type(self):
        ctx, celery = _make_ctx()
        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 1, "message_type": "activity"}, ctx
        )
        assert celery.send_task.call_count == 0

    async def test_skips_message_updated_without_content_attributes(self):
        ctx, celery = _make_ctx(event_type=UcEventType.MESSAGE_UPDATED)
        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 1, "status": "read"}, ctx
        )
        assert celery.send_task.call_count == 0

    async def test_skips_call_summary_redispatch(self):
        ctx, celery = _make_ctx(event_type=UcEventType.MESSAGE_UPDATED)
        await on_message_event_for_analysis(
            {
                "conversation_id": 5,
                "message_id": 1,
                "content_attributes": {"data": {"summary": {"status": "ready"}}},
            },
            ctx,
        )
        assert celery.send_task.call_count == 0


class TestListenerEligibilityGate:
    async def test_skips_when_no_carrier_and_no_driver(self, patched_db_lookup):
        ctx, celery = _make_ctx()
        patched_db_lookup["UcConversation"].find.return_value = _conv(carrier_id=None)
        patched_db_lookup["UcContact"].find.return_value = _contact(driver_id=None)

        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 1}, ctx
        )

        assert celery.send_task.call_count == 0
        ctx.redis.set.assert_not_awaited()

    async def test_skips_when_conversation_missing(self, patched_db_lookup):
        ctx, celery = _make_ctx()
        patched_db_lookup["UcConversation"].find.return_value = None

        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 1}, ctx
        )

        assert celery.send_task.call_count == 0

    async def test_schedules_when_carrier_set_without_driver(self, patched_db_lookup):
        """A carrier conversation with no contact-driver still schedules."""
        ctx, celery = _make_ctx()
        patched_db_lookup["UcConversation"].find.return_value = _conv(carrier_id=7)
        patched_db_lookup["UcContact"].find.return_value = _contact(driver_id=None)

        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 7}, ctx
        )

        celery.send_task.assert_called_once()

    async def test_skips_when_disabled_and_no_driver(self, patched_db_lookup):
        """Toggle off + non-driver conversation: nothing left to do (no task, no
        summary), so scheduling is skipped to save tokens."""
        ctx, celery = _make_ctx()
        patched_db_lookup["UcConversation"].find.return_value = _conv(
            carrier_id=7, ai_task_creation_enabled=False
        )
        patched_db_lookup["UcContact"].find.return_value = _contact(driver_id=None)

        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 1}, ctx
        )

        assert celery.send_task.call_count == 0
        ctx.redis.set.assert_not_awaited()

    async def test_schedules_when_disabled_but_driver_linked(self, patched_db_lookup):
        """Toggle off but driver-linked: still runs so the summary is refreshed
        (the suppressed task is enforced in the analysis service)."""
        ctx, celery = _make_ctx()
        patched_db_lookup["UcConversation"].find.return_value = _conv(
            carrier_id=7, ai_task_creation_enabled=False
        )
        patched_db_lookup["UcContact"].find.return_value = _contact(driver_id=42)

        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 7}, ctx
        )

        celery.send_task.assert_called_once()

    async def test_schedules_when_driver_linked_without_carrier(
        self, patched_db_lookup
    ):
        """A driver-linked NULL-carrier conversation qualifies (carrier derived
        from the driver in the worker)."""
        ctx, celery = _make_ctx()
        patched_db_lookup["UcConversation"].find.return_value = _conv(carrier_id=None)
        patched_db_lookup["UcContact"].find.return_value = _contact(driver_id=42)

        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 7}, ctx
        )

        celery.send_task.assert_called_once()


class TestListenerDebounceAndDispatch:
    async def test_enqueues_celery_task_on_first_event(self, patched_db_lookup):
        ctx, celery = _make_ctx()
        patched_db_lookup["UcConversation"].find.return_value = _conv(carrier_id=7)

        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 7}, ctx
        )

        ctx.redis.set.assert_awaited_once_with(
            DEBOUNCE_KEY_TEMPLATE.format(conversation_id=5),
            "1",
            nx=True,
            ex=DEBOUNCE_TTL_SECONDS,
        )
        celery.send_task.assert_called_once()
        call_args = celery.send_task.call_args
        assert call_args.args[0] == ANALYSIS_TASK_NAME
        assert call_args.kwargs["args"][0] == {
            "conversation_id": 5,
            "trigger_message_id": 7,
        }
        assert call_args.kwargs["countdown"] == TASK_COUNTDOWN_SECONDS

    async def test_debounced_when_key_already_set(self, patched_db_lookup):
        ctx, celery = _make_ctx(redis_set_returns=False)
        patched_db_lookup["UcConversation"].find.return_value = _conv(carrier_id=7)

        await on_message_event_for_analysis(
            {"conversation_id": 5, "message_id": 7}, ctx
        )

        celery.send_task.assert_not_called()

    async def test_falls_back_to_module_celery_when_ctx_none(self, patched_db_lookup):
        ctx, _celery = _make_ctx(has_celery=False)
        patched_db_lookup["UcConversation"].find.return_value = _conv(carrier_id=7)

        from src.workers import celery_app as celery_app_mod

        with patch.object(celery_app_mod, "app") as mock_app:
            mock_app.send_task = MagicMock()
            await on_message_event_for_analysis(
                {"conversation_id": 5, "message_id": 7}, ctx
            )
            mock_app.send_task.assert_called_once()
            assert mock_app.send_task.call_args.args[0] == ANALYSIS_TASK_NAME

    async def test_message_updated_with_content_attributes_proceeds(
        self, patched_db_lookup
    ):
        """Voice-call transcript writes arrive as MESSAGE_UPDATED with content_attributes."""
        ctx, celery = _make_ctx(event_type=UcEventType.MESSAGE_UPDATED)
        patched_db_lookup["UcConversation"].find.return_value = _conv(carrier_id=7)

        await on_message_event_for_analysis(
            {
                "conversation_id": 5,
                "message_id": 7,
                "content_attributes": {"data": {"transcript": {"status": "ready"}}},
            },
            ctx,
        )

        celery.send_task.assert_called_once()
