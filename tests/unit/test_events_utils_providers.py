"""Unit tests covering coverage gaps in events listeners, utils, and UC providers.

Covers:
- events/listeners/__init__.py  (register_listeners)
- events/listeners/uc_realtime_listener.py  (on_realtime_event)
- utils/logging.py  (get_debug_logger — non-data-URL branch)
- utils/spreadsheet.py  (decode_data_url raw base64 branch)
- services/unifiedchat_service/providers/__init__.py  (singleton factories)
"""

from __future__ import annotations

import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import src.services.unifiedchat_service.providers as uc_providers
from src.events.dispatcher import UcEventContext, UcEventDispatcher
from src.events.listeners import register_listeners
from src.events.listeners.uc_realtime_listener import on_realtime_event
from src.events.types import UcEventType
from src.utils.logging import get_debug_logger
from src.utils.spreadsheet import decode_data_url

# ---------------------------------------------------------------------------
# register_listeners
# ---------------------------------------------------------------------------


class TestRegisterListeners:
    def test_register_listeners_registers_all_event_types(self):
        dispatcher = UcEventDispatcher(
            redis=MagicMock(), db_session_factory=MagicMock()
        )
        register_listeners(dispatcher)

        expected_types = [
            UcEventType.MESSAGE_CREATED,
            UcEventType.CONVERSATION_CREATED,
            UcEventType.CONVERSATION_STATUS_CHANGED,
            UcEventType.CONVERSATION_UPDATED,
            UcEventType.INBOX_UPDATED,
            UcEventType.MESSAGE_UPDATED,
            UcEventType.CALL_STATUS_UPDATED,
        ]
        for event_type in expected_types:
            assert event_type in dispatcher._listeners, (
                f"{event_type!r} was not registered"
            )
            assert len(dispatcher._listeners[event_type]) >= 1, (
                f"{event_type!r} has no listeners"
            )

    def test_register_listeners_does_not_register_contact_updated(self):
        """CONTACT_UPDATED is not wired in register_listeners — confirm it's absent."""
        dispatcher = UcEventDispatcher(
            redis=MagicMock(), db_session_factory=MagicMock()
        )
        register_listeners(dispatcher)
        assert UcEventType.CONTACT_UPDATED not in dispatcher._listeners


# ---------------------------------------------------------------------------
# on_realtime_event
# ---------------------------------------------------------------------------


class TestOnRealtimeEvent:
    async def test_publishes_to_redis_with_correct_channel_and_payload(self):
        redis_mock = AsyncMock()
        ctx = UcEventContext(
            redis=redis_mock,
            db_session_factory=MagicMock(),
            celery=None,
            event_type=UcEventType.MESSAGE_CREATED,
        )
        payload = {"carrier_id": 1, "message": "test"}
        await on_realtime_event(payload, ctx)
        redis_mock.publish.assert_called_once_with(
            UcEventType.MESSAGE_CREATED.value,
            json.dumps(payload),
        )

    async def test_publishes_conversation_created_event(self):
        redis_mock = AsyncMock()
        ctx = UcEventContext(
            redis=redis_mock,
            db_session_factory=MagicMock(),
            celery=None,
            event_type=UcEventType.CONVERSATION_CREATED,
        )
        payload = {"carrier_id": 2, "conversation_id": 99}
        await on_realtime_event(payload, ctx)
        redis_mock.publish.assert_called_once_with(
            UcEventType.CONVERSATION_CREATED.value,
            json.dumps(payload),
        )

    async def test_publishes_empty_payload(self):
        redis_mock = AsyncMock()
        ctx = UcEventContext(
            redis=redis_mock,
            db_session_factory=MagicMock(),
            celery=None,
            event_type=UcEventType.INBOX_UPDATED,
        )
        await on_realtime_event({}, ctx)
        redis_mock.publish.assert_called_once_with(
            UcEventType.INBOX_UPDATED.value,
            json.dumps({}),
        )


# ---------------------------------------------------------------------------
# get_debug_logger (utils/logging.py line 182)
# ---------------------------------------------------------------------------


class TestGetDebugLogger:
    def test_returns_structlog_logger(self):
        logger = get_debug_logger()
        # structlog bound loggers expose a 'debug' method (and others)
        assert hasattr(logger, "debug")
        assert hasattr(logger, "info")
        assert hasattr(logger, "warning")
        assert hasattr(logger, "error")

    def test_uses_log_debug_logger_name_from_settings(self):
        """get_debug_logger() should call structlog.get_logger with the
        configured LOG_DEBUG_LOGGER_NAME."""
        import structlog

        from src.settings import settings

        with patch.object(structlog, "get_logger", wraps=structlog.get_logger) as spy:
            get_debug_logger()
            spy.assert_called_once_with(settings.LOG_DEBUG_LOGGER_NAME)


# ---------------------------------------------------------------------------
# decode_data_url — raw base64 (non-data-URL) branch
# ---------------------------------------------------------------------------


class TestDecodeDataUrlRawBase64:
    def test_raw_base64_string_decodes_correctly(self):
        raw = base64.b64encode(b"hello world").decode()
        result = decode_data_url(raw)
        assert result == b"hello world"

    def test_raw_base64_with_binary_data(self):
        original = bytes(range(256))
        raw = base64.b64encode(original).decode()
        result = decode_data_url(raw)
        assert result == original

    def test_raw_base64_empty_bytes(self):
        raw = base64.b64encode(b"").decode()
        result = decode_data_url(raw)
        assert result == b""


# ---------------------------------------------------------------------------
# UC provider singletons
# ---------------------------------------------------------------------------


class TestGetTwilioServiceSingleton:
    def test_returns_same_instance_on_repeated_calls(self):
        uc_providers._twilio_instance = None
        try:
            with patch.object(
                uc_providers, "TwilioService", return_value=MagicMock()
            ) as mock_cls:
                svc1 = uc_providers.get_twilio_service()
                svc2 = uc_providers.get_twilio_service()
                mock_cls.assert_called_once()
                assert svc1 is svc2
        finally:
            uc_providers._twilio_instance = None

    def test_constructs_new_instance_after_reset(self):
        uc_providers._twilio_instance = None
        try:
            instance_a = MagicMock(name="instance_a")
            instance_b = MagicMock(name="instance_b")
            with patch.object(
                uc_providers,
                "TwilioService",
                side_effect=[instance_a, instance_b],
            ):
                svc1 = uc_providers.get_twilio_service()
                assert svc1 is instance_a
                uc_providers._twilio_instance = None
                svc2 = uc_providers.get_twilio_service()
                assert svc2 is instance_b
        finally:
            uc_providers._twilio_instance = None


class TestGetAgentMailEmailServiceSingleton:
    def test_returns_same_instance_on_repeated_calls(self):
        uc_providers._agentmail_instance = None
        try:
            with patch.object(
                uc_providers, "AgentMailEmailService", return_value=MagicMock()
            ) as mock_cls:
                svc1 = uc_providers.get_agentmail_email_service()
                svc2 = uc_providers.get_agentmail_email_service()
                mock_cls.assert_called_once()
                assert svc1 is svc2
        finally:
            uc_providers._agentmail_instance = None

    def test_constructs_new_instance_after_reset(self):
        uc_providers._agentmail_instance = None
        try:
            instance_a = MagicMock(name="instance_a")
            instance_b = MagicMock(name="instance_b")
            with patch.object(
                uc_providers,
                "AgentMailEmailService",
                side_effect=[instance_a, instance_b],
            ):
                svc1 = uc_providers.get_agentmail_email_service()
                assert svc1 is instance_a
                uc_providers._agentmail_instance = None
                svc2 = uc_providers.get_agentmail_email_service()
                assert svc2 is instance_b
        finally:
            uc_providers._agentmail_instance = None
