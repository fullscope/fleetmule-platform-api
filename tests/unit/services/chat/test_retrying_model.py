"""Unit tests for RetryingModel — per-leg retry wrapper.

All tests are async (asyncio_mode = "auto" in pyproject.toml).
asyncio.sleep is always patched to avoid real delays.
structlog is patched via unittest.mock.patch on the module-level ``logger``
object in retrying_model.py so we can assert on log calls without any
structlog configuration dependency.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest
from fleetmule_core.services.chat.retrying_model import RetryingModel
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.settings import ModelSettings

from tests.conftest import requires_eng677_core

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

_MOCK_MODEL_NAME = "mock-provider:mock-model"


def _make_response() -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content="test")],
        model_name=_MOCK_MODEL_NAME,
        timestamp=datetime.now(UTC),
    )


def _make_api_error() -> ModelAPIError:
    return ModelAPIError(_MOCK_MODEL_NAME, "transient API failure")


@dataclass
class _MockWrapped(Model):
    """Minimal Model implementation used as the wrapped model in all tests."""

    _name: str = _MOCK_MODEL_NAME

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def system(self) -> str:
        return "mock"

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:  # pragma: no cover — overridden by mock in each test
        raise NotImplementedError

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context=None,
    ) -> AsyncIterator[StreamedResponse]:  # pragma: no cover
        yield None  # type: ignore[misc]


@pytest.fixture(autouse=True)
def patch_sleep(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Replace asyncio.sleep in retrying_model with a no-op AsyncMock."""
    mock = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "fleetmule_core.services.chat.retrying_model.asyncio.sleep", mock
    )
    return mock


@pytest.fixture()
def mock_logger() -> MagicMock:
    """Patch the module-level structlog logger in retrying_model."""
    with patch("fleetmule_core.services.chat.retrying_model.logger") as m:
        yield m


# ---------------------------------------------------------------------------
# request() tests
# ---------------------------------------------------------------------------


class TestRetryingModelRequest:
    """Tests for RetryingModel.request()."""

    async def test_request_succeeds_on_first_attempt(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """Happy path: wrapped.request returns immediately; no retry logged."""
        expected = _make_response()
        wrapped = _MockWrapped()
        wrapped.request = AsyncMock(return_value=expected)

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=100.0)
        result = await model.request([], None, None)

        assert result is expected
        wrapped.request.assert_awaited_once()
        mock_logger.warning.assert_not_called()
        patch_sleep.assert_not_awaited()

    async def test_request_retries_then_succeeds(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """Two ModelAPIErrors then success: 3 total calls, 2 warning logs, 2 sleeps."""
        expected = _make_response()
        wrapped = _MockWrapped()
        wrapped.request = AsyncMock(
            side_effect=[_make_api_error(), _make_api_error(), expected]
        )

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=100.0)
        result = await model.request([], None, None)

        assert result is expected
        assert wrapped.request.await_count == 3
        assert mock_logger.warning.call_count == 2
        # Verify the log event name
        for c in mock_logger.warning.call_args_list:
            assert c.args[0] == "retrying_model_attempt_failed"
        assert patch_sleep.await_count == 2

    async def test_request_retries_exhausted_then_raises(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """All 3 attempts fail: re-raises final exception; 3 warnings logged."""
        exc = _make_api_error()
        wrapped = _MockWrapped()
        wrapped.request = AsyncMock(side_effect=exc)

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=100.0)
        with pytest.raises(ModelAPIError):
            await model.request([], None, None)

        assert wrapped.request.await_count == 3
        assert mock_logger.warning.call_count == 3
        # Sleep only between attempts — not after the final one
        assert patch_sleep.await_count == 2

    async def test_non_retryable_propagates_immediately(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """ValueError (not in _RETRYABLE) propagates on the first attempt."""
        wrapped = _MockWrapped()
        wrapped.request = AsyncMock(side_effect=ValueError("bad input"))

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=100.0)
        with pytest.raises(ValueError, match="bad input"):
            await model.request([], None, None)

        wrapped.request.assert_awaited_once()
        mock_logger.warning.assert_not_called()
        patch_sleep.assert_not_awaited()

    @requires_eng677_core
    async def test_httpx_timeout_is_not_retried(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """A timed-out attempt re-raises at once, so the chain moves to its next
        leg: the attempt has already spent the whole budget (ENG-677)."""
        wrapped = _MockWrapped()
        wrapped.request = AsyncMock(
            side_effect=[httpx.TimeoutException("timed out"), _make_response()]
        )

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=50.0)
        with pytest.raises(httpx.TimeoutException):
            await model.request([], None, None)

        assert wrapped.request.await_count == 1
        patch_sleep.assert_not_awaited()

    @requires_eng677_core
    async def test_asyncio_timeout_is_not_retried(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        wrapped = _MockWrapped()
        wrapped.request = AsyncMock(side_effect=[TimeoutError(), _make_response()])

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=50.0)
        with pytest.raises(TimeoutError):
            await model.request([], None, None)

        assert wrapped.request.await_count == 1

    async def test_unexpected_model_behavior_is_retryable(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """UnexpectedModelBehavior triggers the retry loop."""
        expected = _make_response()
        wrapped = _MockWrapped()
        wrapped.request = AsyncMock(
            side_effect=[UnexpectedModelBehavior("weird response"), expected]
        )

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=50.0)
        result = await model.request([], None, None)

        assert result is expected
        assert wrapped.request.await_count == 2

    async def test_backoff_sleep_is_called_with_exponential_values(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """Sleep durations follow backoff_ms * 2^attempt (seconds)."""
        backoff_ms = 200.0
        wrapped = _MockWrapped()
        # Fail twice then succeed so we get 2 sleeps
        wrapped.request = AsyncMock(
            side_effect=[_make_api_error(), _make_api_error(), _make_response()]
        )

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=backoff_ms)
        await model.request([], None, None)

        # attempt=0 → backoff_ms * 2^0 / 1000 = 0.2s
        # attempt=1 → backoff_ms * 2^1 / 1000 = 0.4s
        expected_delays = [
            call(backoff_ms * (2**0) / 1000.0),
            call(backoff_ms * (2**1) / 1000.0),
        ]
        assert patch_sleep.await_args_list == expected_delays


# ---------------------------------------------------------------------------
# request_stream() tests
# ---------------------------------------------------------------------------


class _FakeStream:
    """Minimal stub for StreamedResponse."""

    def __repr__(self) -> str:
        return "<FakeStream>"


def _make_working_stream_model(fake_stream: _FakeStream) -> _MockWrapped:
    """Return a _MockWrapped whose request_stream yields fake_stream normally."""

    @asynccontextmanager
    async def _stream(*args, **kwargs):
        yield fake_stream

    wrapped = _MockWrapped()
    wrapped.request_stream = _stream
    return wrapped


def _make_failing_stream_model(
    n_failures: int, fake_stream: _FakeStream
) -> _MockWrapped:
    """Return a model whose request_stream fails n_failures times then succeeds."""
    call_count = 0

    @asynccontextmanager
    async def _stream(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= n_failures:
            raise _make_api_error()
        yield fake_stream

    wrapped = _MockWrapped()
    wrapped.request_stream = _stream
    return wrapped


def _make_always_failing_stream_model() -> _MockWrapped:
    """Return a model whose request_stream always raises on __aenter__."""

    @asynccontextmanager
    async def _stream(*args, **kwargs):
        raise _make_api_error()
        yield  # pragma: no cover — needed so @asynccontextmanager works

    wrapped = _MockWrapped()
    wrapped.request_stream = _stream
    return wrapped


class TestRetryingModelRequestStream:
    """Tests for RetryingModel.request_stream()."""

    async def test_stream_retry_acquisition_only_succeeds(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """__aenter__ raises once then succeeds; yields stream; 1 warning with phase."""
        fake_stream = _FakeStream()
        wrapped = _make_failing_stream_model(n_failures=1, fake_stream=fake_stream)

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=100.0)
        yielded_stream = None
        async with model.request_stream([], None, None) as stream:
            yielded_stream = stream

        assert yielded_stream is fake_stream
        assert mock_logger.warning.call_count == 1
        warn_kwargs = mock_logger.warning.call_args.kwargs
        assert warn_kwargs.get("phase") == "stream_acquisition"
        assert patch_sleep.await_count == 1

    async def test_stream_mid_stream_error_propagates_unchanged(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """Mid-stream error after successful acquisition is NOT retried."""
        fake_stream = _FakeStream()
        wrapped = _make_working_stream_model(fake_stream)

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=100.0)
        mid_stream_exc = _make_api_error()

        with pytest.raises(ModelAPIError) as exc_info:
            async with model.request_stream([], None, None) as stream:
                assert stream is fake_stream
                # Simulate mid-stream error inside the consumer
                raise mid_stream_exc

        # Must be the original exception, not a new one
        assert exc_info.value is mid_stream_exc
        # No retry: sleep was never called; no second acquisition attempt
        patch_sleep.assert_not_awaited()

    async def test_stream_acquisition_exhausted_raises(
        self, patch_sleep: AsyncMock, mock_logger: MagicMock
    ):
        """All acquisition attempts fail; RetryingModel re-raises after max_attempts."""
        wrapped = _make_always_failing_stream_model()

        model = RetryingModel(wrapped, max_attempts=3, backoff_ms=100.0)
        with pytest.raises(ModelAPIError):
            async with model.request_stream([], None, None):
                pass  # pragma: no cover

        assert mock_logger.warning.call_count == 3
        # Sleep between attempts (not after final)
        assert patch_sleep.await_count == 2
        # All warnings carry phase="stream_acquisition"
        for c in mock_logger.warning.call_args_list:
            assert c.kwargs.get("phase") == "stream_acquisition"
