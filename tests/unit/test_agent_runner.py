"""Unit tests for the cron agent runner retry/backoff logic."""

from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

# ``_run_agent_with_retry`` lives in ``headless_run`` — both unattended runners
# need the same backoff — and is re-exported here. The sleep and the logger it
# uses have to be patched where the function actually runs.
from src.workers.tasks.agent_runner import (
    _GEMINI_BACKOFF_BASE,
    _GEMINI_MAX_RETRIES,
    _run_agent_with_retry,
)


def _make_rate_limit_error(
    msg: str = "429 RESOURCE_EXHAUSTED: quota exceeded",
) -> Exception:
    return RuntimeError(msg)


def _make_other_error(msg: str = "500 Internal Server Error") -> Exception:
    return RuntimeError(msg)


class TestRunAgentWithRetry:
    """Tests for _run_agent_with_retry."""

    async def test_success_on_first_attempt_returns_result(self):
        """Happy path: agent succeeds immediately with no retries."""
        expected = MagicMock()
        agent = MagicMock()
        agent.run = AsyncMock(return_value=expected)
        deps = MagicMock()

        result = await _run_agent_with_retry(agent, "prompt", deps=deps)

        assert result is expected
        agent.run.assert_awaited_once_with("prompt", deps=deps)

    async def test_rate_limit_then_success_returns_result(self):
        """One 429 error followed by a successful call returns the result."""
        expected = MagicMock()
        agent = MagicMock()
        agent.run = AsyncMock(side_effect=[_make_rate_limit_error(), expected])
        deps = MagicMock()

        with patch(
            "src.workers.headless_run.asyncio.sleep", new_callable=AsyncMock
        ) as mock_sleep:
            result = await _run_agent_with_retry(agent, "prompt", deps=deps)

        assert result is expected
        assert agent.run.await_count == 2
        mock_sleep.assert_awaited_once_with(_GEMINI_BACKOFF_BASE * (2**0))  # 3.0s

    async def test_two_rate_limits_then_success_returns_result(self):
        """Two consecutive 429 errors then success — all three attempts used."""
        expected = MagicMock()
        agent = MagicMock()
        agent.run = AsyncMock(
            side_effect=[
                _make_rate_limit_error(),
                _make_rate_limit_error(),
                expected,
            ]
        )
        deps = MagicMock()

        with patch(
            "src.workers.headless_run.asyncio.sleep", new_callable=AsyncMock
        ) as mock_sleep:
            result = await _run_agent_with_retry(agent, "prompt", deps=deps)

        assert result is expected
        assert agent.run.await_count == 3
        # First retry: 3.0s, second retry: 6.0s
        assert mock_sleep.await_args_list == [
            call(_GEMINI_BACKOFF_BASE * (2**0)),
            call(_GEMINI_BACKOFF_BASE * (2**1)),
        ]

    async def test_rate_limit_backoff_delays_are_exponential(self):
        """Verify exact delay values: 3s, 6s, 12s for attempts 0, 1, 2."""
        assert _GEMINI_BACKOFF_BASE * (2**0) == 3.0
        assert _GEMINI_BACKOFF_BASE * (2**1) == 6.0
        assert _GEMINI_BACKOFF_BASE * (2**2) == 12.0

    async def test_all_retries_exhausted_on_rate_limit_raises(self):
        """When all attempts hit 429, the final exception is re-raised."""
        exc = _make_rate_limit_error()
        agent = MagicMock()
        agent.run = AsyncMock(side_effect=exc)
        deps = MagicMock()

        with patch(
            "src.workers.headless_run.asyncio.sleep", new_callable=AsyncMock
        ) as mock_sleep:
            with pytest.raises(RuntimeError, match="429 RESOURCE_EXHAUSTED"):
                await _run_agent_with_retry(agent, "prompt", deps=deps)

        # Should have attempted _GEMINI_MAX_RETRIES times
        assert agent.run.await_count == _GEMINI_MAX_RETRIES
        # Should have slept _GEMINI_MAX_RETRIES - 1 times (no sleep after final attempt)
        assert mock_sleep.await_count == _GEMINI_MAX_RETRIES - 1

    async def test_non_rate_limit_error_raises_immediately(self):
        """A non-429 error propagates on the first attempt with no sleep."""
        agent = MagicMock()
        agent.run = AsyncMock(side_effect=_make_other_error())
        deps = MagicMock()

        with patch(
            "src.workers.headless_run.asyncio.sleep", new_callable=AsyncMock
        ) as mock_sleep:
            with pytest.raises(RuntimeError, match="500 Internal Server Error"):
                await _run_agent_with_retry(agent, "prompt", deps=deps)

        agent.run.assert_awaited_once()
        mock_sleep.assert_not_awaited()

    async def test_429_without_resource_exhausted_raises_immediately(self):
        """A 429 error that does NOT contain 'RESOURCE_EXHAUSTED' is not retried."""
        agent = MagicMock()
        agent.run = AsyncMock(side_effect=RuntimeError("429 Too Many Requests"))
        deps = MagicMock()

        with patch(
            "src.workers.headless_run.asyncio.sleep", new_callable=AsyncMock
        ) as mock_sleep:
            with pytest.raises(RuntimeError, match="429 Too Many Requests"):
                await _run_agent_with_retry(agent, "prompt", deps=deps)

        agent.run.assert_awaited_once()
        mock_sleep.assert_not_awaited()

    async def test_resource_exhausted_without_429_raises_immediately(self):
        """An error with 'RESOURCE_EXHAUSTED' but without '429' is not retried."""
        agent = MagicMock()
        agent.run = AsyncMock(
            side_effect=RuntimeError("RESOURCE_EXHAUSTED: disk quota")
        )
        deps = MagicMock()

        with patch(
            "src.workers.headless_run.asyncio.sleep", new_callable=AsyncMock
        ) as mock_sleep:
            with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
                await _run_agent_with_retry(agent, "prompt", deps=deps)

        agent.run.assert_awaited_once()
        mock_sleep.assert_not_awaited()

    async def test_prompt_and_deps_forwarded_to_agent_run(self):
        """The prompt string and deps kwarg are passed through unchanged."""
        expected = MagicMock()
        agent = MagicMock()
        agent.run = AsyncMock(return_value=expected)
        deps = MagicMock()

        await _run_agent_with_retry(agent, "my custom prompt", deps=deps)

        agent.run.assert_awaited_once_with("my custom prompt", deps=deps)

    async def test_rate_limit_retry_logs_warning(self):
        """A 429 error during retry should produce a structlog warning."""
        expected = MagicMock()
        agent = MagicMock()
        agent.run = AsyncMock(side_effect=[_make_rate_limit_error(), expected])
        deps = MagicMock()

        with patch("src.workers.headless_run.asyncio.sleep", new_callable=AsyncMock):
            with patch("src.workers.headless_run.logger") as mock_logger:
                await _run_agent_with_retry(agent, "prompt", deps=deps)

        mock_logger.warning.assert_called_once_with(
            "gemini_rate_limited_retrying",
            attempt=1,
            max_retries=_GEMINI_MAX_RETRIES,
            delay_seconds=_GEMINI_BACKOFF_BASE,
        )

    async def test_max_retries_constant_is_three(self):
        """_GEMINI_MAX_RETRIES must be 3 as specified in the task."""
        assert _GEMINI_MAX_RETRIES == 3

    async def test_extra_run_kwargs_forwarded_to_agent_run(self):
        """Arbitrary **run_kwargs (model, message_history, usage_limits) forward."""
        expected = MagicMock()
        agent = MagicMock()
        agent.run = AsyncMock(return_value=expected)
        deps = MagicMock()
        model = MagicMock()
        usage_limits = MagicMock()

        result = await _run_agent_with_retry(
            agent,
            "prompt",
            deps=deps,
            model=model,
            message_history=[],
            usage_limits=usage_limits,
        )

        assert result is expected
        agent.run.assert_awaited_once_with(
            "prompt",
            deps=deps,
            model=model,
            message_history=[],
            usage_limits=usage_limits,
        )

    async def test_extra_run_kwargs_forwarded_on_retry(self):
        """**run_kwargs are forwarded on every retry attempt, not just the first."""
        expected = MagicMock()
        agent = MagicMock()
        agent.run = AsyncMock(side_effect=[_make_rate_limit_error(), expected])
        deps = MagicMock()
        model = MagicMock()

        with patch("src.workers.headless_run.asyncio.sleep", new_callable=AsyncMock):
            result = await _run_agent_with_retry(
                agent, "prompt", deps=deps, model=model
            )

        assert result is expected
        assert agent.run.await_count == 2
        for call_args in agent.run.await_args_list:
            assert call_args.kwargs["model"] is model
