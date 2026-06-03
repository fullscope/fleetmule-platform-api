"""Unit tests for agent_runner.py: _build_system_prompt and Celery task metadata.

The _run_agent_with_retry function is tested in tests/unit/test_agent_runner.py.
These tests cover the system prompt builder and Celery task configuration.
"""

from __future__ import annotations

from unittest.mock import patch

# ---------------------------------------------------------------------------
# TestBuildSystemPrompt
# ---------------------------------------------------------------------------


class TestBuildSystemPrompt:
    def test_includes_client_name(self):
        from src.workers.tasks.agent_runner import _build_system_prompt

        prompt = _build_system_prompt("Acme Trucking", [])
        assert "Acme Trucking" in prompt

    def test_includes_today_date(self):
        from datetime import UTC, datetime

        from src.workers.tasks.agent_runner import _build_system_prompt

        prompt = _build_system_prompt("TestCorp", [])
        today = datetime.now(UTC).strftime("%A, %B %d, %Y")
        assert today in prompt

    def test_includes_domain_context(self):
        from src.workers.tasks.agent_runner import _build_system_prompt

        prompt = _build_system_prompt("TestCorp", [])
        assert "DOT/FMCSA" in prompt
        assert "CDL" in prompt
        assert "trucking" in prompt

    def test_includes_read_only_rule(self):
        from src.workers.tasks.agent_runner import _build_system_prompt

        prompt = _build_system_prompt("TestCorp", [])
        assert "READ-ONLY" in prompt

    def test_includes_urgency_labels(self):
        from src.workers.tasks.agent_runner import _build_system_prompt

        prompt = _build_system_prompt("TestCorp", [])
        assert "CRITICAL" in prompt
        assert "WARNING" in prompt
        assert "INFO" in prompt

    def test_categorizes_known_tools(self):
        """When tool_names reference registered tools, they appear categorized."""
        from fleetmule_core.services.agents.cron_agent.tool_registry import (
            TOOL_REGISTRY,
        )

        from src.workers.tasks.agent_runner import _build_system_prompt

        # Use all registered tool names so the prompt includes them
        known_names = list(TOOL_REGISTRY.keys())
        if not known_names:
            # No tools registered in test env — skip category check
            return

        prompt = _build_system_prompt("TestCorp", known_names)
        # At least one tool name should appear in the prompt
        assert any(name in prompt for name in known_names)

    def test_unknown_tool_names_are_silently_skipped(self):
        from src.workers.tasks.agent_runner import _build_system_prompt

        # Non-existent tool names should not crash
        prompt = _build_system_prompt("TestCorp", ["nonexistent_tool_abc"])
        assert "nonexistent_tool_abc" not in prompt

    def test_empty_tool_list_produces_valid_prompt(self):
        from src.workers.tasks.agent_runner import _build_system_prompt

        prompt = _build_system_prompt("TestCorp", [])
        assert "AVAILABLE TOOLS" in prompt
        assert len(prompt) > 100  # Should still be substantial


# ---------------------------------------------------------------------------
# TestCronAgentCeleryMetadata
# ---------------------------------------------------------------------------


class TestCronAgentCeleryMetadata:
    def test_execute_cron_agent_has_no_autoretry_for_generic_exception(self):
        """execute_cron_agent must NOT autoretry on generic exceptions.

        A retry with the same run_id hits the idempotency guard (status=running)
        and silently skips, leaving the run stuck forever.  Failures are written
        to the run record; the scheduler creates a fresh run on the next poll.
        """
        from src.workers.tasks.agent_runner import execute_cron_agent

        dont_retry = getattr(execute_cron_agent, "dont_autoretry_for", ())
        assert Exception in dont_retry

    def test_execute_cron_agent_max_retries_0(self):
        """max_retries must be 0 — retries are deliberately disabled."""
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert getattr(execute_cron_agent, "max_retries", None) == 0

    def test_execute_cron_agent_acks_late(self):
        """acks_late=True so the message is not acked until the task completes."""
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert getattr(execute_cron_agent, "acks_late", False) is True

    def test_execute_cron_agent_reject_on_worker_lost(self):
        """reject_on_worker_lost=True so SIGKILL'd tasks are requeued by the broker."""
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert getattr(execute_cron_agent, "reject_on_worker_lost", False) is True

    def test_execute_cron_agent_soft_time_limit(self):
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert getattr(execute_cron_agent, "soft_time_limit", None) == 240

    def test_execute_cron_agent_time_limit(self):
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert getattr(execute_cron_agent, "time_limit", None) == 300

    def test_entry_point_delegates_to_run_async(self):
        def _close_coro(coro):
            coro.close()

        with patch(
            "src.workers.tasks.agent_runner.run_async",
            side_effect=_close_coro,
        ) as mock_run_async:
            from src.workers.tasks.agent_runner import execute_cron_agent

            execute_cron_agent(task_id=1, run_id=100)

        mock_run_async.assert_called_once()


# ---------------------------------------------------------------------------
# TestGeminiRetryConstants
# ---------------------------------------------------------------------------


class TestGeminiRetryConstants:
    def test_max_retries_is_3(self):
        from src.workers.tasks.agent_runner import _GEMINI_MAX_RETRIES

        assert _GEMINI_MAX_RETRIES == 3

    def test_backoff_base_is_3_seconds(self):
        from src.workers.tasks.agent_runner import _GEMINI_BACKOFF_BASE

        assert _GEMINI_BACKOFF_BASE == 3.0
