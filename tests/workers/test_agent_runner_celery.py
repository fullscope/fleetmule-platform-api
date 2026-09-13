"""Unit tests for agent_runner.py: prompt prefix builder and Celery metadata.

The _run_agent_with_retry function is tested in tests/unit/test_agent_runner.py.
These tests cover the cron prompt prefix builder and Celery task configuration.
"""

from __future__ import annotations

from unittest.mock import patch

# ---------------------------------------------------------------------------
# TestBuildCronPromptPrefix
# ---------------------------------------------------------------------------


class TestBuildCronPromptPrefix:
    def test_includes_client_name_and_id(self):
        from src.workers.tasks.agent_runner import _build_cron_prompt_prefix

        prefix = _build_cron_prompt_prefix("Acme Trucking", 42)
        assert "Acme Trucking" in prefix
        assert "client_id=42" in prefix

    def test_includes_unattended_and_no_questions_rules(self):
        from src.workers.tasks.agent_runner import _build_cron_prompt_prefix

        prefix = _build_cron_prompt_prefix("TestCorp", 1)
        assert "UNATTENDED" in prefix
        assert "NEVER ask a question" in prefix

    def test_forbids_messaging_tools(self):
        from src.workers.tasks.agent_runner import _build_cron_prompt_prefix

        prefix = _build_cron_prompt_prefix("TestCorp", 1)
        assert "Do NOT use messaging/delivery tools" in prefix

    def test_includes_urgency_conventions(self):
        from src.workers.tasks.agent_runner import _build_cron_prompt_prefix

        prefix = _build_cron_prompt_prefix("TestCorp", 1)
        assert "CRITICAL" in prefix
        assert "WARNING" in prefix
        assert "INFO" in prefix

    def test_ends_with_newline_separator(self):
        """Prefix must end with a blank line before the shared common prompt."""
        from src.workers.tasks.agent_runner import _build_cron_prompt_prefix

        prefix = _build_cron_prompt_prefix("TestCorp", 1)
        assert prefix.endswith("\n\n")


# ---------------------------------------------------------------------------
# TestLooksInteractive
# ---------------------------------------------------------------------------


class TestLooksInteractive:
    def test_a_report_of_a_proposal_waiting_for_approval_is_final(self):
        """The proposal is the report; a question in it does not make it junk."""
        from src.workers.tasks.agent_runner import _looks_interactive

        text = (
            "I asked to order an MVR for Jane Doe. It is waiting for approval "
            "and nothing has been ordered yet. Would you like a reminder?"
        )
        assert _looks_interactive(text) is False

    def test_the_taught_wording_counts_as_a_proposal_report(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        text = (
            "The MVR order for Jane Doe is awaiting approval, so nothing has "
            "been ordered yet. Do you want me to remind the owner?"
        )
        assert _looks_interactive(text) is False

    def test_the_tag_alone_counts_as_a_proposal_report(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        text = "[PENDING_APPROVAL:12] Order an MVR for candidate 5 — shall I wait?"
        assert _looks_interactive(text) is False

    def test_an_empty_answer_is_still_interactive_whatever_it_says(self):
        """The whitelist runs after the length check, not before it."""
        from src.workers.tasks.agent_runner import _looks_interactive

        assert _looks_interactive("waiting for approval") is True

    def test_empty_string_is_interactive(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        assert _looks_interactive("") is True

    def test_very_short_output_is_interactive(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        assert _looks_interactive("OK") is True

    def test_question_mark_ending_is_interactive(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        text = "Which carrier would you like me to check for CDL expirations"
        assert _looks_interactive(text + "?") is True

    def test_would_you_like_phrase_is_interactive(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        text = (
            "I found several expiring documents. Would you like me to list "
            "them all or just the critical ones for this report?"
        )
        assert _looks_interactive(text) is True

    def test_please_confirm_phrase_is_interactive(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        text = (
            "I am about to archive 5 vehicles that appear unused. Please "
            "confirm before I proceed with this destructive action."
        )
        assert _looks_interactive(text) is True

    def test_delegation_sentinel_is_interactive(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        text = "[SUB_AGENT_NO_CLIENT:hiring] Cannot delegate without a client_id."
        assert _looks_interactive(text) is True

    def test_quota_sentinel_is_interactive(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        text = "[SUB_AGENT_QUOTA:fleet] The Fleet agent hit its usage limit."
        assert _looks_interactive(text) is True

    def test_clean_report_is_not_interactive(self):
        from src.workers.tasks.agent_runner import _looks_interactive

        text = (
            "Driver Status Report for Acme Trucking\n\n"
            "Summary: 12 drivers total, 2 critical issues found.\n\n"
            "🔴 CRITICAL — John Smith (ID 42): CDL expired Jan 10, 2026.\n"
            "🔴 CRITICAL — Jane Doe (ID 17): Medical card expired Jan 5, 2026.\n"
            "⚠️ WARNING — 3 drivers have CDLs expiring within 14 days.\n\n"
            "No further action items at this time."
        )
        assert _looks_interactive(text) is False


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
        """soft_time_limit must be 1500s — Molly orchestrator runs need more
        headroom than the old bespoke-tool-registry agent."""
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert getattr(execute_cron_agent, "soft_time_limit", None) == 1500

    def test_execute_cron_agent_time_limit(self):
        """time_limit must be 1800s (must exceed _ZOMBIE_THRESHOLD_SECONDS's
        source task's own hard limit expectations)."""
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert getattr(execute_cron_agent, "time_limit", None) == 1800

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
# TestZombieThresholdSharedWithAutomationRunner
# ---------------------------------------------------------------------------


class TestZombieThresholdSharedWithAutomationRunner:
    def test_agent_runner_imports_shared_zombie_threshold(self):
        """agent_runner must use automation_runner's shared zombie threshold,
        not a local constant — it must exceed the 1800s hard time limit."""
        from src.workers.tasks.agent_runner import _ZOMBIE_THRESHOLD_SECONDS
        from src.workers.tasks.automation_runner import (
            _ZOMBIE_THRESHOLD_SECONDS as shared_threshold,
        )

        assert _ZOMBIE_THRESHOLD_SECONDS is shared_threshold
        assert _ZOMBIE_THRESHOLD_SECONDS > 1800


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
