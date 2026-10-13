"""Unit tests for the shared worker-side agent bootstrapping."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.workers.agent_support import (
    WorkerAgentsUnavailable,
    ensure_worker_agents_configured,
)


class TestEnsureWorkerAgentsConfigured:
    def test_noop_when_already_configured(self):
        with (
            patch("src.agents_setup.is_agents_configured", return_value=True),
            patch("src.agents_setup.configure_agents") as configure_agents,
        ):
            ensure_worker_agents_configured()
        configure_agents.assert_not_called()

    def test_configures_on_first_use(self):
        with (
            patch("src.agents_setup.is_agents_configured", return_value=False),
            patch("src.agents_setup.configure_agents", return_value=True) as setup,
        ):
            ensure_worker_agents_configured()
        setup.assert_called_once()

    def test_raises_with_the_settings_to_check(self):
        with (
            patch("src.agents_setup.is_agents_configured", return_value=False),
            patch("src.agents_setup.configure_agents", return_value=False),
            pytest.raises(WorkerAgentsUnavailable, match="APP_CHAT_ENABLED"),
        ):
            ensure_worker_agents_configured()
