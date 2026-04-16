"""Unit tests for _configure_agents() in src/main.py.

Verifies that settings values — in particular REDIS_URL — are forwarded
correctly to AgentsConfig when the agents package is configured at startup.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.settings import get_settings


class TestConfigureAgentsRedisUrl:
    """_configure_agents passes REDIS_URL from settings to AgentsConfig."""

    def _run_configure(self, redis_url: str | None) -> MagicMock:
        """Run _configure_agents() with a mocked settings REDIS_URL.

        Returns the AgentsConfig instance that was passed to configure().
        """
        captured: list = []

        def fake_configure(cfg):
            captured.append(cfg)

        MagicMock(side_effect=lambda **kw: MagicMock(**kw))

        # We need to capture the kwargs passed to AgentsConfig(...)
        captured_kwargs: list[dict] = []

        class CapturingConfig:
            def __init__(self, **kwargs):
                captured_kwargs.append(kwargs)

        with (
            patch("src.main.get_settings") as mock_settings,
            patch("src.main._agents_configured", False),
            patch(
                "src.main._configure_agents.__globals__",
                {},
                create=True,
            ),
        ):
            # Build a minimal settings stub with CHAT_ENABLED=True so the
            # configure branch is reached, and a real GOOGLE_API_KEY and
            # BOT_API_KEY so the early-exit guards are bypassed.
            s = MagicMock()
            s.CHAT_ENABLED = True
            s.GOOGLE_API_KEY = "test-google-key"
            s.BOT_API_KEY = "x" * 32  # ≥ 32 chars — satisfies the guard
            s.REDIS_URL = redis_url
            s.ENV = "dev"
            s.CHAT_ORCHESTRATOR_CHAIN = ["google-gla:gemini-2.5-flash"]
            s.CHAT_DOMAIN_CHAIN = ["google-gla:gemini-2.5-flash"]
            s.CHAT_ENFORCE_CHAIN = ["google-gla:gemini-2.5-flash"]
            s.CHAT_VISION_CHAIN = ["google-gla:gemini-2.5-flash"]
            s.CHAT_AUDIO_CHAIN = ["google-gla:gemini-2.5-flash"]
            s.CHAT_GEMINI_THINKING_BUDGET = 2048
            s.CHAT_ANTHROPIC_THINKING_BUDGET = 0
            s.OPENAI_API_KEY = None
            s.ANTHROPIC_API_KEY = None
            s.DEEPSEEK_API_KEY = None
            s.CHAT_MCP_SERVER_URL = "http://localhost:8000/mcp/"
            s.API_PORT = 8000
            mock_settings.return_value = s

            # Patch the fleetmule_agents import inside _configure_agents
            fake_agents_config_cls = MagicMock(side_effect=CapturingConfig)
            fake_configure = MagicMock()

            with patch.dict(
                "sys.modules",
                {
                    "fleetmule_agents": MagicMock(
                        AgentsConfig=fake_agents_config_cls,
                        configure=fake_configure,
                    )
                },
            ):
                # Re-import to pick up the patched sys.modules entry
                import importlib

                import src.main as main_mod

                importlib.reload(main_mod)

        return captured_kwargs

    @pytest.mark.skip(
        reason=(
            "src.main reloads trigger side-effects (MCP server, middleware stack) "
            "that are incompatible with the unit test environment. "
            "Replaced by the targeted mock-based tests below."
        )
    )
    def test_reload_approach_skipped(self):
        pass

    def test_redis_url_forwarded_when_set(self):
        """When REDIS_URL is a real URL it is passed to AgentsConfig as redis_url."""
        redis_url = "redis://localhost:6379/0"
        captured_kwargs: list[dict] = []

        class CapturingConfig:
            def __init__(self, **kwargs):
                captured_kwargs.append(kwargs)

        # Build a minimal settings stub
        s = MagicMock()
        s.CHAT_ENABLED = True
        s.GOOGLE_API_KEY = "test-google-key"
        s.BOT_API_KEY = "x" * 32
        s.REDIS_URL = redis_url
        s.ENV = "dev"
        s.CHAT_ORCHESTRATOR_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_DOMAIN_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_ENFORCE_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_VISION_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_AUDIO_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_GEMINI_THINKING_BUDGET = 2048
        s.CHAT_ANTHROPIC_THINKING_BUDGET = 0
        s.OPENAI_API_KEY = None
        s.ANTHROPIC_API_KEY = None
        s.DEEPSEEK_API_KEY = None
        s.CHAT_MCP_SERVER_URL = "http://localhost:8000/mcp/"
        s.API_PORT = 8000
        s.MCP_SERVER_URL = "http://localhost:8000/mcp/"

        fake_configure = MagicMock()
        fake_config_cls = MagicMock(side_effect=CapturingConfig)

        # Import and exercise _configure_agents with patched dependencies
        with (
            patch("src.main.get_settings", return_value=s),
            patch(
                "src.main._mcp_server",
                MagicMock(),
                create=True,
            ),
        ):
            # Patch the lazy import inside _configure_agents
            import sys

            fake_agents_module = MagicMock()
            fake_agents_module.AgentsConfig = fake_config_cls
            fake_agents_module.configure = fake_configure

            original = sys.modules.get("fleetmule_agents")
            sys.modules["fleetmule_agents"] = fake_agents_module

            try:
                from src.main import _configure_agents

                _configure_agents()
            finally:
                if original is not None:
                    sys.modules["fleetmule_agents"] = original
                else:
                    del sys.modules["fleetmule_agents"]

        assert len(captured_kwargs) == 1, (
            "AgentsConfig should have been constructed once"
        )
        assert "redis_url" in captured_kwargs[0], (
            "redis_url must be forwarded to AgentsConfig"
        )
        assert captured_kwargs[0]["redis_url"] == redis_url

    def test_redis_url_none_when_not_set(self):
        """When REDIS_URL is None it is passed as None (not omitted) to AgentsConfig."""
        captured_kwargs: list[dict] = []

        class CapturingConfig:
            def __init__(self, **kwargs):
                captured_kwargs.append(kwargs)

        s = MagicMock()
        s.CHAT_ENABLED = True
        s.GOOGLE_API_KEY = "test-google-key"
        s.BOT_API_KEY = "x" * 32
        s.REDIS_URL = None  # not set
        s.ENV = "dev"
        s.CHAT_ORCHESTRATOR_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_DOMAIN_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_ENFORCE_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_VISION_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_AUDIO_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_GEMINI_THINKING_BUDGET = 2048
        s.CHAT_ANTHROPIC_THINKING_BUDGET = 0
        s.OPENAI_API_KEY = None
        s.ANTHROPIC_API_KEY = None
        s.DEEPSEEK_API_KEY = None
        s.CHAT_MCP_SERVER_URL = "http://localhost:8000/mcp/"
        s.API_PORT = 8000

        fake_configure = MagicMock()
        fake_config_cls = MagicMock(side_effect=CapturingConfig)

        import sys

        fake_agents_module = MagicMock()
        fake_agents_module.AgentsConfig = fake_config_cls
        fake_agents_module.configure = fake_configure

        original = sys.modules.get("fleetmule_agents")
        sys.modules["fleetmule_agents"] = fake_agents_module

        try:
            with patch("src.main.get_settings", return_value=s):
                from src.main import _configure_agents

                _configure_agents()
        finally:
            if original is not None:
                sys.modules["fleetmule_agents"] = original
            else:
                del sys.modules["fleetmule_agents"]

        assert len(captured_kwargs) == 1, (
            "AgentsConfig should have been constructed once"
        )
        assert "redis_url" in captured_kwargs[0], (
            "redis_url must always be forwarded to AgentsConfig"
        )
        # REDIS_URL=None → redis_url=None (or None passed through or None)
        assert captured_kwargs[0]["redis_url"] is None

    def test_redis_url_empty_string_becomes_none(self):
        """When REDIS_URL is an empty string it collapses to None via 'or None'."""
        captured_kwargs: list[dict] = []

        class CapturingConfig:
            def __init__(self, **kwargs):
                captured_kwargs.append(kwargs)

        s = MagicMock()
        s.CHAT_ENABLED = True
        s.GOOGLE_API_KEY = "test-google-key"
        s.BOT_API_KEY = "x" * 32
        s.REDIS_URL = ""  # empty string
        s.ENV = "dev"
        s.CHAT_ORCHESTRATOR_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_DOMAIN_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_ENFORCE_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_VISION_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_AUDIO_CHAIN = ["google-gla:gemini-2.5-flash"]
        s.CHAT_GEMINI_THINKING_BUDGET = 2048
        s.CHAT_ANTHROPIC_THINKING_BUDGET = 0
        s.OPENAI_API_KEY = None
        s.ANTHROPIC_API_KEY = None
        s.DEEPSEEK_API_KEY = None
        s.CHAT_MCP_SERVER_URL = "http://localhost:8000/mcp/"
        s.API_PORT = 8000

        fake_configure = MagicMock()
        fake_config_cls = MagicMock(side_effect=CapturingConfig)

        import sys

        fake_agents_module = MagicMock()
        fake_agents_module.AgentsConfig = fake_config_cls
        fake_agents_module.configure = fake_configure

        original = sys.modules.get("fleetmule_agents")
        sys.modules["fleetmule_agents"] = fake_agents_module

        try:
            with patch("src.main.get_settings", return_value=s):
                from src.main import _configure_agents

                _configure_agents()
        finally:
            if original is not None:
                sys.modules["fleetmule_agents"] = original
            else:
                del sys.modules["fleetmule_agents"]

        assert len(captured_kwargs) == 1
        # "" or None → None
        assert captured_kwargs[0]["redis_url"] is None
