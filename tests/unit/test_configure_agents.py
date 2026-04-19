"""Unit tests for _configure_agents() in src/main.py.

Verifies that the APP_AGENTS_CONFIG JSON env var and individual API key
fallbacks are forwarded correctly to AgentsConfig when the agents package
is configured at startup.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

# ── Helpers ──────────────────────────────────────────────────────────────────


def _build_settings_stub(
    *,
    agents_config: dict | None = None,
    google_api_key: str | None = "test-google-key",
    openai_api_key: str | None = None,
    anthropic_api_key: str | None = None,
    deepseek_api_key: str | None = None,
    redis_url: str | None = "redis://localhost:6379/0",
    env: str = "dev",
) -> MagicMock:
    """Return a minimal settings stub for _configure_agents()."""
    s = MagicMock()
    s.CHAT_ENABLED = True
    s.BOT_API_KEY = "x" * 32
    s.ENV = env
    s.API_PORT = 8000
    s.REDIS_URL = redis_url
    s.AGENTS_CONFIG = agents_config
    s.GOOGLE_API_KEY = google_api_key
    s.OPENAI_API_KEY = openai_api_key
    s.ANTHROPIC_API_KEY = anthropic_api_key
    s.DEEPSEEK_API_KEY = deepseek_api_key
    return s


def _run_configure(settings_stub: MagicMock) -> dict | None:
    """Run _configure_agents() and return the kwargs passed to AgentsConfig.

    Returns None if AgentsConfig was never constructed (e.g. early exit).
    """
    captured_kwargs: list[dict] = []

    class CapturingConfig:
        def __init__(self, **kwargs):
            captured_kwargs.append(kwargs)

    fake_config_cls = MagicMock(side_effect=CapturingConfig)
    fake_configure = MagicMock()

    fake_agents_module = MagicMock()
    fake_agents_module.AgentsConfig = fake_config_cls
    fake_agents_module.configure = fake_configure

    original = sys.modules.get("fleetmule_agents")
    sys.modules["fleetmule_agents"] = fake_agents_module

    try:
        with patch("src.main.get_settings", return_value=settings_stub):
            from src.main import _configure_agents

            _configure_agents()
    finally:
        if original is not None:
            sys.modules["fleetmule_agents"] = original
        else:
            del sys.modules["fleetmule_agents"]

    return captured_kwargs[0] if captured_kwargs else None


# ── Tests: APP_AGENTS_CONFIG JSON path ───────────────────────────────────────


class TestAgentsConfigJson:
    """_configure_agents reads APP_AGENTS_CONFIG and forwards to AgentsConfig."""

    def test_json_config_forwarded(self):
        """All JSON fields are forwarded to AgentsConfig."""
        s = _build_settings_stub(
            agents_config={
                "orchestrator_models": ["google-gla:gemini-2.5-flash"],
                "domain_models": ["google-gla:gemini-2.5-flash"],
                "google_api_key": "json-key",
                "gemini_thinking_budget": 4096,
            },
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["orchestrator_models"] == ["google-gla:gemini-2.5-flash"]
        assert kwargs["google_api_key"] == "json-key"
        assert kwargs["gemini_thinking_budget"] == 4096

    def test_api_key_fallback_from_individual_env(self):
        """Individual API key env vars are merged when not in JSON."""
        s = _build_settings_stub(
            agents_config={
                "orchestrator_models": ["google-gla:gemini-2.5-flash"],
            },
            google_api_key="individual-key",
            openai_api_key="openai-individual",
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["google_api_key"] == "individual-key"
        assert kwargs["openai_api_key"] == "openai-individual"

    def test_empty_json_key_falls_back_to_individual_env(self):
        """Empty string in JSON is treated as unset — individual env var wins."""
        s = _build_settings_stub(
            agents_config={
                "google_api_key": "",
                "openai_api_key": "",
            },
            google_api_key="env-google-key",
            openai_api_key="env-openai-key",
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["google_api_key"] == "env-google-key"
        assert kwargs["openai_api_key"] == "env-openai-key"

    def test_json_api_key_takes_precedence(self):
        """API key in JSON wins over individual env var."""
        s = _build_settings_stub(
            agents_config={
                "google_api_key": "json-key",
            },
            google_api_key="individual-key",
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["google_api_key"] == "json-key"

    def test_computed_fields_auto_filled(self):
        """api_base_url, redis_url are auto-filled when not in JSON."""
        s = _build_settings_stub(
            agents_config={"google_api_key": "test"},
            redis_url="redis://host:6379/0",
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["api_base_url"] == "http://localhost:8000"
        assert kwargs["redis_url"] == "redis://host:6379/0"

    def test_json_overrides_computed_fields(self):
        """Explicit values in JSON override computed defaults."""
        s = _build_settings_stub(
            agents_config={
                "google_api_key": "test",
                "api_base_url": "https://custom:9000",
            },
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["api_base_url"] == "https://custom:9000"

    def test_empty_string_api_keys_become_none(self):
        """Empty-string API keys are coerced to None."""
        s = _build_settings_stub(
            agents_config={
                "google_api_key": "test",
                "openai_api_key": "",
                "anthropic_api_key": "",
            },
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["openai_api_key"] is None
        assert kwargs["anthropic_api_key"] is None


# ── Tests: No AGENTS_CONFIG (defaults + individual keys) ─────────────────────


class TestNoAgentsConfig:
    """When APP_AGENTS_CONFIG is not set, AgentsConfig gets defaults + API keys."""

    def test_defaults_with_individual_keys(self):
        """Without AGENTS_CONFIG, API keys are the only non-default fields."""
        s = _build_settings_stub(agents_config=None, google_api_key="test-key")
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["google_api_key"] == "test-key"
        # orchestrator_models not in kwargs — AgentsConfig uses its own defaults
        assert "orchestrator_models" not in kwargs

    def test_missing_google_key_fails(self):
        """When google_api_key is missing everywhere, configure is not called."""
        s = _build_settings_stub(agents_config=None, google_api_key=None)
        kwargs = _run_configure(s)
        assert kwargs is None


# ── Tests: redis_url forwarding (regression) ─────────────────────────────────


class TestConfigureAgentsRedisUrl:
    """_configure_agents passes REDIS_URL from settings to AgentsConfig."""

    def test_redis_url_forwarded_when_set(self):
        """When REDIS_URL is a real URL it is passed as redis_url."""
        s = _build_settings_stub(
            agents_config={"google_api_key": "test"},
            redis_url="redis://localhost:6379/0",
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["redis_url"] == "redis://localhost:6379/0"

    def test_redis_url_none_when_not_set(self):
        """When REDIS_URL is None it is passed as None."""
        s = _build_settings_stub(
            agents_config={"google_api_key": "test"},
            redis_url=None,
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["redis_url"] is None

    def test_redis_url_empty_string_becomes_none(self):
        """When REDIS_URL is an empty string it collapses to None."""
        s = _build_settings_stub(
            agents_config={"google_api_key": "test"},
            redis_url="",
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["redis_url"] is None
