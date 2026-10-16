"""Unit tests for configure_agents() in src/agents_setup.py.

Verifies that the APP_AGENTS_CONFIG JSON env var and individual API key
fallbacks are forwarded correctly to AgentsConfig when the agents package
is configured at startup.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import structlog
from pydantic import SecretStr
from structlog.testing import capture_logs

# ── Helpers ──────────────────────────────────────────────────────────────────


def _maybe_secret(val: str | None) -> SecretStr | None:
    """Wrap a plain string in SecretStr, matching production settings type."""
    return SecretStr(val) if val is not None else None


def _build_settings_stub(
    *,
    agents_config: dict | None = None,
    google_api_key: str | None = "test-google-key",
    openai_api_key: str | None = None,
    anthropic_api_key: str | None = None,
    deepseek_api_key: str | None = None,
    redis_url: str | None = "redis://localhost:6379/0",
    api_base_url: str = "",
    env: str = "dev",
    logfire_enabled: bool = False,
    logfire_token: str | None = None,
    logfire_include_content: bool = True,
    managed_enabled: bool = False,
    variables_api_key: str | None = None,
    managed_label: str | None = None,
    explicit_enabled: bool = False,
) -> MagicMock:
    """Return a minimal settings stub for _configure_agents()."""
    s = MagicMock()
    s.CHAT_ENABLED = True
    s.BOT_API_KEY = SecretStr("x" * 32)
    s.ENV = env
    s.API_PORT = 8000
    s.API_BASE_URL = api_base_url
    s.REDIS_URL = redis_url
    s.FRONTEND_BASE_URL = "https://app.fleetmule.com"
    s.AGENTS_CONFIG = agents_config
    s.GOOGLE_API_KEY = _maybe_secret(google_api_key)
    s.OPENAI_API_KEY = _maybe_secret(openai_api_key)
    s.ANTHROPIC_API_KEY = _maybe_secret(anthropic_api_key)
    s.DEEPSEEK_API_KEY = _maybe_secret(deepseek_api_key)
    s.CHAT_PER_MODEL_RETRIES = 3
    s.CHAT_RETRY_BACKOFF_MS = 200.0
    s.LOGFIRE_ENABLED = logfire_enabled
    s.LOGFIRE_TOKEN = _maybe_secret(logfire_token)
    s.LOGFIRE_INCLUDE_CONTENT = logfire_include_content
    s.MANAGED_VARIABLES_ENABLED = managed_enabled
    s.LOGFIRE_VARIABLES_API_KEY = _maybe_secret(variables_api_key)
    s.MANAGED_VARIABLES_LABEL = managed_label
    s.model_fields_set = {"MANAGED_VARIABLES_ENABLED"} if explicit_enabled else set()
    return s


_MANAGED = (
    "managed_variables_enabled",
    "logfire_variables_api_key",
    "managed_variables_label",
)


def _run_configure(
    settings_stub: MagicMock, model_fields: set[str] | None = None
) -> dict | None:
    """Run configure_agents() and return the kwargs passed to AgentsConfig.

    Returns None if AgentsConfig was never constructed (e.g. early exit).
    ``model_fields`` stands in for the pinned AgentsConfig's declared fields;
    None leaves the stub without any (no field-existence guard applies).
    """
    captured_kwargs: list[dict] = []

    class CapturingConfig:
        def __init__(self, **kwargs):
            captured_kwargs.append(kwargs)

    fake_config_cls = MagicMock(side_effect=CapturingConfig)
    if model_fields is None:
        del fake_config_cls.model_fields
    else:
        fake_config_cls.model_fields = model_fields
    fake_configure = MagicMock()

    fake_agents_module = MagicMock()
    fake_agents_module.AgentsConfig = fake_config_cls
    fake_agents_module.configure = fake_configure

    original = sys.modules.get("fleetmule_agents")
    sys.modules["fleetmule_agents"] = fake_agents_module

    try:
        with patch("src.agents_setup.get_settings", return_value=settings_stub):
            import src.agents_setup as agents_setup

            agents_setup._agents_configured = False
            agents_setup.configure_agents()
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

    def test_api_base_url_prefers_settings_over_localhost(self):
        """APP_API_BASE_URL wins over the loopback default when set.

        The Celery worker container has no local API listener, so the
        externally-reachable base URL must be used for the agents' REST tools.
        """
        s = _build_settings_stub(
            agents_config={"google_api_key": "test"},
            api_base_url="https://api-sharp-elion.fleetmule.com",
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["api_base_url"] == "https://api-sharp-elion.fleetmule.com"

    def test_json_api_base_url_wins_over_settings(self):
        """Explicit api_base_url in APP_AGENTS_CONFIG overrides everything."""
        s = _build_settings_stub(
            agents_config={
                "google_api_key": "test",
                "api_base_url": "https://custom:9000",
            },
            api_base_url="https://api-sharp-elion.fleetmule.com",
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["api_base_url"] == "https://custom:9000"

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


# ── Tests: Logfire observability settings ────────────────────────────────────


class TestConfigureAgentsLogfire:
    """configure_agents() forwards APP_LOGFIRE_* settings to AgentsConfig."""

    def test_defaults_keep_tracing_off(self):
        kwargs = _run_configure(_build_settings_stub())
        assert kwargs is not None
        assert kwargs["logfire_enabled"] is False
        assert kwargs["logfire_token"] is None
        assert kwargs["logfire_service_name"] == "fm-api"
        assert kwargs["logfire_environment"] == "dev"
        assert kwargs["logfire_include_content"] is True

    def test_request_path_is_exempt_from_scrubbing(self):
        """ENG-1034: the access log's path, already credential-redacted, must
        not arrive as "[Scrubbed due to 'auth']"."""
        kwargs = _run_configure(_build_settings_stub())
        assert kwargs is not None
        assert tuple(kwargs["logfire_unscrubbed_attributes"]) == ("path",)

    def test_pinned_agents_config_accepts_the_exemption(self):
        """A fleetmule-agents release without the field must still boot."""
        from fleetmule_agents.core.config import AgentsConfig

        AgentsConfig(google_api_key="test", logfire_unscrubbed_attributes=("path",))

    def test_enabled_with_token_forwarded(self):
        s = _build_settings_stub(
            logfire_enabled=True, logfire_token="lf-token", env="prod"
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["logfire_enabled"] is True
        assert kwargs["logfire_token"] == "lf-token"
        assert kwargs["logfire_environment"] == "prod"

    def test_empty_token_becomes_none(self):
        kwargs = _run_configure(_build_settings_stub(logfire_token=""))
        assert kwargs is not None
        assert kwargs["logfire_token"] is None

    def test_json_keys_take_precedence(self):
        s = _build_settings_stub(
            agents_config={
                "google_api_key": "test",
                "logfire_enabled": True,
                "logfire_service_name": "custom-name",
            },
        )
        kwargs = _run_configure(s)
        assert kwargs is not None
        assert kwargs["logfire_enabled"] is True
        assert kwargs["logfire_service_name"] == "custom-name"


# ── Tests: Logfire managed variables (MV-01) ─────────────────────────────────


class TestManagedVariables:
    """APP_MANAGED_VARIABLES_* map onto AgentsConfig only when set."""

    def test_disabled_passes_nothing(self):
        kwargs = _run_configure(_build_settings_stub(), set(_MANAGED))
        assert kwargs is not None
        assert not any(name in kwargs for name in _MANAGED)

    def test_enabled_with_key_and_label_forwarded(self):
        s = _build_settings_stub(
            managed_enabled=True,
            variables_api_key="lf-vars-key",
            managed_label="production",
        )
        kwargs = _run_configure(s, set(_MANAGED))
        assert kwargs is not None
        assert kwargs["managed_variables_enabled"] is True
        assert kwargs["logfire_variables_api_key"] == "lf-vars-key"
        assert kwargs["managed_variables_label"] == "production"

    def test_blank_key_and_label_not_forwarded(self):
        s = _build_settings_stub(
            managed_enabled=True, variables_api_key="  ", managed_label=" "
        )
        kwargs = _run_configure(s, set(_MANAGED))
        assert kwargs is not None
        assert kwargs["managed_variables_enabled"] is True
        assert "logfire_variables_api_key" not in kwargs
        assert "managed_variables_label" not in kwargs

    def test_dedicated_settings_win_over_json(self):
        s = _build_settings_stub(
            agents_config={
                "google_api_key": "test",
                "managed_variables_label": "staging",
                "managed_variables_enabled": False,
            },
            managed_enabled=True,
            managed_label="production",
        )
        kwargs = _run_configure(s, set(_MANAGED))
        assert kwargs is not None
        assert kwargs["managed_variables_enabled"] is True
        assert kwargs["managed_variables_label"] == "production"

    def test_json_values_pass_through_when_settings_unset(self):
        s = _build_settings_stub(
            agents_config={
                "google_api_key": "test",
                "managed_variables_enabled": True,
                "managed_variables_label": "production",
            },
        )
        kwargs = _run_configure(s, set(_MANAGED))
        assert kwargs is not None
        assert kwargs["managed_variables_enabled"] is True
        assert kwargs["managed_variables_label"] == "production"

    def test_explicit_false_setting_beats_json_true(self):
        s = _build_settings_stub(
            agents_config={"google_api_key": "test", "managed_variables_enabled": True},
            managed_enabled=False,
            explicit_enabled=True,
        )
        kwargs = _run_configure(s, set(_MANAGED))
        assert kwargs is not None
        assert "managed_variables_enabled" not in kwargs

    def test_unset_setting_leaves_json_true_alone(self):
        s = _build_settings_stub(
            agents_config={"google_api_key": "test", "managed_variables_enabled": True},
        )
        kwargs = _run_configure(s, set(_MANAGED))
        assert kwargs is not None
        assert kwargs["managed_variables_enabled"] is True

    def test_pin_without_fields_drops_them_and_warns_once(self):
        import src.telemetry as telemetry

        telemetry._managed_pin_warned = False
        s = _build_settings_stub(managed_enabled=True, variables_api_key="lf-secret")
        # A fresh logger: setup_logging caches each logger on first use, so the
        # module's own one, used by an earlier test, never reaches capture_logs.
        with (
            capture_logs() as logs,
            patch.object(telemetry, "logger", structlog.get_logger(telemetry.__name__)),
        ):
            first = _run_configure(s, {"google_api_key"})
            second = _run_configure(s, {"google_api_key"})
        for kwargs in (first, second):
            assert kwargs is not None
            assert not any(name in kwargs for name in _MANAGED)
        warnings = [
            e for e in logs if e["event"] == "managed_variables_unsupported_by_pin"
        ]
        assert len(warnings) == 1
        assert "lf-secret" not in repr(logs)

    def test_key_is_never_logged(self):
        s = _build_settings_stub(managed_enabled=True, variables_api_key="lf-secret")
        with capture_logs() as logs:
            kwargs = _run_configure(s, set(_MANAGED))
        assert kwargs is not None
        assert kwargs["logfire_variables_api_key"] == "lf-secret"
        assert "lf-secret" not in repr(logs)
        assert any(e["event"] == "agents_configured" for e in logs)


class TestBootstrapMatchesConfigure:
    """init_telemetry and configure_agents hand Logfire the same fields.

    The agents observability fingerprint covers ``logfire_*`` plus the managed
    variable flag and key; if the bootstrap config differed, the later
    ``configure()`` in an agent task would reconfigure Logfire.
    """

    _KEYS = (
        "logfire_enabled",
        "logfire_token",
        "logfire_service_name",
        "logfire_environment",
        "logfire_include_content",
        *_MANAGED,
    )

    def _bootstrap_kwargs(self, stub, monkeypatch) -> dict:
        import fleetmule_agents.core.config as agents_config_module
        import fleetmule_agents.core.observability as observability

        import src.telemetry as telemetry

        seen: dict = {}

        class FakeConfig:
            model_fields = set(_MANAGED)

            def __init__(self, **kwargs):
                seen.update(kwargs)

        monkeypatch.setattr(agents_config_module, "AgentsConfig", FakeConfig)
        monkeypatch.setattr(observability, "configure_observability", lambda c: None)
        monkeypatch.setattr(telemetry, "_instrument_celery", lambda: True)
        monkeypatch.setattr("src.settings.get_settings", lambda: stub)
        telemetry._reset_for_tests()
        assert telemetry.init_telemetry("fm-api") is True
        telemetry._reset_for_tests()
        return seen

    def _assert_equal(self, stub, monkeypatch):
        boot = self._bootstrap_kwargs(stub, monkeypatch)
        cfg = _run_configure(stub, set(_MANAGED))
        assert cfg is not None
        pick = lambda d: {k: d.get(k) for k in self._KEYS}  # noqa: E731
        assert pick(boot) == pick(cfg)

    def test_flag_on_matches(self, monkeypatch):
        stub = _build_settings_stub(
            logfire_enabled=True,
            logfire_token="tok",
            managed_enabled=True,
            variables_api_key="lf-vars-key",
            managed_label="production",
        )
        self._assert_equal(stub, monkeypatch)
        boot = self._bootstrap_kwargs(stub, monkeypatch)
        assert boot["managed_variables_enabled"] is True

    def test_flag_off_matches(self, monkeypatch):
        stub = _build_settings_stub(logfire_enabled=True, logfire_token="tok")
        self._assert_equal(stub, monkeypatch)

    def test_json_only_flag_matches(self, monkeypatch):
        stub = _build_settings_stub(
            logfire_enabled=True,
            agents_config={
                "google_api_key": "k",
                "managed_variables_enabled": True,
                "logfire_variables_api_key": "json-key",
            },
        )
        self._assert_equal(stub, monkeypatch)
        boot = self._bootstrap_kwargs(stub, monkeypatch)
        assert boot["managed_variables_enabled"] is True
        assert boot["logfire_variables_api_key"] == "json-key"


# ── Tests: same-leg retries belong to the agents package (CS-17) ─────────────


class TestLegRetries:
    """CHAT_PER_MODEL_RETRIES counts attempts; the agents config counts retries."""

    def test_the_chat_retry_settings_reach_the_agents_config(self):
        kwargs = _run_configure(_build_settings_stub())
        assert kwargs is not None
        assert kwargs["model_leg_retries"] == 2
        assert kwargs["model_lone_leg_retries"] == 2
        assert kwargs["model_leg_retry_backoff_seconds"] == 0.2

    def test_the_json_config_wins(self):
        kwargs = _run_configure(
            _build_settings_stub(
                agents_config={
                    "google_api_key": "json-key",
                    "model_leg_retries": 0,
                    "model_leg_retry_backoff_seconds": 1.5,
                }
            )
        )
        assert kwargs is not None
        assert kwargs["model_leg_retries"] == 0
        assert kwargs["model_leg_retry_backoff_seconds"] == 1.5
        assert kwargs["model_lone_leg_retries"] == 2
