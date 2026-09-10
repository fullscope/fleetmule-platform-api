"""
Coverage gap tests for settings and schema modules.

Targets:
- src/settings/settings.py  line 45  (prod env path in get_settings)
- src/settings/infra.py     RDBSettings MySQL pool options
- src/settings/infra.py     PROXY_TRUSTED_HOSTS blank rejection
- src/settings/infra.py     AGENT_QUEUE_NAME blank / padded rejection
- src/schemas/client.py     lines 100-111 (HiringPipelineSettings.validate_steps)
- src/schemas/esign.py      lines 341-349 (EsignSignatureCreate.validate_signature_data)

The infra.py entries name symbols rather than lines: adding AGENT_QUEUE_NAME
shifted the two below it, and a line number that moves whenever the file grows
points somewhere else by the time anyone reads it.
"""

import os

import pytest
from fleetmule_core.schemas.pipeline import HiringPipelineStepConfig
from pydantic import ValidationError

from src.schemas.client import HiringPipelineSettings
from src.schemas.esign import EsignSignatureCreate
from src.settings.infra import InfraSettings, RDBSettings
from src.settings.settings import Settings, get_settings

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_esign(**kwargs):
    """Build a minimal valid EsignSignatureCreate, overriding any field."""
    defaults = {
        "signer_name": "Jane Driver",
        "signature_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVQI12NgAAIABQ==",
        "user_agent": "Mozilla/5.0",
    }
    defaults.update(kwargs)
    return EsignSignatureCreate(**defaults)


def _valid_step(step_id: str, position: int) -> HiringPipelineStepConfig:
    return HiringPipelineStepConfig(id=step_id, position=position)


# ---------------------------------------------------------------------------
# settings/settings.py — line 45: prod env forces safe defaults
# ---------------------------------------------------------------------------


class TestGetSettingsProdPath:
    """get_settings(env='prod') must override DEBUG/LOG_LEVEL/ENABLE_DOCS."""

    def test_prod_env_disables_debug(self, monkeypatch):
        """DEBUG must be False when env='prod'."""
        monkeypatch.setenv("APP_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
        monkeypatch.setenv("APP_SECRET_KEY", "test-secret-key-32-bytes-minimum-x")
        get_settings.cache_clear()
        try:
            s = get_settings(env="prod")
            assert s.DEBUG is False
        finally:
            get_settings.cache_clear()

    def test_prod_env_sets_log_level_info(self, monkeypatch):
        """LOG_LEVEL must be 'INFO' when env='prod'."""
        monkeypatch.setenv("APP_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
        monkeypatch.setenv("APP_SECRET_KEY", "test-secret-key-32-bytes-minimum-x")
        get_settings.cache_clear()
        try:
            s = get_settings(env="prod")
            assert s.LOG_LEVEL == "INFO"
        finally:
            get_settings.cache_clear()

    def test_prod_env_sets_env_to_prod(self, monkeypatch):
        """ENV must be 'prod' when env='prod'."""
        monkeypatch.setenv("APP_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
        monkeypatch.setenv("APP_SECRET_KEY", "test-secret-key-32-bytes-minimum-x")
        get_settings.cache_clear()
        try:
            s = get_settings(env="prod")
            assert s.ENV == "prod"
        finally:
            get_settings.cache_clear()

    def test_prod_env_disables_docs(self, monkeypatch):
        """ENABLE_DOCS must be False when env='prod'."""
        monkeypatch.setenv("APP_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
        monkeypatch.setenv("APP_SECRET_KEY", "test-secret-key-32-bytes-minimum-x")
        get_settings.cache_clear()
        try:
            s = get_settings(env="prod")
            assert s.ENABLE_DOCS is False
        finally:
            get_settings.cache_clear()

    def test_prod_env_returns_settings_instance(self, monkeypatch):
        """get_settings(env='prod') must return a Settings instance."""
        monkeypatch.setenv("APP_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
        monkeypatch.setenv("APP_SECRET_KEY", "test-secret-key-32-bytes-minimum-x")
        get_settings.cache_clear()
        try:
            s = get_settings(env="prod")
            assert isinstance(s, Settings)
        finally:
            get_settings.cache_clear()

    def test_prod_env_cached(self, monkeypatch):
        """Repeated calls with env='prod' must return the same cached instance."""
        monkeypatch.setenv("APP_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
        monkeypatch.setenv("APP_SECRET_KEY", "test-secret-key-32-bytes-minimum-x")
        get_settings.cache_clear()
        try:
            s1 = get_settings(env="prod")
            s2 = get_settings(env="prod")
            assert s1 is s2
        finally:
            get_settings.cache_clear()


# ---------------------------------------------------------------------------
# settings/infra.py — line 28: MySQL pool options
# ---------------------------------------------------------------------------


class TestRDBSettingsMysqlPoolOptions:
    """RDBSettings must set MySQL pool options when DATABASE_URL contains 'mysql'."""

    def test_mysql_url_sets_pool_recycle(self):
        """pool_recycle must be set for mysql URLs."""
        s = RDBSettings(DATABASE_URL="mysql+aiomysql://user:pass@localhost/db")
        assert s.DB_ENGINE_OPTIONS.get("pool_recycle") == 3600

    def test_mysql_url_sets_pool_size(self):
        """pool_size must be set for mysql URLs."""
        s = RDBSettings(DATABASE_URL="mysql+aiomysql://user:pass@localhost/db")
        assert s.DB_ENGINE_OPTIONS.get("pool_size") == 10

    def test_mysql_url_sets_max_overflow(self):
        """max_overflow must be set for mysql URLs."""
        s = RDBSettings(DATABASE_URL="mysql+aiomysql://user:pass@localhost/db")
        assert s.DB_ENGINE_OPTIONS.get("max_overflow") == 5

    def test_mysql_url_sets_pool_pre_ping(self):
        """pool_pre_ping must be True for mysql URLs."""
        s = RDBSettings(DATABASE_URL="mysql+aiomysql://user:pass@localhost/db")
        assert s.DB_ENGINE_OPTIONS.get("pool_pre_ping") is True

    def test_mysql_url_sets_future_true(self):
        """future must be True for mysql URLs (always set)."""
        s = RDBSettings(DATABASE_URL="mysql+aiomysql://user:pass@localhost/db")
        assert s.DB_ENGINE_OPTIONS.get("future") is True

    def test_mysql_url_does_not_set_check_same_thread(self):
        """connect_args must NOT be set for mysql URLs (sqlite-only option)."""
        s = RDBSettings(DATABASE_URL="mysql+aiomysql://user:pass@localhost/db")
        assert "connect_args" not in s.DB_ENGINE_OPTIONS


# ---------------------------------------------------------------------------
# settings/infra.py — line 98: PROXY_TRUSTED_HOSTS blank rejection
# ---------------------------------------------------------------------------


class TestInfraSettingsProxyTrustedHostsValidator:
    """PROXY_TRUSTED_HOSTS blank strings must be rejected."""

    def test_empty_string_raises_validation_error(self):
        """Empty PROXY_TRUSTED_HOSTS must raise ValidationError."""
        with pytest.raises(
            ValidationError, match="PROXY_TRUSTED_HOSTS must not be blank"
        ):
            InfraSettings(PROXY_TRUSTED_HOSTS="")

    def test_whitespace_only_raises_validation_error(self):
        """Whitespace-only PROXY_TRUSTED_HOSTS must raise ValidationError."""
        with pytest.raises(
            ValidationError, match="PROXY_TRUSTED_HOSTS must not be blank"
        ):
            InfraSettings(PROXY_TRUSTED_HOSTS="   ")

    def test_tab_only_raises_validation_error(self):
        """Tab-only PROXY_TRUSTED_HOSTS must raise ValidationError."""
        with pytest.raises(
            ValidationError, match="PROXY_TRUSTED_HOSTS must not be blank"
        ):
            InfraSettings(PROXY_TRUSTED_HOSTS="\t")

    def test_wildcard_is_accepted(self):
        """'*' (default) must be accepted."""
        s = InfraSettings(PROXY_TRUSTED_HOSTS="*")
        assert s.PROXY_TRUSTED_HOSTS == "*"

    def test_specific_ip_is_accepted(self):
        """Specific IP address must be accepted."""
        s = InfraSettings(PROXY_TRUSTED_HOSTS="10.0.0.1")
        assert s.PROXY_TRUSTED_HOSTS == "10.0.0.1"

    def test_cidr_range_is_accepted(self):
        """CIDR range must be accepted."""
        s = InfraSettings(PROXY_TRUSTED_HOSTS="10.0.0.0/8,172.16.0.0/12")
        assert s.PROXY_TRUSTED_HOSTS == "10.0.0.0/8,172.16.0.0/12"


# ---------------------------------------------------------------------------
# schemas/client.py — lines 100-111: HiringPipelineSettings.validate_steps
# ---------------------------------------------------------------------------


class TestHiringPipelineSettingsValidateSteps:
    """validate_steps covers unknown IDs, duplicates, and None pass-through."""

    def test_none_steps_accepted(self):
        """steps=None must be returned as-is (no validation error)."""
        s = HiringPipelineSettings(steps=None)
        assert s.steps is None

    def test_valid_single_step(self):
        """A list with one valid step must be accepted."""
        step = _valid_step("mvr", 1)
        s = HiringPipelineSettings(steps=[step])
        assert len(s.steps) == 1

    def test_valid_multiple_steps(self):
        """Multiple steps with distinct IDs and positions must be accepted."""
        steps = [
            _valid_step("mvr", 1),
            _valid_step("background", 2),
            _valid_step("drug_test", 3),
        ]
        s = HiringPipelineSettings(steps=steps)
        assert len(s.steps) == 3

    def test_unknown_step_id_raises(self):
        """An unknown step ID must raise ValidationError."""
        step = _valid_step("unknown_step_xyz", 1)
        with pytest.raises(ValidationError, match="Unknown pipeline step ID"):
            HiringPipelineSettings(steps=[step])

    def test_duplicate_step_ids_raises(self):
        """Duplicate step IDs must raise ValidationError."""
        steps = [
            _valid_step("mvr", 1),
            _valid_step("mvr", 2),
        ]
        with pytest.raises(
            ValidationError, match="Duplicate step IDs in pipeline config"
        ):
            HiringPipelineSettings(steps=steps)

    def test_duplicate_positions_raises(self):
        """Duplicate positions must raise ValidationError."""
        steps = [
            _valid_step("mvr", 1),
            _valid_step("background", 1),
        ]
        with pytest.raises(
            ValidationError, match="Duplicate step positions in pipeline config"
        ):
            HiringPipelineSettings(steps=steps)

    def test_all_valid_step_ids_accepted(self):
        """Every value in VALID_STEP_IDS must be accepted individually."""
        from fleetmule_core.schemas.pipeline import VALID_STEP_IDS

        for position, step_id in enumerate(sorted(VALID_STEP_IDS), start=1):
            step = _valid_step(step_id, position)
            s = HiringPipelineSettings(steps=[step])
            assert s.steps[0].id == step_id


# ---------------------------------------------------------------------------
# schemas/esign.py — lines 341-349: EsignSignatureCreate.validate_signature_data
# ---------------------------------------------------------------------------


class TestEsignSignatureCreateValidateSignatureData:
    """validate_signature_data covers the size cap and prefix check."""

    def test_valid_signature_data_accepted(self):
        """A well-formed data URI must be accepted."""
        sig = _make_esign()
        assert sig.signature_data.startswith("data:image/")

    def test_signature_data_exceeds_max_length_raises(self):
        """signature_data > 500 000 chars must raise ValidationError."""
        oversized = "data:image/png;base64," + "A" * 500_000
        with pytest.raises(ValidationError, match="exceeds maximum allowed size"):
            _make_esign(signature_data=oversized)

    def test_signature_data_wrong_prefix_raises(self):
        """signature_data not starting with 'data:image/' must raise ValidationError."""
        with pytest.raises(ValidationError, match="must be a valid image data URI"):
            _make_esign(signature_data="data:application/pdf;base64,AAAA")

    def test_signature_data_empty_raises(self):
        """Empty signature_data must raise ValidationError (wrong prefix)."""
        with pytest.raises(ValidationError, match="must be a valid image data URI"):
            _make_esign(signature_data="")

    def test_signature_data_at_max_length_accepted(self):
        """signature_data exactly at the limit (500 000 chars) must be accepted."""
        # Build a valid data URI that is exactly _SIGNATURE_DATA_MAX_LENGTH chars
        prefix = "data:image/png;base64,"
        payload = "A" * (500_000 - len(prefix))
        sig = _make_esign(signature_data=prefix + payload)
        assert sig.signature_data.startswith("data:image/")

    def test_signature_data_one_over_max_length_raises(self):
        """signature_data one char over the limit must raise ValidationError."""
        prefix = "data:image/png;base64,"
        payload = "A" * (500_000 - len(prefix) + 1)
        with pytest.raises(ValidationError, match="exceeds maximum allowed size"):
            _make_esign(signature_data=prefix + payload)


# ---------------------------------------------------------------------------
# settings/infra.py — AGENT_QUEUE_NAME must be a usable routing target
# ---------------------------------------------------------------------------


class TestInfraSettingsAgentQueueNameValidator:
    """A blank or padded agent queue name loses every agent task silently.

    The value is used verbatim as a Celery routing target, so "agents " routes
    to a queue nothing is subscribed to. Celery accepts the task, no worker ever
    takes it, and nothing raises — the one failure this setting exists to stop.
    """

    def test_blank_is_rejected(self):
        with pytest.raises(ValidationError, match="AGENT_QUEUE_NAME must not be blank"):
            InfraSettings(AGENT_QUEUE_NAME="   ")

    def test_empty_is_rejected(self):
        with pytest.raises(ValidationError, match="AGENT_QUEUE_NAME must not be blank"):
            InfraSettings(AGENT_QUEUE_NAME="")

    def test_surrounding_whitespace_is_stripped(self):
        """A trailing space in an env var must not mint a second queue."""
        assert InfraSettings(AGENT_QUEUE_NAME="  agents\t").AGENT_QUEUE_NAME == "agents"

    def test_an_ordinary_name_is_untouched(self):
        assert InfraSettings(AGENT_QUEUE_NAME="agents").AGENT_QUEUE_NAME == "agents"
