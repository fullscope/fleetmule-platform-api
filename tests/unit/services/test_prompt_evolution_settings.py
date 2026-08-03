"""Settings-level tests for the prompt-evolution config.

The private key is the one setting whose *format* can silently break the
whole pass: a PEM whose newlines survive as two literal characters fails
only at JWT-signing time, deep inside a stage whose errors are caught and
logged. These tests pin the normalisation that prevents that.
"""

from __future__ import annotations

import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from src.settings.third_party import PromptEvolutionConfig


@pytest.fixture(scope="module")
def pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()


def _can_sign(key_text: str) -> bool:
    payload = {"iat": int(time.time()), "exp": int(time.time()) + 300, "iss": "x"}
    jwt.encode(payload, key_text, algorithm="RS256")
    return True


class TestPrivateKeyNormalisation:
    def test_real_newlines_sign(self, pem: str):
        config = PromptEvolutionConfig(github_private_key=pem)
        assert _can_sign(config.github_private_key.get_secret_value())

    def test_escaped_newlines_sign(self, pem: str):
        """How the key arrives from an ECS task definition or Secrets Manager."""
        config = PromptEvolutionConfig(github_private_key=pem.replace("\n", "\\n"))
        assert _can_sign(config.github_private_key.get_secret_value())
        assert "\\n" not in config.github_private_key.get_secret_value()

    def test_empty_key_is_left_alone(self):
        config = PromptEvolutionConfig()
        assert config.github_private_key.get_secret_value() == ""


class TestConfiguredGate:
    def test_both_credentials_required(self, pem: str):
        assert not PromptEvolutionConfig().github_configured
        assert not PromptEvolutionConfig(github_client_id="Iv1").github_configured
        assert not PromptEvolutionConfig(github_private_key=pem).github_configured
        assert PromptEvolutionConfig(
            github_client_id="Iv1", github_private_key=pem
        ).github_configured

    def test_only_credentials_are_configurable(self):
        """The window and target repo are constants, not settings.

        Both are coupled to logic that would silently misbehave if turned
        independently — the detection thresholds and the ledger's stall
        rule for the window, the committed file paths and CI guard for the
        repo. Keeping them out of the settings model is what stops an
        operator from reaching for a knob that cannot work.
        """
        assert set(PromptEvolutionConfig.model_fields) == {
            "github_client_id",
            "github_private_key",
            "logfire_read_token",
        }
