"""Unit tests for the Twilio SMS webhook endpoint."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.v1.endpoints import uc_webhook_sms


def _make_mock_settings(twilio_auth_token: str = "") -> MagicMock:
    """Create a mock settings object with the given unifiedchat.twilio.auth_token."""
    mock = MagicMock()
    mock.unifiedchat.twilio.auth_token = SecretStr(twilio_auth_token)
    return mock


# The endpoint delegates to src.utils.twilio_sig.validate_twilio_signature which
# calls get_settings() internally.  We patch the get_settings in the *utility*
# module so the shared function sees our mock.
_SETTINGS_PATCH_TARGET = "src.utils.twilio_sig.get_settings"


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(uc_webhook_sms.router, prefix="/webhooks/sms")
    return TestClient(app)


class TestTwilioSignatureValidation:
    def test_accepts_when_no_auth_token_configured(self, client: TestClient):
        """Dev-mode: empty unifiedchat.twilio.auth_token disables signature verification."""
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(""),
            ),
            patch.object(uc_webhook_sms, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/sms",
                data={
                    "MessageSid": "SMtest",
                    "From": "+15551234567",
                    "To": "+15550000000",
                    "Body": "hi",
                },
            )
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        celery_mock.send_task.assert_called_once()
        task_name, kwargs = (
            celery_mock.send_task.call_args.args[0],
            celery_mock.send_task.call_args.kwargs,
        )
        assert task_name == "src.workers.tasks.uc_sms.process_sms_event"
        payload = kwargs["args"][0]
        assert payload["MessageSid"] == "SMtest"
        assert payload["From"] == "+15551234567"

    def test_rejects_when_signature_missing_and_token_set(self, client: TestClient):
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings("secret"),
            ),
            patch.object(uc_webhook_sms, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/sms",
                data={"MessageSid": "SMtest", "From": "+15551234567", "Body": "hi"},
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    def test_rejects_invalid_signature(self, client: TestClient):
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings("secret"),
            ),
            patch.object(uc_webhook_sms, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/sms",
                data={"MessageSid": "SMtest", "From": "+15551234567", "Body": "hi"},
                headers={"X-Twilio-Signature": "invalid-signature"},
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    def test_accepts_valid_signature(self, client: TestClient):
        """With a valid signature Twilio's RequestValidator must accept the request."""
        from twilio.request_validator import RequestValidator

        token = "secret"
        url = "http://testserver/webhooks/sms"
        form = {
            "MessageSid": "SMtest",
            "From": "+15551234567",
            "To": "+15550000000",
            "Body": "hi",
        }
        signature = RequestValidator(token).compute_signature(url, form)

        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(token),
            ),
            patch.object(uc_webhook_sms, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/sms",
                data=form,
                headers={"X-Twilio-Signature": signature},
            )
        assert resp.status_code == 200
        celery_mock.send_task.assert_called_once()
