"""Unit tests for the Telegram webhook endpoint."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.v1.endpoints import uc_webhook_telegram

_SETTINGS_PATCH_TARGET = "src.api.v1.endpoints.uc_webhook_telegram.get_settings"


def _make_mock_settings(telegram_webhook_secret: str = "") -> MagicMock:
    """Create a mock settings object with TELEGRAM_WEBHOOK_SECRET set."""
    mock = MagicMock()
    mock.TELEGRAM_WEBHOOK_SECRET = (
        SecretStr(telegram_webhook_secret) if telegram_webhook_secret else None
    )
    return mock


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(uc_webhook_telegram.router, prefix="/webhooks/telegram")
    return TestClient(app)


class TestTelegramWebhookSecretValidation:
    def test_accepts_when_no_secret_configured(self, client: TestClient):
        """Empty TELEGRAM_WEBHOOK_SECRET disables header validation."""
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(""),
            ),
            patch.object(uc_webhook_telegram, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/telegram",
                json={"update_id": 1},
            )
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}

    def test_accepts_with_valid_secret_token(self, client: TestClient):
        """Correct X-Telegram-Bot-Api-Secret-Token header passes validation."""
        secret = "my-telegram-secret"
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(secret),
            ),
            patch.object(uc_webhook_telegram, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/telegram",
                json={"update_id": 1},
                headers={"X-Telegram-Bot-Api-Secret-Token": secret},
            )
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}

    def test_rejects_missing_secret_token(self, client: TestClient):
        """When secret is configured and header is absent, respond 403."""
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings("my-telegram-secret"),
            ),
            patch.object(uc_webhook_telegram, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/telegram",
                json={"update_id": 1},
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    def test_rejects_wrong_secret_token(self, client: TestClient):
        """When secret is configured and header value is wrong, respond 403."""
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings("correct-secret"),
            ),
            patch.object(uc_webhook_telegram, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/telegram",
                json={"update_id": 1},
                headers={"X-Telegram-Bot-Api-Secret-Token": "wrong-secret"},
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    def test_dispatches_celery_task_with_payload(self, client: TestClient):
        """Celery send_task is called with the correct task name and payload."""
        payload = {"update_id": 42, "message": {"text": "hello"}}
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(""),
            ),
            patch.object(uc_webhook_telegram, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/telegram",
                json=payload,
            )
        assert resp.status_code == 200
        celery_mock.send_task.assert_called_once()
        task_name = celery_mock.send_task.call_args.args[0]
        dispatched_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert task_name == "src.workers.tasks.uc_telegram.process_telegram_event"
        assert dispatched_payload["update_id"] == 42
        assert dispatched_payload["message"]["text"] == "hello"

    def test_handles_message_payload(self, client: TestClient):
        """Payload with 'message' key is accepted and dispatched."""
        payload = {
            "update_id": 10,
            "message": {
                "message_id": 1,
                "from": {"id": 123, "first_name": "Alice"},
                "text": "Hello bot",
            },
        }
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(""),
            ),
            patch.object(uc_webhook_telegram, "celery_app", celery_mock),
        ):
            resp = client.post("/webhooks/telegram", json=payload)
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        dispatched_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert "message" in dispatched_payload

    def test_handles_edited_message_payload(self, client: TestClient):
        """Payload with 'edited_message' key is accepted and dispatched."""
        payload = {
            "update_id": 20,
            "edited_message": {
                "message_id": 5,
                "from": {"id": 123, "first_name": "Alice"},
                "text": "Edited message",
            },
        }
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(""),
            ),
            patch.object(uc_webhook_telegram, "celery_app", celery_mock),
        ):
            resp = client.post("/webhooks/telegram", json=payload)
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        dispatched_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert "edited_message" in dispatched_payload

    def test_handles_empty_payload(self, client: TestClient):
        """Empty dict payload is accepted — webhook always acknowledges."""
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(""),
            ),
            patch.object(uc_webhook_telegram, "celery_app", celery_mock),
        ):
            resp = client.post("/webhooks/telegram", json={})
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        celery_mock.send_task.assert_called_once()
        dispatched_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert dispatched_payload == {}
