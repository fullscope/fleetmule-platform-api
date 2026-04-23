"""Unit tests for the AgentMail inbound email webhook endpoint."""

from __future__ import annotations

import hashlib
import hmac
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.v1.endpoints import uc_webhook_agentmail

_SECRET_PATCH_TARGET = (
    "src.api.v1.endpoints.uc_webhook_agentmail._get_webhook_secret"
)


def _compute_hmac(secret: str, body: bytes) -> str:
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(uc_webhook_agentmail.router, prefix="/webhooks/agentmail")
    return TestClient(app)


class TestAgentMailWebhookSignatureValidation:
    def test_accepts_when_no_secret_configured(self, client: TestClient):
        """Empty webhook secret disables HMAC verification."""
        payload = {"event_type": "message.received"}
        body = json.dumps(payload).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=""),
            patch.object(uc_webhook_agentmail, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/agentmail",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}

    def test_accepts_with_valid_hmac_signature(self, client: TestClient):
        """Correct HMAC-SHA256 signature in X-AgentMail-Signature passes."""
        secret = "agentmail-secret-key"
        payload = {"event_type": "message.received", "message": {"subject": "Hi"}}
        body = json.dumps(payload).encode()
        sig = _compute_hmac(secret, body)

        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=secret),
            patch.object(uc_webhook_agentmail, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/agentmail",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-AgentMail-Signature": sig,
                },
            )
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}

    def test_rejects_missing_signature_when_secret_set(self, client: TestClient):
        """When secret is configured and header is absent, respond 403."""
        payload = {"event_type": "message.received"}
        body = json.dumps(payload).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value="some-secret"),
            patch.object(uc_webhook_agentmail, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/agentmail",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    def test_rejects_invalid_signature(self, client: TestClient):
        """Wrong HMAC value in X-AgentMail-Signature results in 403."""
        payload = {"event_type": "message.received"}
        body = json.dumps(payload).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value="correct-secret"),
            patch.object(uc_webhook_agentmail, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/agentmail",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-AgentMail-Signature": "deadbeef",
                },
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    def test_rejects_invalid_json(self, client: TestClient):
        """Non-JSON body returns 400 Bad Request."""
        body = b"not valid json at all"
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=""),
            patch.object(uc_webhook_agentmail, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/agentmail",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 400
        celery_mock.send_task.assert_not_called()

    def test_dispatches_celery_task_with_payload(self, client: TestClient):
        """Celery send_task is called with the correct task name and payload."""
        payload = {
            "event_type": "message.received",
            "message": {
                "inbox_id": "inbox-123",
                "from_": "sender@example.com",
                "subject": "Test subject",
            },
        }
        body = json.dumps(payload).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=""),
            patch.object(uc_webhook_agentmail, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/agentmail",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 200
        celery_mock.send_task.assert_called_once()
        task_name = celery_mock.send_task.call_args.args[0]
        dispatched_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert task_name == "src.workers.tasks.uc_email.process_inbound_email"
        assert dispatched_payload["event_type"] == "message.received"
        assert dispatched_payload["message"]["inbox_id"] == "inbox-123"

    def test_logs_event_metadata(self, client: TestClient):
        """Payload dispatched to Celery contains the expected structure."""
        secret = "log-test-secret"
        payload = {
            "event_type": "message.received",
            "message": {
                "inbox_id": "inbox-abc",
                "from_": "user@example.com",
                "subject": "Hello",
            },
        }
        body = json.dumps(payload).encode()
        sig = _compute_hmac(secret, body)

        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=secret),
            patch.object(uc_webhook_agentmail, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/agentmail",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-AgentMail-Signature": sig,
                },
            )
        assert resp.status_code == 200
        dispatched_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert "event_type" in dispatched_payload
        assert "message" in dispatched_payload
        msg = dispatched_payload["message"]
        assert msg["inbox_id"] == "inbox-abc"
        assert msg["from_"] == "user@example.com"
        assert msg["subject"] == "Hello"
