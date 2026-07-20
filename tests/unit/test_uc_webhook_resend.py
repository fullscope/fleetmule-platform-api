"""Unit tests for the Resend inbound email webhook endpoint."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.v1.endpoints import uc_webhook_resend

_SECRET_PATCH_TARGET = "src.api.v1.endpoints.uc_webhook_resend._get_webhook_secret"
# A real whsec_ secret needs >= 16 bytes of base64 key material.
_SECRET = "whsec_" + base64.b64encode(b"0123456789abcdef").decode()


def _svix_headers(secret: str, body: bytes) -> dict[str, str]:
    svix_id = "msg_test"
    svix_timestamp = str(int(time.time()))
    raw_key = base64.b64decode(secret.removeprefix("whsec_"))
    signed = f"{svix_id}.{svix_timestamp}.".encode() + body
    sig = base64.b64encode(hmac.new(raw_key, signed, hashlib.sha256).digest()).decode()
    return {
        "Content-Type": "application/json",
        "svix-id": svix_id,
        "svix-timestamp": svix_timestamp,
        "svix-signature": f"v1,{sig}",
    }


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(uc_webhook_resend.router, prefix="/webhooks/resend")
    return TestClient(app)


def _received_payload() -> dict:
    return {
        "type": "email.received",
        "data": {
            "id": "re_inbound_1",
            "from": "sender@example.com",
            "to": ["uc@fleetmule.com"],
            "subject": "Hi",
            "html": "<p>hi</p>",
            "message_id": "<m1@example.com>",
        },
    }


class TestResendWebhookSignatureValidation:
    def test_accepts_when_no_secret_configured(self, client: TestClient):
        body = json.dumps(_received_payload()).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=""),
            patch.object(uc_webhook_resend, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/resend",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 200
        celery_mock.send_task.assert_called_once()

    def test_accepts_with_valid_svix_signature(self, client: TestClient):
        body = json.dumps(_received_payload()).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=_SECRET),
            patch.object(uc_webhook_resend, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/resend",
                content=body,
                headers=_svix_headers(_SECRET, body),
            )
        assert resp.status_code == 200
        celery_mock.send_task.assert_called_once()

    def test_rejects_missing_signature_when_secret_set(self, client: TestClient):
        body = json.dumps(_received_payload()).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=_SECRET),
            patch.object(uc_webhook_resend, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/resend",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    def test_rejects_invalid_signature(self, client: TestClient):
        body = json.dumps(_received_payload()).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=_SECRET),
            patch.object(uc_webhook_resend, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/resend",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "svix-id": "msg_test",
                    "svix-timestamp": str(int(time.time())),
                    "svix-signature": "v1,deadbeef",
                },
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()


class TestResendWebhookDispatch:
    def test_ignores_non_received_events(self, client: TestClient):
        body = json.dumps({"type": "email.delivered"}).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=""),
            patch.object(uc_webhook_resend, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/resend",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 200
        celery_mock.send_task.assert_not_called()

    def test_dispatches_with_resend_provider_kwarg(self, client: TestClient):
        body = json.dumps(_received_payload()).encode()
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=""),
            patch.object(uc_webhook_resend, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/resend",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 200
        task_name = celery_mock.send_task.call_args.args[0]
        assert task_name == "src.workers.tasks.uc_email.process_inbound_email"
        assert celery_mock.send_task.call_args.kwargs["kwargs"] == {
            "provider": "resend"
        }

    def test_rejects_invalid_json(self, client: TestClient):
        celery_mock = MagicMock()
        with (
            patch(_SECRET_PATCH_TARGET, return_value=""),
            patch.object(uc_webhook_resend, "celery_app", celery_mock),
        ):
            resp = client.post(
                "/webhooks/resend",
                content=b"not json",
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 400
        celery_mock.send_task.assert_not_called()
