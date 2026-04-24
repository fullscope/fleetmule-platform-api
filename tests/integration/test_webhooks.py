"""Integration tests for public webhook endpoints.

Covers:
  POST /api/v1/webhooks/checkr        — Checkr background check and MVR completions
  POST /api/v1/webhooks/tazworks      — TazWorks MVR order status postbacks
  POST /api/v1/webhooks/resend        — Resend email event receipt
  POST /api/v1/webhooks/agentphone/sms — AgentPhone inbound SMS

All four endpoints are unauthenticated public POST endpoints (no bearer token
required). External service calls (notify_screening_complete, MVR PDF fetch,
S3) are mocked to keep tests isolated and fast.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# URL constants
# ---------------------------------------------------------------------------

_CHECKR_URL = "/api/v1/webhooks/checkr"
_TAZWORKS_URL = "/api/v1/webhooks/tazworks"
_RESEND_URL = "/api/v1/webhooks/resend"
_AGENTPHONE_SMS_URL = "/api/v1/webhooks/agentphone/sms"

_FAKE_PDF = b"%PDF-1.4\nfake pdf bytes"

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def test_carrier(db: AsyncSession) -> Client:
    """Create a test carrier (Client) for webhook tests."""
    carrier = Client(
        name="Webhook Test Carrier",
        usdot_number="9990001",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


@pytest_asyncio.fixture
async def test_driver(db: AsyncSession, test_carrier: Client) -> Driver:
    """Create a test driver with Checkr report ID and TazWorks MVR order ID set."""
    driver = Driver(
        client_id=test_carrier.id,
        first_name="John",
        last_name="Doe",
        email="john.doe@webhooktest.com",
        checkr_report_id="rpt_test123",
        mvr_order_id="ord_test456",
        lifecycle_stage=LifecycleStage.background_check,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# TestCheckrWebhook
# ---------------------------------------------------------------------------


class TestCheckrWebhook:
    """POST /api/v1/webhooks/checkr"""

    @pytest.mark.asyncio
    async def test_report_completed_clear_updates_background_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """report.completed with result='clear' updates driver background status."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "id": "rpt_test123",
                    "result": "clear",
                }
            },
        }

        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ):
            resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(test_driver)
        assert test_driver.checkr_background_status == "clear"
        assert test_driver.checkr_background_result == "clear"

    @pytest.mark.asyncio
    async def test_report_completed_consider_updates_background_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """report.completed with result='consider' updates driver background status."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "id": "rpt_test123",
                    "result": "consider",
                }
            },
        }

        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ):
            resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200

        await db.refresh(test_driver)
        assert test_driver.checkr_background_status == "consider"
        assert test_driver.checkr_background_result == "consider"

    @pytest.mark.asyncio
    async def test_mvr_completed_updates_mvr_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """motor_vehicle_report.completed updates driver MVR status fields."""
        payload = {
            "type": "motor_vehicle_report.completed",
            "data": {
                "object": {
                    "report_id": "rpt_test123",
                    "result": "clear",
                }
            },
        }

        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ):
            resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(test_driver)
        assert test_driver.checkr_mvr_status == "clear"
        assert test_driver.checkr_mvr_result == "clear"

    @pytest.mark.asyncio
    async def test_unknown_report_id_returns_200_idempotent(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """report.completed with an unknown report ID returns 200 (idempotent no-op)."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "id": "rpt_does_not_exist",
                    "result": "clear",
                }
            },
        }

        resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_missing_report_id_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """report.completed with no id in the object returns 200 early without error."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "result": "clear",
                    # no "id" field
                }
            },
        }

        resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_unknown_event_type_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Unhandled event types are silently ignored and return 200."""
        payload = {
            "type": "candidate.created",
            "data": {"object": {"id": "cand_xyz"}},
        }

        resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_notify_screening_complete_called_on_report_completed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """report.completed triggers notify_screening_complete with correct args."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "id": "rpt_test123",
                    "result": "clear",
                }
            },
        }

        mock_notify = AsyncMock()
        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            mock_notify,
        ):
            resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        mock_notify.assert_awaited_once()
        call_kwargs = mock_notify.call_args.kwargs
        assert call_kwargs["screening_type"] == "Background Check"
        assert call_kwargs["passed"] is True

    @pytest.mark.asyncio
    async def test_mvr_completed_missing_report_id_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """motor_vehicle_report.completed with no report_id returns 200 early."""
        payload = {
            "type": "motor_vehicle_report.completed",
            "data": {
                "object": {
                    "result": "clear",
                    # no "report_id" field
                }
            },
        }

        resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}


# ---------------------------------------------------------------------------
# TestCheckrWebhookSignature — HMAC-SHA256 validation
# ---------------------------------------------------------------------------


def _make_checkr_sig(body: bytes, secret: str) -> str:
    """Compute the ``sha256=<hex>`` signature Checkr would send."""
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class TestCheckrWebhookSignature:
    """HMAC-SHA256 signature validation on POST /api/v1/webhooks/checkr."""

    _SECRET = "test_checkr_webhook_secret"

    @pytest.mark.asyncio
    async def test_valid_signature_accepted(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a correct HMAC-SHA256 signature returns 200."""
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()
        sig = _make_checkr_sig(body, self._SECRET)

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = self._SECRET

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={"Content-Type": "application/json", "X-Checkr-Signature": sig},
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_invalid_signature_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a wrong HMAC signature is rejected with 401."""
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = self._SECRET

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Checkr-Signature": "sha256=deadbeef",
                },
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_missing_signature_header_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with no signature header is rejected with 401 when secret is set."""
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = self._SECRET

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={"Content-Type": "application/json"},
                # No X-Checkr-Signature header
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_no_secret_configured_skips_validation(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When CHECKR_WEBHOOK_SECRET is empty, validation is skipped and 200 returned."""
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = ""

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            # No signature header at all — should still pass because secret is empty
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={"Content-Type": "application/json"},
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_bare_valid_hex_without_sha256_prefix_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A valid HMAC hex digest without the sha256= prefix is rejected.

        Even if the raw hex value matches, the mandatory ``sha256=`` prefix
        must be present to prevent accidental bypass.
        """
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()
        # Compute the correct HMAC hex — but send it WITHOUT the sha256= prefix
        bare_hex = hmac.new(self._SECRET.encode(), body, hashlib.sha256).hexdigest()

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = self._SECRET

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Checkr-Signature": bare_hex,
                },
            )

        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# TestTazworksWebhook
# ---------------------------------------------------------------------------


class TestTazworksWebhook:
    """POST /api/v1/webhooks/tazworks"""

    @pytest.mark.asyncio
    async def test_order_complete_sets_mvr_status_clear(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """TazWorks 'complete' postback sets mvr_status='clear', mvr_result='pass'."""
        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json={
                    "orderGuid": "ord_test456",
                    "orderStatus": "complete",
                    "reportUrl": "https://tazworks.example/report/ord_test456",
                },
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "clear"
        assert test_driver.mvr_result == "pass"
        assert test_driver.mvr_completed_at is not None

    @pytest.mark.asyncio
    async def test_order_pending_sets_mvr_status_pending(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """TazWorks 'pending' postback sets mvr_status='pending', no PDF fetch."""
        resp = await client.post(
            _TAZWORKS_URL,
            json={
                "orderGuid": "ord_test456",
                "orderStatus": "pending",
            },
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "pending"

    @pytest.mark.asyncio
    async def test_order_internal_error_sets_mvr_status_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """TazWorks 'internal-error' postback sets mvr_status='error'."""
        resp = await client.post(
            _TAZWORKS_URL,
            json={
                "orderGuid": "ord_test456",
                "orderStatus": "internal-error",
            },
        )

        assert resp.status_code == 200

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "error"

    @pytest.mark.asyncio
    async def test_unknown_order_guid_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Unknown orderGuid → 200 (idempotent no-op)."""
        resp = await client.post(
            _TAZWORKS_URL,
            json={
                "orderGuid": "GUID-DOES-NOT-EXIST-99999",
                "orderStatus": "complete",
            },
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_empty_order_guid_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Empty/missing orderGuid → early 200, no DB access."""
        resp = await client.post(
            _TAZWORKS_URL,
            json={
                "orderGuid": "",
                "orderStatus": "complete",
            },
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_no_order_guid_field_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Postback with no orderGuid field → early 200, no DB access."""
        resp = await client.post(
            _TAZWORKS_URL,
            json={"orderStatus": "complete"},
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_order_complete_report_url_stored(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """'complete' postback with reportUrl stores it on the driver."""
        expected_url = "https://tazworks.example/report/stored-url-test"

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=None)

        with (
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json={
                    "orderGuid": "ord_test456",
                    "orderStatus": "complete",
                    "reportUrl": expected_url,
                },
            )

        assert resp.status_code == 200

        await db.refresh(test_driver)
        assert test_driver.mvr_report_url == expected_url

    @pytest.mark.asyncio
    async def test_order_canceled_sets_mvr_status_cancelled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """TazWorks 'canceled' postback sets mvr_status='cancelled'."""
        resp = await client.post(
            _TAZWORKS_URL,
            json={
                "orderGuid": "ord_test456",
                "orderStatus": "canceled",
            },
        )

        assert resp.status_code == 200

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "cancelled"


# ---------------------------------------------------------------------------
# TestTazWorksWebhookSecret — shared-secret validation
# ---------------------------------------------------------------------------


class TestTazWorksWebhookSecret:
    """Shared-secret validation for TazWorks postback."""

    TAZWORKS_URL = "/api/v1/webhooks/tazworks"
    _SECRET = "test_tazworks_webhook_secret"
    VALID_PAYLOAD = {
        "orderGuid": "test-guid-001",
        "orderStatus": "pending",
    }

    def _make_mock_settings(self, secret: str) -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.tazworks.webhook_secret.get_secret_value.return_value = secret
        return mock_settings

    @pytest.mark.asyncio
    async def test_accepts_valid_secret_in_query_param(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """A request with the correct secret in ?secret= query param returns 200."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                f"{self.TAZWORKS_URL}?secret={self._SECRET}",
                json=self.VALID_PAYLOAD,
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_rejects_wrong_secret(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a wrong ?secret= value is rejected with 401."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                f"{self.TAZWORKS_URL}?secret=wrong_secret",
                json=self.VALID_PAYLOAD,
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_rejects_missing_secret_when_configured(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with no secret at all is rejected with 401 when a secret is set."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                self.TAZWORKS_URL,
                json=self.VALID_PAYLOAD,
                # No ?secret= param and no Authorization header
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_accepts_bearer_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """A request with the correct secret as Authorization: Bearer returns 200."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                self.TAZWORKS_URL,
                json=self.VALID_PAYLOAD,
                headers={"Authorization": f"Bearer {self._SECRET}"},
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_skips_validation_when_no_secret_configured(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When webhook_secret is empty, validation is skipped and 200 returned."""
        mock_settings = self._make_mock_settings("")

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                self.TAZWORKS_URL,
                json=self.VALID_PAYLOAD,
                # No secret provided — should still pass because secret is empty
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}


# ---------------------------------------------------------------------------
# TestResendWebhook
# ---------------------------------------------------------------------------


class TestResendWebhook:
    """POST /api/v1/webhooks/resend"""

    @pytest.mark.asyncio
    async def test_resend_event_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Any Resend payload returns 200 {"status": "received"}."""
        payload = {
            "type": "email.delivered",
            "data": {
                "email_id": "email_abc123",
                "to": ["recipient@example.com"],
            },
        }

        resp = await client.post(_RESEND_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_resend_event_bounced_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """email.bounced event is accepted without error."""
        payload = {
            "type": "email.bounced",
            "data": {"email_id": "email_xyz", "to": ["bounced@example.com"]},
        }

        resp = await client.post(_RESEND_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_resend_empty_payload_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Empty payload is accepted — endpoint never errors on missing fields."""
        resp = await client.post(_RESEND_URL, json={})

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_resend_no_auth_required(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Resend endpoint is public — no Authorization header needed."""
        resp = await client.post(
            _RESEND_URL,
            json={"type": "email.opened"},
            # No Authorization header
        )

        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# TestAgentphoneSmsWebhook
# ---------------------------------------------------------------------------


class TestAgentphoneSmsWebhook:
    """POST /api/v1/webhooks/agentphone/sms"""

    @pytest.mark.asyncio
    async def test_inbound_sms_no_secret_configured_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When no webhook secret is configured the request is logged and returns 200."""
        # In the test environment APP_AGENTPHONE_SMS__WEBHOOK_SECRET is not set,
        # and the AgentPhone service instance also has no secret — so the
        # endpoint skips signature verification and logs a warning.
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        payload = {
            "event": "agent.message",
            "agent_id": "agent_001",
            "conversation_id": "conv_abc",
            "from": "+15551234567",
            "body": "Hello, I need help with my load",
        }

        with patch(
            "fleetmule_core.integrations.sms.get_agentphone_sms_service",
            return_value=mock_svc,
        ):
            resp = await client.post(_AGENTPHONE_SMS_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_inbound_sms_no_auth_required(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """AgentPhone SMS endpoint is public — no Authorization header required."""
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        payload = {"event": "agent.message", "from": "+15559999999", "body": "Test"}

        with patch(
            "fleetmule_core.integrations.sms.get_agentphone_sms_service",
            return_value=mock_svc,
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json=payload,
                # No Authorization header
            )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_inbound_sms_with_secret_invalid_signature_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When a webhook secret is configured and the signature is wrong, return 403."""
        mock_svc = MagicMock()
        mock_svc.webhook_secret = "super_secret_key"

        payload = {"event": "agent.message", "from": "+15559999999", "body": "Test"}

        # Provide a deliberately wrong signature
        from agentphone import WebhookVerificationError

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            patch(
                "agentphone.verify_webhook",
                side_effect=WebhookVerificationError("bad signature"),
            ),
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json=payload,
                headers={"x-webhook-signature": "sha256=invalidsignature"},
            )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# TestResendWebhookSignature — Svix-based signature validation
# ---------------------------------------------------------------------------


class TestResendWebhookSignature:
    """Svix signature validation for Resend webhooks."""

    # Base64-encoded 32-byte key (with whsec_ prefix as Resend provides)
    _RAW_KEY = b"test-signing-key-32bytes-long!!"
    _SECRET = "whsec_" + base64.b64encode(_RAW_KEY).decode()
    _PAYLOAD = {"type": "email.sent", "data": {"email_id": "re_123"}}

    def _make_mock_settings(self, secret: str) -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.resend.webhook_secret.get_secret_value.return_value = secret
        return mock_settings

    def _sign(
        self, body: bytes, *, svix_id: str = "msg_test123", ts: int | None = None
    ) -> dict[str, str]:
        """Generate valid Svix signature headers for a request body."""
        if ts is None:
            ts = int(time.time())
        signed_content = f"{svix_id}.{ts}.".encode() + body
        sig = base64.b64encode(
            hmac.new(self._RAW_KEY, signed_content, hashlib.sha256).digest()
        ).decode()
        return {
            "svix-id": svix_id,
            "svix-timestamp": str(ts),
            "svix-signature": f"v1,{sig}",
        }

    @pytest.mark.asyncio
    async def test_valid_svix_signature_accepted(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A valid Svix signature returns 200."""
        body = json.dumps(self._PAYLOAD).encode()
        headers = self._sign(body)
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_wrong_signature_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a wrong Svix signature returns 401."""
        body = json.dumps(self._PAYLOAD).encode()
        headers = self._sign(body)
        # Corrupt the signature
        headers["svix-signature"] = "v1,AAAA_bad_signature_AAAA"
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_missing_svix_headers_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request missing all Svix headers returns 401."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json=self._PAYLOAD,
                # No svix-* headers
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_stale_timestamp_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a timestamp >5 min old is rejected."""
        body = json.dumps(self._PAYLOAD).encode()
        stale_ts = int(time.time()) - 600  # 10 minutes ago
        headers = self._sign(body, ts=stale_ts)
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_no_secret_configured_skips_validation(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When no webhook secret is set, requests are accepted without validation."""
        mock_settings = self._make_mock_settings("")

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json=self._PAYLOAD,
                # No svix headers — but that's fine because no secret is configured
            )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_multiple_v1_signatures_one_valid(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When the signature header contains multiple entries, accept if any match."""
        body = json.dumps(self._PAYLOAD).encode()
        headers = self._sign(body)
        # Prepend a bad signature — the good one should still match
        headers["svix-signature"] = "v1,AAAA_wrong_AAAA " + headers["svix-signature"]
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_whsec_only_secret_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A secret of just 'whsec_' (no key material) is rejected.

        Regression test: whsec_ with empty payload decodes to b'' which
        produces a forgeable HMAC key.  The minimum key length guard must
        catch this.
        """
        bad_secret = "whsec_"
        mock_settings = self._make_mock_settings(bad_secret)

        # Forge a signature using empty key (what an attacker would compute)
        body = json.dumps(self._PAYLOAD).encode()
        ts = int(time.time())
        svix_id = "msg_forge"
        signed_content = f"{svix_id}.{ts}.".encode() + body
        forged_sig = base64.b64encode(
            hmac.new(b"", signed_content, hashlib.sha256).digest()
        ).decode()

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={
                    "svix-id": svix_id,
                    "svix-timestamp": str(ts),
                    "svix-signature": f"v1,{forged_sig}",
                    "content-type": "application/json",
                },
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_future_timestamp_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a timestamp >5 min in the future is rejected."""
        body = json.dumps(self._PAYLOAD).encode()
        future_ts = int(time.time()) + 600  # 10 minutes from now
        headers = self._sign(body, ts=future_ts)
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Prod/staging enforcement — webhook secret must be configured
# ---------------------------------------------------------------------------


class TestCheckrWebhookProdEnforcement:
    """Checkr webhook rejects unsigned requests in prod/staging."""

    @pytest.mark.asyncio
    async def test_no_secret_in_prod_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When CHECKR_WEBHOOK_SECRET is empty in prod, return 503."""
        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = ""
        mock_settings.ENV = "prod"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                json={"type": "test", "data": {"object": {}}},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_staging_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When CHECKR_WEBHOOK_SECRET is empty in staging, return 503."""
        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = ""
        mock_settings.ENV = "staging"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                json={"type": "test", "data": {"object": {}}},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_dev_still_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When CHECKR_WEBHOOK_SECRET is empty in dev, skip validation (200)."""
        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = ""
        mock_settings.ENV = "dev"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                json={"type": "test", "data": {"object": {}}},
            )

        assert resp.status_code == 200


class TestTazworksWebhookProdEnforcement:
    """TazWorks webhook rejects unsigned requests in prod/staging."""

    @pytest.mark.asyncio
    async def test_no_secret_in_prod_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.tazworks.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "prod"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json={"orderGuid": "test", "orderStatus": "pending"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_staging_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.tazworks.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "staging"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json={"orderGuid": "test", "orderStatus": "pending"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_dev_still_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.tazworks.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "dev"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json={"orderGuid": "test", "orderStatus": "pending"},
            )

        assert resp.status_code == 200


class TestResendWebhookProdEnforcement:
    """Resend webhook rejects unsigned requests in prod/staging."""

    @pytest.mark.asyncio
    async def test_no_secret_in_prod_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.resend.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "prod"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json={"type": "email.sent"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_staging_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.resend.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "staging"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json={"type": "email.sent"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_dev_still_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.resend.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "dev"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json={"type": "email.sent"},
            )

        assert resp.status_code == 200


class TestAgentphoneSmsWebhookProdEnforcement:
    """AgentPhone SMS webhook rejects unsigned requests in prod/staging."""

    @pytest.mark.asyncio
    async def test_no_secret_in_prod_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        mock_settings = MagicMock()
        mock_settings.agentphone_sms.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "prod"
        mock_settings.WEBHOOK_RATE_LIMIT_SMS = "100/minute"

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=mock_settings,
            ),
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json={"event": "agent.message", "from": "+15551234567", "body": "Hi"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_staging_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        mock_settings = MagicMock()
        mock_settings.agentphone_sms.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "staging"
        mock_settings.WEBHOOK_RATE_LIMIT_SMS = "100/minute"

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=mock_settings,
            ),
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json={"event": "agent.message", "from": "+15551234567", "body": "Hi"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_dev_still_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        mock_settings = MagicMock()
        mock_settings.agentphone_sms.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "dev"
        mock_settings.WEBHOOK_RATE_LIMIT_SMS = "100/minute"

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=mock_settings,
            ),
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json={"event": "agent.message", "from": "+15551234567", "body": "Hi"},
            )

        assert resp.status_code == 200
