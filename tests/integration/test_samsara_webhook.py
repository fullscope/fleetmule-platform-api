"""Integration tests for POST /api/v1/webhooks/samsara/{token}.

Covers HMAC-SHA256 signature verification (Samsara's v1 scheme), Ping
handling, duplicate-eventId idempotency, unknown-token 404, and that a
successfully stored event dispatches the processing Celery task.

Samsara has not published a payload schema for the safety-event alert
triggers (5033 / 5039) this webhook subscribes to, so these tests exercise
the endpoint's tolerant-parsing behavior against payloads shaped like every
*documented* AlertIncident trigger (see
``webhooks.py::_extract_samsara_condition_identity``) rather than a
confirmed real payload.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from unittest.mock import MagicMock, patch

import pytest
from cryptography.fernet import Fernet
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.samsara_webhook_event import SamsaraWebhookEvent
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_URL_PREFIX = "/api/v1/webhooks/samsara"

# Matches APP_ENCRYPTION_KEY set in tests/conftest.py.
_TEST_ENCRYPTION_KEY = "VuJ6W_LBvpPNDEKMirRiq2hjvj4bHsYEbToS-wIOOO4="

# A realistic base64 Samsara webhook secret (raw bytes, base64-encoded —
# distinct from the Fernet key used to encrypt it at rest).
_SAMSARA_SECRET_B64 = base64.b64encode(b"samsara-secret-bytes-1234567890").decode()


def _encrypt(plaintext: str) -> str:
    return Fernet(_TEST_ENCRYPTION_KEY.encode()).encrypt(plaintext.encode()).decode()


def _sign(body: bytes, timestamp: str, secret_b64: str) -> str:
    secret = base64.b64decode(secret_b64)
    message = f"v1:{timestamp}:".encode() + body
    return "v1=" + hmac.new(secret, message, hashlib.sha256).hexdigest()


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_samsara_integration(
    db: AsyncSession,
    carrier: Client,
    *,
    webhook_token: str = "test-webhook-token",
    with_secret: bool = True,
) -> CarrierIntegration:
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=TelematicsProvider.samsara,
        api_token_encrypted=_encrypt("samsara-api-token"),
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
        sync_interval_minutes=60,
        samsara_webhook_token=webhook_token,
        samsara_webhook_secret_encrypted=(
            _encrypt(_SAMSARA_SECRET_B64) if with_secret else None
        ),
    )
    await integration.save(db)
    return integration


def _harsh_event_style_payload(
    *,
    event_id: str = "evt-1",
    trigger_id: int = 5033,
    vehicle_id: str = "494123",
    driver_id: str = "45646",
    happened_at: str = "2026-07-31T00:00:00Z",
) -> dict:
    """Build a payload following the shape every documented AlertIncident
    trigger uses (Harsh Event, Geofence Entry, etc.) — 5033/5039 are assumed
    to match, not confirmed. See module docstring."""
    return {
        "eventId": event_id,
        "eventTime": happened_at,
        "eventType": "AlertIncident",
        "orgId": 20936,
        "webhookId": "1411751028848270",
        "data": {
            "configurationId": "cfg-1",
            "happenedAtTime": happened_at,
            "isResolved": False,
            "conditions": [
                {
                    "triggerId": trigger_id,
                    "description": "A safety event occurred with a driver assigned",
                    "details": {
                        "safetyEvent": {
                            "vehicle": {"id": vehicle_id, "name": "Fleet Truck #1"},
                            "driver": {"id": driver_id, "name": "Driver Bob"},
                        }
                    },
                }
            ],
        },
    }


class TestSamsaraWebhookUnknownToken:
    @pytest.mark.asyncio
    async def test_unknown_token_returns_404(
        self, client: AsyncClient, db: AsyncSession
    ):
        resp = await client.post(
            f"{_URL_PREFIX}/does-not-exist",
            content=json.dumps(
                {"eventType": "Ping", "event": {"text": "Ping"}}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 404


class TestSamsaraWebhookSignature:
    @pytest.mark.asyncio
    async def test_valid_signature_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="2900001")
        integration = await _make_samsara_integration(
            db, carrier, webhook_token="tok-valid-sig"
        )

        payload = _harsh_event_style_payload(event_id="evt-valid-sig")
        body = json.dumps(payload).encode()
        # Now, not a fixed date: the route refuses a timestamp outside its
        # freshness window.
        timestamp = str(int(time.time()))
        signature = _sign(body, timestamp, _SAMSARA_SECRET_B64)

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            with patch(
                "src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event.delay"
            ) as mock_delay:
                resp = await client.post(
                    f"{_URL_PREFIX}/tok-valid-sig",
                    content=body,
                    headers={
                        "Content-Type": "application/json",
                        "X-Samsara-Timestamp": timestamp,
                        "X-Samsara-Signature": signature,
                    },
                )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}
        mock_delay.assert_called_once()

        result = await db.execute(
            select(SamsaraWebhookEvent).where(
                SamsaraWebhookEvent.integration_id == integration.id
            )
        )
        stored = result.scalar_one()
        assert stored.external_event_id == "evt-valid-sig"
        assert stored.trigger_id == 5033
        assert stored.parse_error is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("offset", "scale", "code"),
        [
            (-3600, 1, 200),  # an hour old: a retry Samsara may not re-sign
            (600, 1, 401),  # ten minutes ahead: cannot be a retry
            (-60, 1, 200),  # inside the window
            (-60, 1000, 200),  # the same, in milliseconds
        ],
        ids=["late", "future", "fresh", "fresh-ms"],
    )
    async def test_only_a_timestamp_from_the_future_is_refused(
        self, client: AsyncClient, db: AsyncSession, offset, scale, code
    ):
        carrier = await _make_carrier(
            db, usdot=f"29{abs(offset) % 10000:04d}{scale % 7}"
        )
        await _make_samsara_integration(
            db, carrier, webhook_token=f"tok-fresh-{offset}-{scale}"
        )
        body = json.dumps(
            _harsh_event_style_payload(event_id=f"evt-fresh-{offset}-{scale}")
        ).encode()
        timestamp = str(int((time.time() + offset) * scale))

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            with patch(
                "src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event.delay"
            ):
                resp = await client.post(
                    f"{_URL_PREFIX}/tok-fresh-{offset}-{scale}",
                    content=body,
                    headers={
                        "Content-Type": "application/json",
                        "X-Samsara-Timestamp": timestamp,
                        "X-Samsara-Signature": _sign(
                            body, timestamp, _SAMSARA_SECRET_B64
                        ),
                    },
                )

        assert resp.status_code == code, resp.text

    @pytest.mark.asyncio
    async def test_a_late_replay_of_a_stored_event_is_not_processed_again(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="2907001")
        await _make_samsara_integration(db, carrier, webhook_token="tok-replay")
        body = json.dumps(_harsh_event_style_payload(event_id="evt-replay")).encode()

        async def deliver(timestamp: str):
            return await client.post(
                f"{_URL_PREFIX}/tok-replay",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Samsara-Timestamp": timestamp,
                    "X-Samsara-Signature": _sign(body, timestamp, _SAMSARA_SECRET_B64),
                },
            )

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            with patch(
                "src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event.delay"
            ) as mock_delay:
                first = await deliver(str(int(time.time())))
                replay = await deliver(str(int(time.time()) - 86_400))

        assert (first.status_code, replay.status_code) == (200, 200)
        mock_delay.assert_called_once()

    @pytest.mark.asyncio
    async def test_invalid_signature_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="2900002")
        await _make_samsara_integration(db, carrier, webhook_token="tok-bad-sig")

        payload = _harsh_event_style_payload(event_id="evt-bad-sig")
        body = json.dumps(payload).encode()

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            resp = await client.post(
                f"{_URL_PREFIX}/tok-bad-sig",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Samsara-Timestamp": "1700000000",
                    "X-Samsara-Signature": "v1=deadbeef",
                },
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_missing_signature_headers_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="2900003")
        await _make_samsara_integration(db, carrier, webhook_token="tok-missing-sig")

        payload = _harsh_event_style_payload(event_id="evt-missing-sig")
        body = json.dumps(payload).encode()

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            resp = await client.post(
                f"{_URL_PREFIX}/tok-missing-sig",
                content=body,
                headers={"Content-Type": "application/json"},
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_no_secret_configured_dev_env_skips_validation(
        self, client: AsyncClient, db: AsyncSession
    ):
        """No stored secret + dev env: accepted with a warning, not rejected."""
        carrier = await _make_carrier(db, usdot="2900004")
        await _make_samsara_integration(
            db, carrier, webhook_token="tok-no-secret", with_secret=False
        )

        payload = _harsh_event_style_payload(event_id="evt-no-secret")
        body = json.dumps(payload).encode()

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            with patch(
                "src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event.delay"
            ):
                resp = await client.post(
                    f"{_URL_PREFIX}/tok-no-secret",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_no_secret_configured_strict_env_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        """No stored secret + prod/staging: rejected, signature validation is mandatory."""
        carrier = await _make_carrier(db, usdot="2900005")
        await _make_samsara_integration(
            db, carrier, webhook_token="tok-strict-no-secret", with_secret=False
        )

        payload = _harsh_event_style_payload(event_id="evt-strict")
        body = json.dumps(payload).encode()

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "prod"
            resp = await client.post(
                f"{_URL_PREFIX}/tok-strict-no-secret",
                content=body,
                headers={"Content-Type": "application/json"},
            )

        assert resp.status_code == 503


class TestSamsaraWebhookPing:
    @pytest.mark.asyncio
    async def test_ping_event_returns_200_no_task_dispatched(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="2900006")
        await _make_samsara_integration(
            db, carrier, webhook_token="tok-ping", with_secret=False
        )

        payload = {
            "eventId": "ping-1",
            "eventMs": 1587597109477,
            "eventType": "Ping",
            "event": {"text": "Ping"},
        }
        body = json.dumps(payload).encode()

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            with patch(
                "src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event.delay"
            ) as mock_delay:
                resp = await client.post(
                    f"{_URL_PREFIX}/tok-ping",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )

        assert resp.status_code == 200
        mock_delay.assert_not_called()

        result = await db.execute(select(SamsaraWebhookEvent))
        assert result.scalars().all() == []


class TestSamsaraWebhookIdempotency:
    @pytest.mark.asyncio
    async def test_duplicate_event_id_not_stored_twice(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="2900007")
        integration = await _make_samsara_integration(
            db, carrier, webhook_token="tok-dup", with_secret=False
        )

        payload = _harsh_event_style_payload(event_id="evt-dup")
        body = json.dumps(payload).encode()

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            with patch(
                "src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event.delay"
            ) as mock_delay:
                first = await client.post(
                    f"{_URL_PREFIX}/tok-dup",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )
                second = await client.post(
                    f"{_URL_PREFIX}/tok-dup",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )

        assert first.status_code == 200
        assert second.status_code == 200
        assert mock_delay.call_count == 1

        result = await db.execute(
            select(SamsaraWebhookEvent).where(
                SamsaraWebhookEvent.integration_id == integration.id,
                SamsaraWebhookEvent.external_event_id == "evt-dup",
            )
        )
        assert len(result.scalars().all()) == 1


class TestSamsaraWebhookAlwaysAcknowledges:
    """Past the signature check every answer is 2xx: Samsara disables a webhook
    that keeps failing (ENG-1043)."""

    async def _post(self, client, token, body):
        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            with patch(
                "src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event.delay"
            ) as mock_delay:
                resp = await client.post(
                    f"{_URL_PREFIX}/{token}",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )
        return resp, mock_delay

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [b"{not json", b"\xff\xfe", b"[1]"])
    async def test_a_body_that_does_not_parse(
        self, client: AsyncClient, db: AsyncSession, body
    ):
        carrier = await _make_carrier(db, usdot="2900091")
        await _make_samsara_integration(
            db, carrier, webhook_token="tok-unparseable", with_secret=False
        )
        resp, mock_delay = await self._post(client, "tok-unparseable", body)
        assert resp.status_code == 200
        mock_delay.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_raced_duplicate(self, client: AsyncClient, db: AsyncSession):
        from sqlalchemy.exc import IntegrityError

        carrier = await _make_carrier(db, usdot="2900092")
        await _make_samsara_integration(
            db, carrier, webhook_token="tok-raced", with_secret=False
        )
        body = json.dumps(_harsh_event_style_payload(event_id="evt-raced")).encode()
        with patch.object(
            SamsaraWebhookEvent,
            "save",
            side_effect=IntegrityError("insert", {}, Exception("unique")),
        ):
            resp, mock_delay = await self._post(client, "tok-raced", body)

        assert resp.status_code == 200
        mock_delay.assert_not_called()


class TestSamsaraWebhookUnparseablePayload:
    @pytest.mark.asyncio
    async def test_payload_without_vehicle_or_driver_stored_with_parse_error(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A payload that doesn't match the assumed shape is stored (not
        dropped) with parse_error set, so the task can skip it and a human
        can inspect the raw payload later."""
        carrier = await _make_carrier(db, usdot="2900008")
        integration = await _make_samsara_integration(
            db, carrier, webhook_token="tok-unparseable", with_secret=False
        )

        payload = {
            "eventId": "evt-unparseable",
            "eventType": "AlertIncident",
            "orgId": 20936,
            "data": {
                "happenedAtTime": "2026-07-31T00:00:00Z",
                "conditions": [{"triggerId": 5039, "description": "?", "details": {}}],
            },
        }
        body = json.dumps(payload).encode()

        with patch("src.api.v1.endpoints.webhooks.get_settings") as mock_get_settings:
            mock_get_settings.return_value.WEBHOOK_RATE_LIMIT = "1000/minute"
            mock_get_settings.return_value.ENV = "dev"
            with patch(
                "src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event.delay"
            ) as mock_delay:
                resp = await client.post(
                    f"{_URL_PREFIX}/tok-unparseable",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )

        assert resp.status_code == 200
        # Still dispatched — the task itself checks parse_error and skips.
        mock_delay.assert_called_once()

        result = await db.execute(
            select(SamsaraWebhookEvent).where(
                SamsaraWebhookEvent.integration_id == integration.id,
                SamsaraWebhookEvent.external_event_id == "evt-unparseable",
            )
        )
        stored = result.scalar_one()
        assert stored.parse_error is not None
