"""End-to-end Motive webhook test against the real app + SQLite."""

import hashlib
import hmac
import json
from unittest.mock import patch

import pytest
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.motive_webhook_event import MotiveWebhookEvent
from fleetmule_core.models.safety_event import SafetyEvent
from fleetmule_core.services import motive_credential_service
from sqlmodel import select


@pytest.fixture(autouse=True)
def _motive_enabled():
    """Motive ships dark (APP_MOTIVE__ENABLED=false), so these tests turn the
    feature on. TestMotiveGuards overrides it back off where that is the point.
    """
    from unittest.mock import patch

    from src.settings.settings import get_settings

    with patch.object(get_settings().motive, "enabled", True):
        yield


SECRET = "abcdefghij0123456789"
TOKEN = "routing-token-abc123"


def _payload(event_id=555, action="driver_performance_event_created"):
    return {
        "action": action,
        "id": event_id,
        "type": "hard_brake",
        "start_time": "2026-07-30T01:28:11Z",
        "end_time": "2026-07-30T01:28:12Z",
        "driver_id": 9001,
        "vehicle_id": 12,
        "lat": 37.41,
        "lon": -121.92,
        "location": "San Jose, CA",
        "intensity": "-7.1 mph/s",
        "coaching_status": "pending_review",
        "primary_behavior": ["hard_brake"],
        "camera_media": {"id": 321, "available": True},
    }


def _sig(body: bytes, secret=SECRET):
    return hmac.new(secret.encode(), body, hashlib.sha1).hexdigest()


async def _make_motive(db, carrier):
    enc = get_encryption_service()
    i = CarrierIntegration(
        client_id=carrier.id,
        provider=TelematicsProvider.motive,
        api_token_encrypted=enc.encrypt("access-tok"),
        status=IntegrationStatus.active,
        sync_interval_minutes=1440,
        motive_webhook_token=TOKEN,
    )
    motive_credential_service.store_webhook_registration(
        i, webhook_id="99", webhook_secret=SECRET, encryption_svc=enc
    )
    await i.save(db)
    return i


class TestMotiveWebhookReceiver:
    async def test_valid_signature_enqueues_task(self, client, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100001")
        await _make_motive(db, carrier)
        body = json.dumps(_payload()).encode()
        with patch("src.api.v1.endpoints.webhook_motive.celery_app.send_task") as mock:
            r = await client.post(
                f"/api/v1/webhooks/motive/{TOKEN}",
                content=body,
                headers={
                    "X-KT-Webhook-Signature": _sig(body),
                    "Content-Type": "application/json",
                },
            )
        assert r.status_code == 200, r.text
        assert r.json() == {"ok": True}
        assert mock.call_count == 1

    async def test_invalid_signature_returns_403(self, client, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100002")
        await _make_motive(db, carrier)
        body = json.dumps(_payload()).encode()
        with patch("src.api.v1.endpoints.webhook_motive.celery_app.send_task") as mock:
            r = await client.post(
                f"/api/v1/webhooks/motive/{TOKEN}",
                content=body,
                headers={
                    "X-KT-Webhook-Signature": "deadbeef",
                    "Content-Type": "application/json",
                },
            )
        assert r.status_code == 403
        assert mock.call_count == 0

    async def test_missing_signature_returns_403(self, client, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100003")
        await _make_motive(db, carrier)
        body = json.dumps(_payload()).encode()
        r = await client.post(
            f"/api/v1/webhooks/motive/{TOKEN}",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 403

    async def test_unknown_token_acks_200_not_404(self, client, db):
        # A 4xx would put Motive into a ~7-hour retry loop for a delivery we
        # will never accept.
        body = json.dumps(_payload()).encode()
        with patch("src.api.v1.endpoints.webhook_motive.celery_app.send_task") as mock:
            r = await client.post(
                "/api/v1/webhooks/motive/nonexistent-token",
                content=body,
                headers={
                    "X-KT-Webhook-Signature": _sig(body),
                    "Content-Type": "application/json",
                },
            )
        assert r.status_code == 200
        assert mock.call_count == 0

    async def test_unhandled_action_acked_without_enqueue(self, client, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100004")
        await _make_motive(db, carrier)
        body = json.dumps(_payload(action="vehicle_location_updated")).encode()
        with patch("src.api.v1.endpoints.webhook_motive.celery_app.send_task") as mock:
            r = await client.post(
                f"/api/v1/webhooks/motive/{TOKEN}",
                content=body,
                headers={
                    "X-KT-Webhook-Signature": _sig(body),
                    "Content-Type": "application/json",
                },
            )
        assert r.status_code == 200
        assert mock.call_count == 0

    async def test_malformed_json_returns_400(self, client, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100005")
        await _make_motive(db, carrier)
        body = b"{not json"
        r = await client.post(
            f"/api/v1/webhooks/motive/{TOKEN}",
            content=body,
            headers={
                "X-KT-Webhook-Signature": _sig(body),
                "Content-Type": "application/json",
            },
        )
        assert r.status_code == 400


class TestMotiveEventProcessing:
    async def test_upsert_dedup_and_notify_once(self, db, test_user):
        """created -> updated for the same id yields ONE row, ONE notify."""
        from fleetmule_core.services import motive_safety_event_service as svc

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100010")
        integ = await _make_motive(db, carrier)

        ev, created = await svc.upsert_motive_safety_event(
            db, _payload(), integration_id=integ.id, client_id=carrier.id
        )
        assert created is True and ev is not None

        # Same event re-delivered as *_updated -> update, NOT a new row.
        p2 = _payload(action="driver_performance_event_updated")
        p2["coaching_status"] = "coachable"
        ev2, created2 = await svc.upsert_motive_safety_event(
            db, p2, integration_id=integ.id, client_id=carrier.id
        )
        assert created2 is False
        assert ev2.id == ev.id

        rows = (
            await db.exec(
                select(SafetyEvent).where(SafetyEvent.integration_id == integ.id)
            )
        ).all()
        assert len(rows) == 1, "must not duplicate the event"

    async def test_dedup_key_distinguishes_retry_from_update(self):
        from fleetmule_core.services import motive_safety_event_service as svc

        p = _payload()
        # Identical delivery -> identical key (retry suppressed)
        assert svc.build_dedup_key(p) == svc.build_dedup_key(dict(p))
        # Genuine update (new end_time) -> different key (not suppressed)
        p2 = dict(p)
        p2["end_time"] = "2026-07-30T01:28:59Z"
        assert svc.build_dedup_key(p) != svc.build_dedup_key(p2)

    async def test_driver_id_not_regressed_by_later_unmatched_delivery(
        self, db, test_user
    ):
        from fleetmule_core.services import motive_safety_event_service as svc

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100011")
        integ = await _make_motive(db, carrier)
        ev, _ = await svc.upsert_motive_safety_event(
            db, _payload(), integration_id=integ.id, client_id=carrier.id
        )
        ev.driver_id = 4242  # simulate a later backfill linking a driver
        db.add(ev)
        await db.flush()

        await svc.upsert_motive_safety_event(  # unmatched re-delivery
            db, _payload(), integration_id=integ.id, client_id=carrier.id
        )
        await db.refresh(ev)
        assert ev.driver_id == 4242, "must not blank an already-resolved driver"


class TestMotiveProviderIsolation:
    """Motive must never be routed into a Samsara code path.

    Each of these guards a real defect found during audit: the endpoint
    hardcoded get_samsara_service(), so a Motive integration would have
    called the Samsara API with a Motive credential.
    """

    async def test_media_urls_returns_404_for_motive_not_samsara_call(
        self, client, db, test_user, test_token
    ):
        from datetime import UTC, datetime

        from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100020")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)
        integ = await _make_motive(db, carrier)
        # media_urls holds camera_media IDS for Motive, not playable URLs.
        ev = SafetyEvent(
            client_id=carrier.id,
            integration_id=integ.id,
            external_event_id="777",
            event_state=SafetyEventState.needs_review,
            behavior_labels=["hard_brake"],
            event_time=datetime.now(UTC),
            created_at_source=datetime.now(UTC),
            media_urls=["321"],
        )
        await ev.save(db)

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/{ev.id}/media-urls",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        # Must NOT return the ids as if they were URLs.
        assert r.status_code == 404, r.text
        assert "Motive" in r.json()["detail"]

    async def test_sync_rejects_unknown_provider_instead_of_samsara_fallback(
        self, db, test_user
    ):
        """Samsara must be an explicit branch, never the else-fallback."""
        import inspect

        from src.api.v1.endpoints import integrations as mod

        src = inspect.getsource(mod.trigger_sync)
        assert "TelematicsProvider.samsara" in src, (
            "Samsara must be matched explicitly in /sync, otherwise a new "
            "provider silently falls into the Samsara path"
        )


class TestMotiveOAuthState:
    async def test_state_tamper_and_expiry_rejected(self):
        import time
        from unittest.mock import patch

        from src.utils.motive_sig import sign_state, verify_state

        key = "k" * 32
        st = sign_state({"carrier_id": 1}, key)
        assert verify_state(st, key)["carrier_id"] == 1
        assert verify_state(st, "j" * 32) is None  # wrong key
        assert verify_state(st[:-2] + "00", key) is None  # tampered sig
        with patch("time.time", return_value=time.time() + 3600):
            assert verify_state(st, key) is None  # expired


class TestMotiveVaultCredentials:
    """Motive OAuth apps are per-carrier and live in the credential vault
    (Settings -> Integrations -> Credentials, portal "motive_api").

    The vault is the single source of truth: credentials are read from it at
    use time rather than copied onto the integration row, so there is only
    ever one place to rotate them.
    """

    async def test_status_reports_no_credentials(
        self, client, db, test_user, test_token
    ):
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100030")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/motive/status",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert r.status_code == 200, r.text
        assert r.json()["credentials_saved"] is False

    async def test_status_reports_credentials_from_vault(
        self, client, db, test_user, test_token
    ):
        from fleetmule_core.models.credential import ClientCredential
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100031")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)
        await ClientCredential(
            client_id=carrier.id,
            portal_name="motive_api",
            username="VAULT_CLIENT_ID",
            password="VAULT_SECRET",
        ).save(db)

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/motive/status",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["credentials_saved"] is True
        # The credentials themselves must never travel to the client.
        assert "VAULT_SECRET" not in str(body)
        assert "VAULT_CLIENT_ID" not in str(body)

    async def test_authorize_url_blocked_without_credentials(
        self, client, db, test_user, test_token
    ):
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100032")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/motive/oauth/authorize-url",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        # 400 = no credentials; 503 = deployment has no REDIRECT_URI configured.
        assert r.status_code in (400, 503), r.text
        if r.status_code == 400:
            assert "Credentials" in r.json()["detail"]

    async def test_vault_resolver_skips_rejected_and_incomplete_rows(
        self, db, test_user
    ):
        from fleetmule_core.integrations.motive.credentials import (
            get_motive_credentials,
        )
        from fleetmule_core.models.credential import ClientCredential, CredentialStatus

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100033")

        # A rejected row must never be used…
        await ClientCredential(
            client_id=carrier.id,
            portal_name="motive_api",
            username="BAD_ID",
            password="BAD_SECRET",
            status=CredentialStatus.rejected,
        ).save(db)
        assert await get_motive_credentials(db, carrier.id) is None

        # …and a verified one is preferred once present.
        await ClientCredential(
            client_id=carrier.id,
            portal_name="motive_api",
            username="GOOD_ID",
            password="GOOD_SECRET",
            status=CredentialStatus.verified,
        ).save(db)
        creds = await get_motive_credentials(db, carrier.id)
        assert creds is not None
        assert creds.client_id == "GOOD_ID"
        assert creds.client_secret == "GOOD_SECRET"


class TestMotiveApiKeyIndependentOfOAuth:
    """The API key authenticates Motive's webhook-management endpoints, which
    do not accept OAuth tokens — so it is saved on entry regardless of whether
    authorisation has happened or whether registration then succeeds."""

    async def test_api_key_saved_without_oauth_and_when_registration_fails(
        self, client, db, test_user, test_token
    ):
        from unittest.mock import AsyncMock, patch

        from fleetmule_core.db.encryption import get_encryption_service
        from fleetmule_core.integrations.motive.motive_service import MotiveApiError
        from fleetmule_core.models.carrier_integration import (
            CarrierIntegration,
            TelematicsProvider,
        )
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
        from fleetmule_core.services import motive_credential_service
        from sqlmodel import select

        from src.settings.settings import get_settings
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100040")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)

        # No integration row, no OAuth — the key must still persist, and the
        # endpoint must report the failure rather than discarding it. The
        # deployment must have a REDIRECT_URI configured for the endpoint to
        # be reachable at all (otherwise it 503s before ever touching the key).
        with (
            patch.object(
                get_settings().motive, "redirect_uri", "https://app.example/cb"
            ),
            patch(
                "src.api.v1.endpoints.motive_oauth.get_motive_service"
            ) as mock_factory,
        ):
            svc = mock_factory.return_value
            svc.reconcile_webhook = AsyncMock(
                side_effect=MotiveApiError("Motive unreachable")
            )
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/motive/webhook/register",
                headers={"Authorization": f"Bearer {test_token}"},
                json={"api_key": "MY_MOTIVE_KEY"},
            )

        assert r.status_code == 200, r.text
        assert r.json()["webhook_registered"] is False

        row = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id,
                    CarrierIntegration.provider == TelematicsProvider.motive,
                )
            )
        ).first()
        assert row is not None, "integration row must be created to hold the key"
        stored = motive_credential_service.get_api_key(row, get_encryption_service())
        assert stored == "MY_MOTIVE_KEY", "key must survive a failed registration"
        # Stored encrypted, never plaintext.
        assert "MY_MOTIVE_KEY" not in str(row.settings)


class TestMotiveGuards:
    """Guards added after the P0/P1 audit."""

    async def test_generic_create_rejects_motive_provider(
        self, client, db, test_user, test_token
    ):
        """Motive rows must come from the OAuth flow. A generic create would
        make an inert row that blocks the real flow via uq_carrier_provider."""
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100050")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"provider": "motive", "api_token": "x"},
        )
        assert r.status_code == 400, r.text
        assert "connect flow" in r.json()["detail"].lower()

    async def test_webhook_dropped_when_feature_disabled(self, client, db, test_user):
        """With the flag off the receiver acks and drops — never 4xx, which
        would trigger Motive's ~7-hour retry ladder."""
        import json
        from unittest.mock import patch

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100051")
        await _make_motive(db, carrier)
        body = json.dumps(_payload()).encode()

        from src.settings.settings import get_settings

        settings = get_settings()
        with (
            patch.object(settings.motive, "enabled", False),
            patch(
                "src.api.v1.endpoints.webhook_motive.celery_app.send_task"
            ) as mock_send,
        ):
            r = await client.post(
                f"/api/v1/webhooks/motive/{TOKEN}",
                content=body,
                headers={
                    "X-KT-Webhook-Signature": _sig(body),
                    "Content-Type": "application/json",
                },
            )
        assert r.status_code == 200, r.text
        assert mock_send.call_count == 0, "must not process while disabled"
