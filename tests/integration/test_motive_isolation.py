"""Cross-tenant isolation: carrier A's Motive data must never reach carrier B."""

import hashlib
import hmac
import json

import pytest

from tests.integration.test_motive_e2e import SECRET, _make_motive, _payload


@pytest.fixture(autouse=True)
def _enabled():
    from unittest.mock import patch

    from src.settings.settings import get_settings

    with patch.object(get_settings().motive, "enabled", True):
        yield


class TestMotiveTenantIsolation:
    async def test_webhook_token_routes_only_to_owning_carrier(
        self, client, db, test_user
    ):
        """A signed delivery on carrier A's token must never create an event
        under carrier B."""
        from unittest.mock import patch

        from fleetmule_core.db.encryption import get_encryption_service
        from fleetmule_core.models.carrier_integration import (
            CarrierIntegration,
            TelematicsProvider,
        )
        from fleetmule_core.services import motive_credential_service
        from sqlmodel import select

        from tests.integration.test_integrations import _make_carrier

        a = await _make_carrier(db, test_user, usdot="7300001")
        b = await _make_carrier(db, test_user, usdot="7300002")
        enc = get_encryption_service()

        # Two carriers, two distinct routing tokens.
        rows = {}
        for name, carrier, tok in (("a", a, "tok-A"), ("b", b, "tok-B")):
            i = CarrierIntegration(
                client_id=carrier.id,
                provider=TelematicsProvider.motive,
                api_token_encrypted=enc.encrypt("t"),
                sync_interval_minutes=1440,
                motive_webhook_token=tok,
            )
            motive_credential_service.store_webhook_registration(
                i, webhook_id="1", webhook_secret=SECRET, encryption_svc=enc
            )
            await i.save(db)
            rows[name] = i

        body = json.dumps(_payload()).encode()
        sig = hmac.new(SECRET.encode(), body, hashlib.sha1).hexdigest()

        captured = {}

        def _cap(name, args=None, kwargs=None, **kw):
            captured.update(kwargs or {})

        with patch(
            "src.api.v1.endpoints.webhook_motive.celery_app.send_task", side_effect=_cap
        ):
            r = await client.post(
                "/api/v1/webhooks/motive/tok-A",
                content=body,
                headers={
                    "X-KT-Webhook-Signature": sig,
                    "Content-Type": "application/json",
                },
            )
        assert r.status_code == 200
        assert captured.get("integration_id") == rows["a"].id, (
            "routed to wrong carrier!"
        )
        assert captured.get("integration_id") != rows["b"].id

    async def test_carrier_b_secret_cannot_sign_for_carrier_a(
        self, client, db, test_user
    ):
        """Signing with a different carrier's secret must be rejected."""
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7300003")
        await _make_motive(db, carrier)

        body = json.dumps(_payload()).encode()
        other_secret = "zzzzzzzzzzzzzzzzzzzz"  # 20 chars, wrong value
        bad_sig = hmac.new(other_secret.encode(), body, hashlib.sha1).hexdigest()

        r = await client.post(
            "/api/v1/webhooks/motive/local-motive-test-token"
            if False
            else "/api/v1/webhooks/motive/routing-token-abc123",
            content=body,
            headers={
                "X-KT-Webhook-Signature": bad_sig,
                "Content-Type": "application/json",
            },
        )
        assert r.status_code == 403, "foreign secret must not authenticate"

    async def test_vault_credentials_do_not_cross_carriers(self, db, test_user):
        from fleetmule_core.integrations.motive.credentials import (
            get_motive_credentials,
        )
        from fleetmule_core.models.credential import ClientCredential

        from tests.integration.test_integrations import _make_carrier

        a = await _make_carrier(db, test_user, usdot="7300004")
        b = await _make_carrier(db, test_user, usdot="7300005")
        await ClientCredential(
            client_id=a.id,
            portal_name="motive_api",
            username="A_ID",
            password="A_SECRET",
        ).save(db)

        assert (await get_motive_credentials(db, a.id)).client_id == "A_ID"
        assert await get_motive_credentials(db, b.id) is None, "leaked across carriers!"
