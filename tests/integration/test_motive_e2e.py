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

SECRET = "abcdefghij0123456789"
TOKEN = "routing-token-abc123"


def _core_namespaces_event_ids() -> bool:
    """True when installed fleetmule-core has the Motive mapping overhaul."""
    try:
        from fleetmule_core.services import motive_safety_event_service as s

        return (
            s.extract_external_event_id({"action": "speeding_event_created", "id": 777})
            == "spd:777"
        )
    except Exception:
        return False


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

    async def test_malformed_json_acked_not_retried(self, client, db, test_user):
        """The signature already proved this came from Motive, so an
        unparseable body is a shape we do not handle — not an error worth
        putting Motive into its ~7-hour retry ladder for identical bytes."""
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100005")
        await _make_motive(db, carrier)
        body = b"{not json"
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

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(b'["vehicle_location_updated"]', id="json-array"),
            # The form the docs actually print — not valid JSON at all.
            pytest.param(b"[vehicle_location_updated]", id="literal-docs-form"),
        ],
    )
    async def test_activation_probe_is_acked(self, client, db, test_user, body):
        """Motive probes this endpoint whenever a webhook is enabled or its
        URL/secret changes, and *only enables the webhook* if it sees
        200/201. The probe body is a bare array, not the object shape real
        deliveries use, so a 4xx here means no event is ever delivered."""
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot=f"71000{len(body):02d}")
        await _make_motive(db, carrier)
        with patch("src.api.v1.endpoints.webhook_motive.celery_app.send_task") as mock:
            r = await client.post(
                f"/api/v1/webhooks/motive/{TOKEN}",
                content=body,
                headers={
                    "X-KT-Webhook-Signature": _sig(body),
                    "Content-Type": "application/json",
                },
            )
        assert r.status_code == 200, (
            f"Motive would refuse to enable the webhook: {r.status_code}"
        )
        assert mock.call_count == 0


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

        # Through the worker's helper: core's ``build_dedup_key`` takes a
        # required ``integration_id`` from the release that scopes the key.
        from src.workers.tasks.motive_safety_event import _build_dedup_key

        def key(payload: dict) -> str:
            return _build_dedup_key(svc, payload, 1)

        p = _payload()
        # Identical delivery -> identical key (retry suppressed)
        assert key(p) == key(dict(p))
        # Genuine update (new end_time) -> different key (not suppressed)
        p2 = dict(p)
        p2["end_time"] = "2026-07-30T01:28:59Z"
        assert key(p) != key(p2)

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


@pytest.mark.skipif(
    not _core_namespaces_event_ids(),
    reason="requires fleetmule-core Motive mapping overhaul (merge core first)",
)
class TestMotivePayloadMapping:
    """Field-level mapping against the shapes Motive documents."""

    async def test_speeding_and_performance_event_ids_do_not_collide(
        self, db, test_user
    ):
        """Motive numbers each resource independently, so a speeding event
        and a performance event can share an integer id. Keyed on the id
        alone, the second silently overwrites the first — and because that
        looks like an update, it never notifies."""
        from fleetmule_core.models.safety_event import SafetyEvent
        from fleetmule_core.services import motive_safety_event_service as svc
        from sqlmodel import select

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100012")
        integ = await _make_motive(db, carrier)

        _, perf_created = await svc.upsert_motive_safety_event(
            db,
            _payload(event_id=777, action="driver_performance_event_created"),
            integration_id=integ.id,
            client_id=carrier.id,
        )
        _, speeding_created = await svc.upsert_motive_safety_event(
            db,
            {
                "action": "speeding_event_created",
                "id": 777,  # same integer, different Motive resource
                "type": "posted",
                "start_time": "2026-07-30T09:00:00Z",
                "max_over_speed_in_kph": 15.7,
                "max_posted_speed_limit_in_kph": 48.2802,
                "coaching_status": "pending_review",
            },
            integration_id=integ.id,
            client_id=carrier.id,
        )

        rows = (
            await db.exec(
                select(SafetyEvent).where(SafetyEvent.integration_id == integ.id)
            )
        ).all()
        assert len(rows) == 2, "one event overwrote the other"
        assert perf_created and speeding_created, "both must notify"

    async def test_performance_event_speed_converted_from_kph(self):
        """max_speed is documented in km/h; the column is mph."""
        from fleetmule_core.services import motive_safety_event_service as svc

        p = _payload()
        p["max_speed"] = 58.86
        mapped = svc.map_motive_event(p, integration_id=1, client_id=1, driver_id=None)
        assert mapped["speed_mph"] == pytest.approx(36.57, abs=0.01)

    async def test_speeding_event_records_speed_and_limit(self):
        from fleetmule_core.services import motive_safety_event_service as svc

        mapped = svc.map_motive_event(
            {
                "action": "speeding_event_created",
                "id": 9,
                "max_vehicle_speed": 63.996,
                "max_posted_speed_limit_in_kph": 48.2802,
                "start_lat": 43.03,
                "start_lon": -78.83,
            },
            integration_id=1,
            client_id=1,
            driver_id=None,
        )
        assert mapped["speed_mph"] == pytest.approx(39.77, abs=0.01)
        assert mapped["speed_limit_mph"] == pytest.approx(30.0, abs=0.01)
        # Speeding events carry start_lat/start_lon, not lat/lon.
        assert mapped["latitude"] == 43.03
        assert mapped["longitude"] == -78.83

    async def test_dashcam_video_urls_captured_and_nil_skipped(self):
        """camera_media carries real S3 links; absent angles arrive as the
        string "nil", which must not be stored as if it were a URL."""
        from fleetmule_core.services import motive_safety_event_service as svc

        p = _payload()
        p["camera_media"] = {
            "id": 321,
            "available": True,
            "downloadable_videos": {
                "dual_facing_enhanced_url": "https://s3.example/dual.mp4",
                "front_facing_plain_url": "https://s3.example/front.mp4",
                "front_facing_enhanced_url": "nil",
                "driver_facing_plain_url": None,
            },
            "downloadable_images": {"front_facing_jpg_url": "nil"},
        }
        mapped = svc.map_motive_event(p, integration_id=1, client_id=1, driver_id=None)
        assert mapped["media_urls"] == [
            "https://s3.example/dual.mp4",
            "https://s3.example/front.mp4",
        ]
        assert "321" not in (mapped["media_urls"] or [])

    async def test_aggregated_sub_event_media_collected(self):
        from fleetmule_core.services import motive_safety_event_service as svc

        p = _payload(action="driver_performance_event_updated")
        p["camera_media"] = {"id": 1, "available": False}
        p["sub_events"] = [
            {
                "type": "individual_lane_swerving",
                "camera_media": {
                    "id": 2,
                    "available": True,
                    "downloadable_videos": {
                        "front_facing_plain_url": "https://s3/x.mp4"
                    },
                },
            }
        ]
        mapped = svc.map_motive_event(p, integration_id=1, client_id=1, driver_id=None)
        assert mapped["media_urls"] == ["https://s3/x.mp4"]
        assert "individual_lane_swerving" in mapped["behavior_labels"]

    async def test_vehicle_number_stored_as_asset_name(self):
        """asset_name feeds the shared vehicle-assignment driver fallback."""
        from fleetmule_core.services import motive_safety_event_service as svc

        p = _payload()
        p["current_vehicle"] = {"id": 117800, "number": "Unit 42"}
        mapped = svc.map_motive_event(p, integration_id=1, client_id=1, driver_id=None)
        assert mapped["asset_name"] == "Unit 42"
        assert mapped["external_asset_id"] == "12"

    async def test_driver_resolved_by_name_when_unmapped(self, db, test_user):
        """A webhook can land before the daily driver sync has created the
        mapping. Motive nests the driver's name, so the event can still be
        attributed rather than waiting for a backfill."""
        from fleetmule_core.models.driver import Driver
        from fleetmule_core.services import motive_safety_event_service as svc

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100013")
        integ = await _make_motive(db, carrier)
        driver = Driver(
            client_id=carrier.id,
            first_name="John",
            last_name="Doe",
            status="active",
        )
        await driver.save(db)

        p = _payload()
        p["current_driver"] = {"id": 983335, "first_name": "john", "last_name": "doe"}
        ev, _ = await svc.upsert_motive_safety_event(
            db, p, integration_id=integ.id, client_id=carrier.id
        )
        assert ev.driver_id == driver.id

    async def test_ambiguous_driver_name_is_not_guessed(self, db, test_user):
        from fleetmule_core.models.driver import Driver
        from fleetmule_core.services import motive_safety_event_service as svc

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100014")
        integ = await _make_motive(db, carrier)
        for _ in range(2):
            d = Driver(
                client_id=carrier.id,
                first_name="John",
                last_name="Doe",
                status="active",
            )
            await d.save(db)

        p = _payload()
        p["current_driver"] = {"id": 1, "first_name": "John", "last_name": "Doe"}
        ev, _ = await svc.upsert_motive_safety_event(
            db, p, integration_id=integ.id, client_id=carrier.id
        )
        assert ev.driver_id is None, "a wrong attribution is worse than none"


class TestMotiveProviderIsolation:
    """Motive must never be routed into a Samsara code path.

    Each of these guards a real defect found during audit: the endpoint
    hardcoded get_samsara_service(), so a Motive integration would have
    called the Samsara API with a Motive credential.
    """

    async def _make_motive_event(self, db, carrier, integ, media_urls):
        from datetime import UTC, datetime

        from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState

        ev = SafetyEvent(
            client_id=carrier.id,
            integration_id=integ.id,
            external_event_id="dpe:777",
            event_state=SafetyEventState.needs_review,
            behavior_labels=["hard_brake"],
            event_time=datetime.now(UTC),
            created_at_source=datetime.now(UTC),
            media_urls=media_urls,
        )
        await ev.save(db)
        return ev

    async def test_media_urls_served_from_payload_without_calling_samsara(
        self, client, db, test_user, test_token
    ):
        """Motive delivers playable S3 links on the webhook itself, so they
        are served as stored. The refresh path must never run: it would hit
        Samsara with a Motive credential, and Motive documents no endpoint to
        re-mint a URL."""
        from unittest.mock import patch

        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100020")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)
        integ = await _make_motive(db, carrier)
        url = "https://keep-truckin-preview.s3.amazonaws.com/uploads/x/dual.mp4"
        ev = await self._make_motive_event(db, carrier, integ, [url])

        with patch("src.api.v1.endpoints.safety_events.get_samsara_service") as samsara:
            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/safety-events/{ev.id}/media-urls",
                headers={"Authorization": f"Bearer {test_token}"},
            )
        assert r.status_code == 200, r.text
        assert r.json()["media_urls"] == [url]
        assert samsara.call_count == 0, "must never reach the Samsara refresh path"

    async def test_media_urls_404_when_event_has_no_footage(
        self, client, db, test_user, test_token
    ):
        from unittest.mock import patch

        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100021")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)
        integ = await _make_motive(db, carrier)
        ev = await self._make_motive_event(db, carrier, integ, None)

        with patch("src.api.v1.endpoints.safety_events.get_samsara_service") as samsara:
            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/safety-events/{ev.id}/media-urls",
                headers={"Authorization": f"Bearer {test_token}"},
            )
        assert r.status_code == 404, r.text
        assert samsara.call_count == 0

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


class TestMotiveVaultCredentials:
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

    async def test_status_reports_api_key_as_credentials(
        self, client, db, test_user, test_token
    ):
        from fleetmule_core.db.encryption import get_encryption_service
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
        from fleetmule_core.services import motive_credential_service

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100031")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)
        integ = await _make_motive(db, carrier)
        motive_credential_service.store_api_key(
            integ, "FLEETMULE_API_KEY", get_encryption_service()
        )
        await integ.save(db)

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/motive/status",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["credentials_saved"] is True
        assert body["api_key_saved"] is True
        assert body["oauth_connected"] is True
        assert "FLEETMULE_API_KEY" not in str(body)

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
    async def test_api_key_saved_when_registration_fails(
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

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100040")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)

        with (
            patch(
                "src.api.v1.endpoints.motive_oauth.get_motive_service"
            ) as mock_factory,
        ):
            svc = mock_factory.return_value
            svc.fetch_company = AsyncMock(return_value={"id": 1, "name": "Acme"})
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
        # Secret must already be committed before Motive is called so the
        # enable-probe (a second HTTP request) does not 503 in prod/staging.
        assert motive_credential_service.get_webhook_secret(
            row, get_encryption_service()
        )

    async def test_api_key_saved_when_reconcile_raises_httpx(
        self, client, db, test_user, test_token
    ):
        """A Motive timeout must not 500 the request or drop the new key."""
        from unittest.mock import AsyncMock, patch

        import httpx
        from fleetmule_core.db.encryption import get_encryption_service
        from fleetmule_core.models.carrier_integration import (
            CarrierIntegration,
            TelematicsProvider,
        )
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
        from fleetmule_core.services import motive_credential_service
        from sqlmodel import select

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100042")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)

        with patch(
            "src.api.v1.endpoints.motive_oauth.get_motive_service"
        ) as mock_factory:
            svc = mock_factory.return_value
            svc.fetch_company = AsyncMock(return_value={"id": 1, "name": "Acme"})
            svc.reconcile_webhook = AsyncMock(
                side_effect=httpx.ConnectTimeout("timed out")
            )
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/motive/webhook/register",
                headers={"Authorization": f"Bearer {test_token}"},
                json={"api_key": "MY_MOTIVE_KEY"},
            )

        # The endpoint itself still only catches MotiveApiError; the compat
        # shim (and core) must wrap httpx so this path stays 200.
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
        assert row is not None
        stored = motive_credential_service.get_api_key(row, get_encryption_service())
        assert stored == "MY_MOTIVE_KEY"

    async def test_webhook_secret_is_committed_before_reconcile(
        self, client, db, test_user, test_token
    ):
        """The inbound Motive probe cannot see an uncommitted secret."""
        from unittest.mock import AsyncMock, patch

        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100043")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)
        seen: dict[str, str | None] = {}

        async def _reconcile(*_args, **_kwargs):
            row = (
                await db.exec(
                    select(CarrierIntegration).where(
                        CarrierIntegration.client_id == carrier.id,
                        CarrierIntegration.provider == TelematicsProvider.motive,
                    )
                )
            ).first()
            await db.refresh(row)
            seen["secret"] = motive_credential_service.get_webhook_secret(
                row, get_encryption_service()
            )
            return {
                "id": 99,
                "actions": ["driver_performance_event_created"],
                "enabled": True,
                "_action": "created",
            }

        with patch(
            "src.api.v1.endpoints.motive_oauth.get_motive_service"
        ) as mock_factory:
            svc = mock_factory.return_value
            svc.fetch_company = AsyncMock(return_value={"id": 1, "name": "Acme"})
            svc.reconcile_webhook = AsyncMock(side_effect=_reconcile)
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/motive/webhook/register",
                headers={"Authorization": f"Bearer {test_token}"},
                json={"api_key": "MY_MOTIVE_KEY"},
            )

        assert r.status_code == 200, r.text
        assert r.json()["webhook_registered"] is True
        assert seen["secret"] and len(seen["secret"]) == 20

    async def test_webhook_motive_left_disabled_is_not_reported_connected(
        self, client, db, test_user, test_token
    ):
        """Motive returns 2xx from the management API but leaves the webhook
        DISABLED when its verification probe cannot reach us. That delivers
        nothing, so it must never surface as a healthy integration."""
        from unittest.mock import AsyncMock, patch

        from fleetmule_core.models.carrier_integration import (
            CarrierIntegration,
            IntegrationStatus,
            TelematicsProvider,
        )
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
        from fleetmule_core.services import motive_credential_service
        from sqlmodel import select

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7100041")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)

        with (
            patch(
                "src.api.v1.endpoints.motive_oauth.get_motive_service"
            ) as mock_factory,
        ):
            svc = mock_factory.return_value
            svc.fetch_company = AsyncMock(return_value={"id": 1, "name": "Acme"})
            svc.reconcile_webhook = AsyncMock(
                return_value={
                    "id": 4242,
                    "url": "https://app.example/api/v1/webhooks/motive/tok",
                    "actions": ["driver_performance_event_created"],
                    "enabled": False,
                    "_action": "created",
                }
            )
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/motive/webhook/register",
                headers={"Authorization": f"Bearer {test_token}"},
                json={"api_key": "MY_MOTIVE_KEY"},
            )

        assert r.status_code == 200, r.text
        body = r.json()
        assert body["webhook_registered"] is False
        assert body["enabled"] is False

        row = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id,
                    CarrierIntegration.provider == TelematicsProvider.motive,
                )
            )
        ).first()
        assert row.status == IntegrationStatus.error
        assert "disabled" in (row.last_sync_error or "")
        # The status endpoint drives the UI badge — it must agree.
        from src.services.motive_compat import is_webhook_registered

        assert is_webhook_registered(row) is False


class TestMotiveGuards:
    """Guards added after the P0/P1 audit."""

    async def test_generic_create_rejects_motive_provider(
        self, client, db, test_user, test_token
    ):
        """Motive rows must come from webhook/register, not generic create."""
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
