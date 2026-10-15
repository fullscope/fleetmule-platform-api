"""Webhook hardening (ENG-1043).

Driven through the real app with the provider secrets unset (the test
environment skips signature checks), so what is exercised is what each route
does with a delivery once it is past them.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import ContentType, MessageType, UcMessage
from httpx import AsyncClient

from src.api.v1.endpoints.uc_webhook_calls import _operator_call_message
from src.services.unifiedchat_service.inbox_channels import set_channel_config
from src.utils.twilio_sig import (
    resolve_call_auth_token,
    resolve_inbox_auth_token,
    resolve_operator_auth_token,
)

PRIMARY_NUMBER = "+15550009999"
CARRIER_NUMBER = "+15550001111"
CARRIER_TOKEN = "carrier-own-auth-token"


# ---------------------------------------------------------------------------
# Twilio: which token signs an event
# ---------------------------------------------------------------------------


@pytest.fixture
async def inboxes(db):
    carrier = Client(name="Twilio Co", usdot_number="1043001", driver_count=0)
    await carrier.save(db)
    primary = UcInbox(
        name="Primary", type=UcInboxType.primary, phone_number=PRIMARY_NUMBER
    )
    await primary.save(db)
    custom = UcInbox(
        name="Carrier",
        type=UcInboxType.custom,
        carrier_id=carrier.id,
        phone_number=CARRIER_NUMBER,
    )
    set_channel_config(custom, "phone", {"twilio_auth_token": CARRIER_TOKEN})
    await custom.save(db)
    return primary, custom


class TestTwilioToken:
    async def test_an_event_to_the_primary_inbox_needs_the_platform_token(
        self, db, inboxes
    ):
        # The carrier's own number in From used to pick the carrier's token,
        # which the carrier knows, for an event processing delivers To primary.
        payload = {"To": PRIMARY_NUMBER, "From": CARRIER_NUMBER}
        assert await resolve_inbox_auth_token(db, payload, number_field="To") is None

    async def test_an_event_to_a_custom_inbox_needs_its_token(self, db, inboxes):
        payload = {"To": CARRIER_NUMBER, "From": "+15557770000"}
        token = await resolve_inbox_auth_token(db, payload, number_field="To")
        assert token == CARRIER_TOKEN

    async def test_a_browser_leg_is_signed_by_its_operator_inbox(self, db, inboxes):
        _, custom = inboxes
        token = await resolve_operator_auth_token(
            db, f"client:operator-7-{custom.id}-abc123"
        )
        assert token == CARRIER_TOKEN

    async def test_a_legacy_or_unknown_identity_uses_the_platform_token(
        self, db, inboxes
    ):
        assert await resolve_operator_auth_token(db, "client:operator-7-abc") is None
        assert (
            await resolve_operator_auth_token(db, "client:operator-7-999999-abc")
            is None
        )

    async def test_a_recording_callback_is_signed_by_its_calls_inbox(self, db, inboxes):
        _, custom = inboxes
        await _call_message(db, custom, source_id="CA-recorded")
        assert await resolve_call_auth_token(db, "CA-recorded") == CARRIER_TOKEN
        assert await resolve_call_auth_token(db, "CA-unknown") is None

    async def test_a_forged_sms_to_primary_is_refused(
        self, client: AsyncClient, db, inboxes
    ):
        from twilio.request_validator import RequestValidator

        from src.api.deps import get_uc_db
        from src.main import app

        async def _uc_db():
            yield db

        app.dependency_overrides[get_uc_db] = _uc_db

        url = "http://test/api/v1/unifiedchat/webhooks/sms"
        form = {"To": PRIMARY_NUMBER, "From": CARRIER_NUMBER, "Body": "hi"}
        signature = RequestValidator(CARRIER_TOKEN).compute_signature(url, form)
        with (
            patch("src.utils.twilio_sig.get_settings") as settings,
            patch(
                "src.api.v1.endpoints.uc_webhook_sms.celery_app.send_task"
            ) as send_task,
        ):
            settings.return_value.unifiedchat.twilio.auth_token.get_secret_value.return_value = "platform-token"
            resp = await client.post(
                url, data=form, headers={"X-Twilio-Signature": signature}
            )

        assert resp.status_code == 403
        send_task.assert_not_called()


# ---------------------------------------------------------------------------
# Twilio: the browser leg's MessageId
# ---------------------------------------------------------------------------


async def _call_message(db, inbox, *, source_id=None, content_type=None):
    contact = UcContact(name="Callee", phone_number="+15557770000", is_guest=True)
    contact.carrier_id = inbox.carrier_id
    await contact.save(db)
    conversation = UcConversation(
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=inbox.carrier_id,
        status="open",
        display_id=inbox.id * 100 + (contact.id or 0),
    )
    await conversation.save(db)
    message = UcMessage(
        conversation_id=conversation.id,
        inbox_id=inbox.id,
        carrier_id=inbox.carrier_id,
        content="Outgoing call",
        contact_id=contact.id,
        message_type=MessageType.outgoing,
        content_type=content_type or ContentType.voice_call,
        source_id=source_id,
    )
    await message.save(db)
    return message


class TestBrowserLegMessage:
    async def test_its_own_inbox_message_is_bound(self, db, inboxes):
        _, custom = inboxes
        message = await _call_message(db, custom)
        payload = {
            "From": f"client:operator-7-{custom.id}-abc",
            "MessageId": str(message.id),
            "CallSid": "CA-new",
        }
        assert (await _operator_call_message(db, payload)).id == message.id

    async def test_another_inboxs_message_is_refused(self, db, inboxes):
        primary, custom = inboxes
        theirs = await _call_message(db, primary)
        payload = {
            "From": f"client:operator-7-{custom.id}-abc",
            "MessageId": str(theirs.id),
            "CallSid": "CA-new",
        }
        assert await _operator_call_message(db, payload) is None

    async def test_a_message_bound_to_another_call_is_refused(self, db, inboxes):
        _, custom = inboxes
        message = await _call_message(db, custom, source_id="CA-earlier")
        payload = {
            "From": f"client:operator-7-{custom.id}-abc",
            "MessageId": str(message.id),
            "CallSid": "CA-new",
        }
        assert await _operator_call_message(db, payload) is None

    async def test_a_message_that_is_not_a_call_is_refused(self, db, inboxes):
        _, custom = inboxes
        message = await _call_message(db, custom, content_type=ContentType.text)
        payload = {
            "From": f"client:operator-7-{custom.id}-abc",
            "MessageId": str(message.id),
            "CallSid": "CA-new",
        }
        assert await _operator_call_message(db, payload) is None


# ---------------------------------------------------------------------------
# A body that does not parse is a 400, not a 500
# ---------------------------------------------------------------------------

_JSON_ROUTES = [
    "/api/v1/webhooks/checkr",
    "/api/v1/webhooks/tazworks",
    "/api/v1/webhooks/accusource",
    "/api/v1/webhooks/resend",
    "/api/v1/webhooks/agentphone/sms",
]


class TestMalformedJson:
    @pytest.mark.parametrize("route", _JSON_ROUTES)
    @pytest.mark.parametrize(
        "body", [b"{not json", b"\xff\xfe\x00", b"[1, 2]", b'"text"']
    )
    async def test_answers_400(self, client: AsyncClient, route, body):
        resp = await client.post(
            route, content=body, headers={"Content-Type": "application/json"}
        )
        assert resp.status_code == 400, resp.text

    async def test_checkr_with_null_data_is_received(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/webhooks/checkr",
            json={"type": "report.completed", "data": None},
        )
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# A repeated delivery does nothing
# ---------------------------------------------------------------------------


@pytest.fixture
async def screened_driver(db):
    carrier = Client(name="Screen Co", usdot_number="1043002", driver_count=0)
    await carrier.save(db)
    driver = Driver(
        client_id=carrier.id,
        first_name="Rae",
        last_name="Repeat",
        checkr_report_id="rpt_eng1043",
        status=DriverStatus.background_check,
    )
    await driver.save(db)
    return driver


_CHECKR_EVENT = {
    "id": "evt_eng1043",
    "type": "report.completed",
    "data": {"object": {"id": "rpt_eng1043", "result": "clear"}},
}


class TestRepeatDeliveries:
    async def test_checkr_notifies_once(self, client: AsyncClient, screened_driver):
        notify = AsyncMock()
        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            notify,
        ):
            first = await client.post("/api/v1/webhooks/checkr", json=_CHECKR_EVENT)
            again = await client.post("/api/v1/webhooks/checkr", json=_CHECKR_EVENT)

        assert first.status_code == again.status_code == 200
        notify.assert_awaited_once()

    async def test_checkr_retries_a_delivery_that_failed(
        self, client: AsyncClient, screened_driver
    ):
        failing = AsyncMock(side_effect=RuntimeError("provider down"))
        with (
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                failing,
            ),
            pytest.raises(RuntimeError),
        ):
            await client.post("/api/v1/webhooks/checkr", json=_CHECKR_EVENT)

        notify = AsyncMock()
        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            notify,
        ):
            retry = await client.post("/api/v1/webhooks/checkr", json=_CHECKR_EVENT)

        assert retry.status_code == 200
        notify.assert_awaited_once()

    async def test_tazworks_hands_off_once(self, client: AsyncClient):
        body = {
            "event": "order.completed",
            "resourceGuid": "g1",
            "resourcePath": "/clients/c1/orders/0f0f0f0f-1043-4000-8000-000000000001",
            "timestamp": 1_700_000_000,
        }
        with patch(
            "src.api.v1.endpoints.webhooks._process_tazworks_order_completed",
            AsyncMock(),
        ) as process:
            await client.post("/api/v1/webhooks/tazworks", json=body)
            await client.post("/api/v1/webhooks/tazworks", json=body)

        assert process.await_count == 1

    async def test_accusource_hands_off_once(self, client: AsyncClient):
        body = {"type": "final_report_ready", "payload": {"profile_id": "p1043"}}
        with patch(
            "src.api.v1.endpoints.webhooks._process_accusource_webhook", AsyncMock()
        ) as process:
            await client.post("/api/v1/webhooks/accusource", json=body)
            await client.post("/api/v1/webhooks/accusource", json=body)
            changed = {**body, "payload": {"profile_id": "p1043-2"}}
            await client.post("/api/v1/webhooks/accusource", json=changed)

        assert process.await_count == 2

    async def test_a_store_that_fails_processes_the_delivery(
        self, client: AsyncClient, screened_driver
    ):
        broken = AsyncMock()
        broken.set.side_effect = ConnectionError("down")
        notify = AsyncMock()
        with (
            patch("src.utils.webhook_replay._redis", return_value=broken),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                notify,
            ),
        ):
            resp = await client.post("/api/v1/webhooks/checkr", json=_CHECKR_EVENT)

        assert resp.status_code == 200
        notify.assert_awaited_once()


# ---------------------------------------------------------------------------
# Body size
# ---------------------------------------------------------------------------


class TestBodyLimit:
    async def test_a_declared_oversized_body_is_413(self, client: AsyncClient):
        from src.settings import get_settings

        limit = get_settings().WEBHOOK_MAX_BODY_BYTES
        resp = await client.post(
            "/api/v1/webhooks/checkr",
            content=b"{" + b" " * limit + b"}",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413

    async def test_an_undeclared_oversized_body_is_413(self, client: AsyncClient):
        from src.settings import get_settings

        limit = get_settings().WEBHOOK_MAX_BODY_BYTES

        async def chunks():
            yield b"{"
            for _ in range(limit // 65536 + 1):
                yield b" " * 65536
            yield b"}"

        resp = await client.post(
            "/api/v1/webhooks/checkr",
            content=chunks(),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413

    async def test_a_body_under_the_limit_reaches_the_route(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/webhooks/resend", content=json.dumps({"type": "x"}).encode()
        )
        assert resp.status_code == 200

    def test_every_webhook_router_is_capped(self):
        from fastapi.routing import APIRoute

        from src.main import app

        webhook_routes = [
            r
            for r in app.routes
            if isinstance(r, APIRoute)
            and ("/webhooks/" in r.path)
            and "POST" in r.methods
        ]
        assert len(webhook_routes) > 15
        uncapped = [
            r.path
            for r in webhook_routes
            if not any(
                getattr(d.call, "__qualname__", "").startswith("webhook_body_limit")
                for d in r.dependant.dependencies
            )
        ]
        assert uncapped == []


# ---------------------------------------------------------------------------
# Motive dedup key
# ---------------------------------------------------------------------------


class TestMotiveDedupKey:
    _EVENT = {"action": "speeding_event_created", "id": 7, "updated_at": "t"}

    def test_scoped_per_integration_at_the_current_pin(self):
        from fleetmule_core.services import motive_safety_event_service as svc

        from src.workers.tasks.motive_safety_event import _build_dedup_key

        assert _build_dedup_key(svc, self._EVENT, 1) != _build_dedup_key(
            svc, self._EVENT, 2
        )

    def test_passes_the_integration_to_a_core_that_takes_it(self):
        from src.workers.tasks.motive_safety_event import _build_dedup_key

        class NewCore:
            @staticmethod
            def build_dedup_key(payload, *, integration_id):
                return f"core:{integration_id}"

        assert _build_dedup_key(NewCore, self._EVENT, 5) == "core:5"
