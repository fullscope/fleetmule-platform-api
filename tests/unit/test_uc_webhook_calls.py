"""Unit tests for the Twilio voice webhook endpoints."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.v1.endpoints import uc_webhook_calls


def _make_mock_settings(
    twilio_auth_token: str = "",
    twilio_phone_number: str = "+15550000000",
    api_base_url: str = "https://api.example.com",
) -> MagicMock:
    """Create a mock settings object."""
    mock = MagicMock()
    mock.unifiedchat.twilio.auth_token = SecretStr(twilio_auth_token)
    mock.unifiedchat.twilio.phone_number = twilio_phone_number
    mock.API_BASE_URL = api_base_url
    return mock


# The endpoint delegates to src.utils.twilio_sig.validate_twilio_signature which
# calls get_settings() internally.  Patch in the *utility* module so the shared
# function sees our mock.
_SETTINGS_PATCH_TARGET = "src.utils.twilio_sig.get_settings"


@pytest.fixture
def fake_redis() -> AsyncMock:
    """Async Redis stub — empty presence set by default."""
    redis = AsyncMock()
    redis.zrangebyscore = AsyncMock(return_value=[])
    redis.zremrangebyscore = AsyncMock(return_value=0)
    redis.zadd = AsyncMock(return_value=1)
    redis.zrem = AsyncMock(return_value=1)
    return redis


@pytest.fixture
def client(fake_redis: AsyncMock) -> TestClient:
    app = FastAPI()
    app.include_router(uc_webhook_calls.router, prefix="/webhooks/calls")
    # The inbound-voice handler reads app.state.unifiedchat_redis to build the
    # <Dial><Client>…</Client></Dial> fan-out list. Tests don't spin up the
    # real Redis, so stub the presence query to return "no operators online"
    # — which exercises the voicemail-direct branch unless an individual test
    # overrides the return value.
    app.state.unifiedchat_redis = fake_redis
    return TestClient(app)


# ---------------------------------------------------------------------------
# Signature validation — tested once per endpoint
# ---------------------------------------------------------------------------


class TestTwilioSignatureValidation:
    """Twilio webhook signature guard fires consistently on all 4 routes."""

    @pytest.mark.parametrize(
        "path,form",
        [
            (
                "/webhooks/calls/voice",
                {"CallSid": "CAtest", "From": "+15551234567", "To": "+15550000000"},
            ),
            (
                "/webhooks/calls/voice/voicemail",
                {"CallSid": "CAtest", "DialCallStatus": "no-answer"},
            ),
            (
                "/webhooks/calls/voice/recorded",
                {"CallSid": "CAtest", "RecordingUrl": "https://twilio.com/rec/REx"},
            ),
            (
                "/webhooks/calls/status",
                {"CallSid": "CAtest", "CallStatus": "completed"},
            ),
        ],
    )
    def test_accepts_when_no_auth_token_configured(
        self, client: TestClient, path: str, form: dict
    ):
        """Dev-mode: empty unifiedchat.twilio.auth_token disables signature verification."""
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings(""),
            ),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(
                uc_webhook_calls,
                "settings",
                _make_mock_settings(""),
            ),
        ):
            resp = client.post(path, data=form)
        # 403 must NOT be returned; actual status depends on the endpoint logic
        assert resp.status_code != 403

    @pytest.mark.parametrize(
        "path,form",
        [
            (
                "/webhooks/calls/voice",
                {"CallSid": "CAtest", "From": "+15551234567", "To": "+15550000000"},
            ),
            (
                "/webhooks/calls/voice/voicemail",
                {"CallSid": "CAtest", "DialCallStatus": "no-answer"},
            ),
            (
                "/webhooks/calls/voice/recorded",
                {"CallSid": "CAtest", "RecordingUrl": "https://twilio.com/rec/REx"},
            ),
            (
                "/webhooks/calls/status",
                {"CallSid": "CAtest", "CallStatus": "completed"},
            ),
        ],
    )
    def test_rejects_when_signature_missing_and_token_set(
        self, client: TestClient, path: str, form: dict
    ):
        """Missing X-Twilio-Signature must yield 403 when auth token is set."""
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings("secret"),
            ),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(
                uc_webhook_calls,
                "settings",
                _make_mock_settings("secret"),
            ),
        ):
            resp = client.post(path, data=form)
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    @pytest.mark.parametrize(
        "path,form",
        [
            (
                "/webhooks/calls/voice",
                {"CallSid": "CAtest", "From": "+15551234567", "To": "+15550000000"},
            ),
            (
                "/webhooks/calls/voice/voicemail",
                {"CallSid": "CAtest", "DialCallStatus": "no-answer"},
            ),
            (
                "/webhooks/calls/voice/recorded",
                {"CallSid": "CAtest", "RecordingUrl": "https://twilio.com/rec/REx"},
            ),
            (
                "/webhooks/calls/status",
                {"CallSid": "CAtest", "CallStatus": "completed"},
            ),
        ],
    )
    def test_rejects_invalid_signature(self, client: TestClient, path: str, form: dict):
        """A garbage X-Twilio-Signature must yield 403."""
        celery_mock = MagicMock()
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=_make_mock_settings("secret"),
            ),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(
                uc_webhook_calls,
                "settings",
                _make_mock_settings("secret"),
            ),
        ):
            resp = client.post(
                path,
                data=form,
                headers={"X-Twilio-Signature": "totally-wrong"},
            )
        assert resp.status_code == 403
        celery_mock.send_task.assert_not_called()

    def test_accepts_valid_signature_on_voice(self, client: TestClient):
        """A correctly computed HMAC signature must pass validation on /voice."""
        from twilio.request_validator import RequestValidator

        token = "secret"
        url = "http://testserver/webhooks/calls/voice"
        form = {
            "CallSid": "CAtest",
            "From": "+15551234567",
            "To": "+15550000000",
            "CallStatus": "ringing",
            "Direction": "inbound",
        }
        signature = RequestValidator(token).compute_signature(url, form)

        celery_mock = MagicMock()
        settings_mock = _make_mock_settings(token)
        with (
            patch(
                _SETTINGS_PATCH_TARGET,
                return_value=settings_mock,
            ),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(uc_webhook_calls, "settings", settings_mock),
        ):
            resp = client.post(
                url,
                data=form,
                headers={"X-Twilio-Signature": signature},
            )
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# POST /voice — inbound PSTN call
# ---------------------------------------------------------------------------


class TestInboundVoiceCall:
    """Inbound PSTN call: From is a plain phone number."""

    def _post(self, client: TestClient, form: dict, celery_mock: MagicMock):
        settings_mock = _make_mock_settings(
            api_base_url="https://api.example.com",
            twilio_phone_number="+15550000000",
        )
        with (
            patch(_SETTINGS_PATCH_TARGET, return_value=settings_mock),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(uc_webhook_calls, "settings", settings_mock),
        ):
            return client.post("/webhooks/calls/voice", data=form)

    def test_inbound_ringing_enqueues_process_incoming_call(self, client: TestClient):
        """CallStatus=ringing → process_incoming_call task is sent."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAabc",
            "From": "+15551234567",
            "To": "+15550000000",
            "CallStatus": "ringing",
            "Direction": "inbound",
        }
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/xml")
        celery_mock.send_task.assert_called_once()
        task_name = celery_mock.send_task.call_args.args[0]
        assert task_name == "src.workers.tasks.uc_calls.process_incoming_call"
        sent_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert sent_payload["CallSid"] == "CAabc"
        assert sent_payload["From"] == "+15551234567"

    def test_inbound_ringing_returns_dial_client_twiml(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """When operators are online the TwiML fans out one <Client> per identity."""
        fake_redis.zrangebyscore.return_value = [
            "operator-1-aabbccdd",
            "operator-2-11223344",
        ]
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAabc",
            "From": "+15551234567",
            "To": "+15550000000",
            "CallStatus": "ringing",
            "Direction": "inbound",
        }
        resp = self._post(client, form, celery_mock)

        body = resp.text
        assert "<Dial" in body
        assert "<Client>operator-1-aabbccdd</Client>" in body
        assert "<Client>operator-2-11223344</Client>" in body

    def test_inbound_ringing_no_operators_goes_straight_to_voicemail(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """Empty presence set → skip <Dial>, prompt voicemail directly."""
        fake_redis.zrangebyscore.return_value = []
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAabc",
            "From": "+15551234567",
            "To": "+15550000000",
            "CallStatus": "ringing",
            "Direction": "inbound",
        }
        resp = self._post(client, form, celery_mock)

        body = resp.text
        assert "<Dial" not in body
        assert "<Record" in body

    def test_inbound_non_ringing_does_not_enqueue_incoming_call(
        self, client: TestClient
    ):
        """Non-ringing inbound status should not fire process_incoming_call."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAxyz",
            "From": "+15551234567",
            "To": "+15550000000",
            "CallStatus": "in-progress",
            "Direction": "inbound",
        }
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        celery_mock.send_task.assert_not_called()

    def test_outbound_in_progress_enqueues_process_call_status(
        self, client: TestClient
    ):
        """REST-API outbound, CallStatus=in-progress → process_call_status task."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAout",
            "From": "+15550000001",
            "To": "+15551234567",
            "CallStatus": "in-progress",
            "Direction": "outbound-api",
        }
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        celery_mock.send_task.assert_called_once()
        task_name = celery_mock.send_task.call_args.args[0]
        assert task_name == "src.workers.tasks.uc_calls.process_call_status"

    def test_voicemail_action_url_uses_api_base_url(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """The <Dial action> attribute must include the configured API base URL."""
        fake_redis.zrangebyscore.return_value = ["operator-1-aabbccdd"]
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAabc",
            "From": "+15551234567",
            "To": "+15550000000",
            "CallStatus": "ringing",
            "Direction": "inbound",
        }
        resp = self._post(client, form, celery_mock)

        body = resp.text
        assert (
            "https://api.example.com/api/v1/unifiedchat/webhooks/calls/voice/voicemail"
            in body
        )


# ---------------------------------------------------------------------------
# POST /voice — browser-SDK outbound call
# ---------------------------------------------------------------------------


class TestOutboundBrowserCall:
    """Browser SDK outbound: From starts with 'client:'."""

    def _post(
        self,
        client: TestClient,
        form: dict,
        celery_mock: MagicMock,
        twilio_phone: str = "+15550000000",
    ):
        settings_mock = _make_mock_settings(
            api_base_url="https://api.example.com",
            twilio_phone_number=twilio_phone,
        )
        with (
            patch(_SETTINGS_PATCH_TARGET, return_value=settings_mock),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(uc_webhook_calls, "settings", settings_mock),
        ):
            return client.post("/webhooks/calls/voice", data=form)

    def test_outbound_returns_dial_number_twiml(self, client: TestClient):
        """Browser-to-PSTN: response must have <Dial><Number> with the To number."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAbrw",
            "From": "client:fleetmule-operator",
            "To": "+15559876543",
            "CallStatus": "initiated",
        }
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/xml")
        body = resp.text
        assert "<Dial" in body
        assert "<Number>" in body
        assert "+15559876543" in body

    def test_outbound_uses_configured_caller_id(self, client: TestClient):
        """Dial callerId attribute must reflect unifiedchat.twilio.phone_number setting."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAbrw",
            "From": "client:fleetmule-operator",
            "To": "+15559876543",
            "CallStatus": "initiated",
        }
        resp = self._post(client, form, celery_mock, twilio_phone="+10000000001")

        body = resp.text
        assert "+10000000001" in body

    def test_outbound_does_not_enqueue_any_task(self, client: TestClient):
        """Browser outbound path must not trigger any Celery task."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAbrw",
            "From": "client:fleetmule-operator",
            "To": "+15559876543",
        }
        self._post(client, form, celery_mock)
        celery_mock.send_task.assert_not_called()

    def test_outbound_empty_to_returns_say_error(self, client: TestClient):
        """When To is missing/blank the response must contain a <Say> error."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAbrw",
            "From": "client:fleetmule-operator",
            "To": "",
        }
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        body = resp.text
        assert "<Say>" in body or "<Say " in body
        # Must not contain a real <Number> dial attempt
        assert "<Number>" not in body

    def test_outbound_whitespace_only_to_returns_say_error(self, client: TestClient):
        """Whitespace-only To must be treated the same as empty."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAbrw",
            "From": "client:fleetmule-operator",
            "To": "   ",
        }
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        body = resp.text
        assert "<Say>" in body or "<Say " in body
        assert "<Number>" not in body


# ---------------------------------------------------------------------------
# POST /voice/voicemail — fallback when no operator answered
# ---------------------------------------------------------------------------


class TestVoicemailFallback:
    """Dial action callback — fires when <Dial> finishes."""

    def _post(self, client: TestClient, form: dict, celery_mock: MagicMock):
        settings_mock = _make_mock_settings(api_base_url="https://api.example.com")
        with (
            patch(_SETTINGS_PATCH_TARGET, return_value=settings_mock),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(uc_webhook_calls, "settings", settings_mock),
        ):
            return client.post("/webhooks/calls/voice/voicemail", data=form)

    def test_no_answer_returns_say_and_record(self, client: TestClient):
        """DialCallStatus=no-answer → <Say> + <Record> TwiML."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAtest", "DialCallStatus": "no-answer"}
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        body = resp.text
        assert "<Say" in body
        assert "<Record" in body

    def test_busy_returns_say_and_record(self, client: TestClient):
        """DialCallStatus=busy → <Say> + <Record> TwiML."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAtest", "DialCallStatus": "busy"}
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        body = resp.text
        assert "<Say" in body
        assert "<Record" in body

    def test_failed_returns_say_and_record(self, client: TestClient):
        """DialCallStatus=failed → <Say> + <Record> TwiML."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAtest", "DialCallStatus": "failed"}
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        body = resp.text
        assert "<Say" in body
        assert "<Record" in body

    def test_completed_returns_hangup_only(self, client: TestClient):
        """DialCallStatus=completed means operator answered → just <Hangup>."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAtest", "DialCallStatus": "completed"}
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        body = resp.text
        assert "<Hangup" in body
        assert "<Say" not in body
        assert "<Record" not in body

    def test_no_answer_record_action_uses_api_base_url(self, client: TestClient):
        """<Record action> must point at the configured API base URL."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAtest", "DialCallStatus": "no-answer"}
        resp = self._post(client, form, celery_mock)

        body = resp.text
        assert (
            "https://api.example.com/api/v1/unifiedchat/webhooks/calls/voice/recorded"
            in body
        )

    def test_voicemail_does_not_enqueue_any_task(self, client: TestClient):
        """The voicemail endpoint itself must not dispatch any Celery tasks."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAtest", "DialCallStatus": "no-answer"}
        self._post(client, form, celery_mock)
        celery_mock.send_task.assert_not_called()


# ---------------------------------------------------------------------------
# POST /voice/recorded — recording callback
# ---------------------------------------------------------------------------


class TestRecordingCallback:
    """Twilio <Record action> callback fires after a voicemail is saved."""

    def _post(self, client: TestClient, form: dict, celery_mock: MagicMock):
        settings_mock = _make_mock_settings()
        with (
            patch(_SETTINGS_PATCH_TARGET, return_value=settings_mock),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(uc_webhook_calls, "settings", settings_mock),
        ):
            return client.post("/webhooks/calls/voice/recorded", data=form)

    def test_enqueues_process_call_recording(self, client: TestClient):
        """Should send process_call_recording task with the full payload."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CArec",
            "RecordingUrl": "https://api.twilio.com/2010-04-01/Accounts/AC/Recordings/RE",
            "RecordingDuration": "12",
        }
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        celery_mock.send_task.assert_called_once()
        task_name = celery_mock.send_task.call_args.args[0]
        assert task_name == "src.workers.tasks.uc_calls.process_call_recording"
        sent_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert sent_payload["CallSid"] == "CArec"
        assert "RecordingUrl" in sent_payload

    def test_returns_hangup_twiml(self, client: TestClient):
        """Response must be XML containing a <Hangup> verb."""
        celery_mock = MagicMock()
        form = {"CallSid": "CArec", "RecordingUrl": "https://twilio.com/rec/RE"}
        resp = self._post(client, form, celery_mock)

        assert resp.headers["content-type"].startswith("application/xml")
        assert "<Hangup" in resp.text

    def test_returns_xml_content_type(self, client: TestClient):
        """Content-Type must be application/xml."""
        celery_mock = MagicMock()
        form = {"CallSid": "CArec", "RecordingUrl": "https://twilio.com/rec/RE"}
        resp = self._post(client, form, celery_mock)

        assert "application/xml" in resp.headers["content-type"]


# ---------------------------------------------------------------------------
# POST /status — call status callback
# ---------------------------------------------------------------------------


class TestStatusCallback:
    """Twilio call status callback fires on every call lifecycle transition."""

    def _post(self, client: TestClient, form: dict, celery_mock: MagicMock):
        settings_mock = _make_mock_settings()
        with (
            patch(_SETTINGS_PATCH_TARGET, return_value=settings_mock),
            patch.object(uc_webhook_calls, "celery_app", celery_mock),
            patch.object(uc_webhook_calls, "settings", settings_mock),
        ):
            return client.post("/webhooks/calls/status", data=form)

    def test_enqueues_process_call_status(self, client: TestClient):
        """Should dispatch process_call_status with the full form payload."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAstat", "CallStatus": "completed"}
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        celery_mock.send_task.assert_called_once()
        task_name = celery_mock.send_task.call_args.args[0]
        assert task_name == "src.workers.tasks.uc_calls.process_call_status"
        sent_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        assert sent_payload["CallSid"] == "CAstat"
        assert sent_payload["CallStatus"] == "completed"

    def test_returns_ok_json(self, client: TestClient):
        """Response body must be JSON {"ok": True}."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAstat", "CallStatus": "ringing"}
        resp = self._post(client, form, celery_mock)

        assert resp.status_code == 200
        assert resp.json() == {"ok": True}

    def test_enqueues_once_per_request(self, client: TestClient):
        """Exactly one task must be sent per request — no duplicates."""
        celery_mock = MagicMock()
        form = {"CallSid": "CAstat", "CallStatus": "in-progress"}
        self._post(client, form, celery_mock)

        assert celery_mock.send_task.call_count == 1

    def test_full_payload_forwarded_to_task(self, client: TestClient):
        """All form fields must be present in the args forwarded to the task."""
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAstat",
            "CallStatus": "completed",
            "CallDuration": "42",
            "From": "+15551234567",
            "To": "+15550000000",
        }
        self._post(client, form, celery_mock)

        sent_payload = celery_mock.send_task.call_args.kwargs["args"][0]
        for key, value in form.items():
            assert sent_payload[key] == value
