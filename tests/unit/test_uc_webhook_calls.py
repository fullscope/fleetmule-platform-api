"""Unit tests for the Twilio voice webhook endpoints."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.v1.endpoints import uc_webhook_calls
from src.services.unifiedchat_service.calls import fanout as _fanout


@pytest.fixture(autouse=True)
def _no_inbox_token_lookup():
    """Default to "no custom inbox" so signature checks use the platform token.

    Inbox lookup hits the DB; the bare-bones test app stubs ``get_uc_db``
    with an ``AsyncMock`` and that doesn't behave like a real session.
    Patching the resolver to return ``None`` keeps the validator on the
    platform-token path the existing tests assert against.
    """
    with patch.object(
        uc_webhook_calls,
        "resolve_inbox_auth_token",
        # The real signature, so a call missing ``number_field`` fails here.
        autospec=True,
        return_value=None,
    ):
        yield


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


class _PresenceMap:
    """Routes Redis ``zrangebyscore`` by key so the /voice handler can
    consult the presence and busy sorted sets independently in tests.

    The two existing keys we care about are ``uc:voice:online`` (presence)
    and ``uc:voice:busy``. Tests mutate ``presence`` / ``busy`` directly to
    seed each set without worrying about the other.

    NB: this is plain ``def`` (not ``async``) so AsyncMock's side_effect
    handling treats the returned list as the resolved value — wrapping
    it in a coroutine here would require the caller to double-await.
    """

    def __init__(self) -> None:
        self.presence: list[str] = []
        self.busy: list[str] = []

    def __call__(self, key, *_args, **_kwargs) -> list[str]:
        decoded = key.decode() if isinstance(key, bytes) else key
        if decoded == "uc:voice:busy":
            return list(self.busy)
        return list(self.presence)


@pytest.fixture
def fake_redis() -> AsyncMock:
    """Async Redis stub — empty presence and busy sets by default.

    Use ``fake_redis.sets.presence`` / ``fake_redis.sets.busy`` to seed
    the two sorted-set views the /voice handler reads.

    Both ``zrangebyscore`` and ``zrevrangebyscore`` route through the
    same lookup — tests don't care about ordering since the production
    code's dedupe already encapsulates the "newest-first" policy.
    """
    sets = _PresenceMap()
    redis = AsyncMock()
    redis.sets = sets
    redis.zrangebyscore = AsyncMock(side_effect=sets)
    redis.zrevrangebyscore = AsyncMock(side_effect=sets)
    redis.zremrangebyscore = AsyncMock(return_value=0)
    redis.zadd = AsyncMock(return_value=1)
    redis.zrem = AsyncMock(return_value=1)
    return redis


_DEFAULT_INBOX_ID = 7


@pytest.fixture(autouse=True)
def _stub_inbox_lookup():
    """Stub the To→inbox lookup that scopes the /voice fan-out.

    The handler resolves which inbox owns the called number so it can
    filter the fan-out to identities registered for that inbox's
    Twilio account. Tests don't drive a real DB; this returns a stub
    primary inbox with id=_DEFAULT_INBOX_ID, so identities formatted
    as ``operator-{user}-7-{hex}`` are accepted into the fan-out.
    Tests that need a different inbox can patch over this.

    Also stubs the audience resolvers (called for primary-inbox calls
    to expand the fan-out to carriers that "own" the caller as a
    contact) to return empty lists by default — the AsyncMock DB
    override in the ``client`` fixture can't satisfy real queries, and
    most existing tests assert admin-only behavior anyway.
    """
    from fleetmule_core.models.uc_inbox import UcInboxType

    inbox = MagicMock()
    inbox.id = _DEFAULT_INBOX_ID
    inbox.type = UcInboxType.primary

    with (
        patch.object(
            uc_webhook_calls,
            "find_inbox_by_phone_number",
            new=AsyncMock(return_value=inbox),
        ),
        patch.object(
            _fanout,
            "find_carrier_ids_with_contact_phone",
            new=AsyncMock(return_value=[]),
        ),
        patch.object(
            _fanout,
            "find_inbox_ids_routing_through_primary_voice",
            new=AsyncMock(return_value=[]),
        ),
        # Every seeded identity's user is a member; the membership filter has
        # its own tests against a real database.
        patch.object(
            uc_webhook_calls,
            "drop_non_member_identities",
            new=AsyncMock(side_effect=lambda _db, identities: identities),
        ),
    ):
        yield


@pytest.fixture
def client(fake_redis: AsyncMock) -> TestClient:
    from src.api.deps import get_uc_db, get_uc_dispatcher

    app = FastAPI()
    app.include_router(uc_webhook_calls.router, prefix="/webhooks/calls")
    # The inbound-voice handler reads app.state.unifiedchat_redis to build the
    # <Dial><Client>…</Client></Dial> fan-out list. Tests don't spin up the
    # real Redis, so stub the presence query to return "no operators online"
    # — which exercises the voicemail-direct branch unless an individual test
    # overrides the return value.
    app.state.unifiedchat_redis = fake_redis
    # /voice client: branch needs DB + dispatcher to stamp the CallSid onto
    # the pre-created outgoing message. Tests don't drive a real DB; override
    # the deps with no-ops so the message lookup short-circuits to "not found"
    # (MessageId is omitted from the test forms anyway).
    app.dependency_overrides[get_uc_db] = lambda: AsyncMock()
    app.dependency_overrides[get_uc_dispatcher] = lambda: AsyncMock()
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
        fake_redis.sets.presence[:] = [
            "operator-1-7-aabbccdd",
            "operator-2-7-11223344",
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
        assert "<Client>operator-1-7-aabbccdd</Client>" in body
        assert "<Client>operator-2-7-11223344</Client>" in body

    def test_inbound_ringing_no_operators_goes_straight_to_voicemail(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """Empty presence set → skip <Dial>, prompt voicemail directly."""
        fake_redis.sets.presence.clear()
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

    def test_voicemail_action_url_uses_api_base_url(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """The <Dial action> attribute must include the configured API base URL."""
        fake_redis.sets.presence[:] = ["operator-1-7-aabbccdd"]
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

    def test_inbound_skips_busy_user_in_fanout(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """Operators whose user is in the busy set are excluded from <Dial>.

        User 1 is in another call on a different inbox, user 2 is free —
        the fan-out includes only user 2's identity.
        """
        fake_redis.sets.presence[:] = [
            "operator-1-7-aabbccdd",
            "operator-2-7-11223344",
        ]
        fake_redis.sets.busy[:] = ["operator-1-7-aabbccdd"]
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
        assert "<Client>operator-1-7-aabbccdd</Client>" not in body
        assert "<Client>operator-2-7-11223344</Client>" in body

    def test_non_members_neither_ring_nor_make_the_inbox_busy(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """A removed member's Device (or an identity naming an inbox its user
        never belonged to) is dropped before the fan-out: it does not ring,
        and being busy it cannot turn a voicemail into "all busy"."""
        fake_redis.sets.presence[:] = [
            "operator-1-7-aabbccdd",  # member
            "operator-9-7-forged00",  # not a member, busy
        ]
        fake_redis.sets.busy[:] = ["operator-9-7-forged00"]
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAabc",
            "From": "+15551234567",
            "To": "+15550000000",
            "CallStatus": "ringing",
            "Direction": "inbound",
        }
        with patch.object(
            uc_webhook_calls,
            "drop_non_member_identities",
            new=AsyncMock(
                side_effect=lambda _db, ids: [i for i in ids if "-9-" not in i]
            ),
        ):
            resp = self._post(client, form, celery_mock)
            body = resp.text
            assert "<Client>operator-1-7-aabbccdd</Client>" in body
            assert "operator-9-7-forged00" not in body

            fake_redis.sets.presence[:] = ["operator-9-7-forged00"]
            resp = self._post(client, form, celery_mock)

        body = resp.text
        assert "All operators are busy" not in body
        assert "<Record" in body

    def test_inbound_all_busy_returns_busy_say_and_hangup(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """When every online operator is busy → say "All operators are busy"
        and hang up, instead of dialing dead Devices or going to voicemail."""
        fake_redis.sets.presence[:] = [
            "operator-1-7-aabbccdd",
            "operator-2-7-11223344",
        ]
        fake_redis.sets.busy[:] = [
            "operator-1-7-aabbccdd",
            "operator-2-7-11223344",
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
        assert "All operators are busy" in body
        assert "<Hangup" in body
        assert "<Dial" not in body
        # Voicemail must not be offered when humans are simply on parallel
        # calls — the caller should retry, not leave a voicemail.
        assert "<Record" not in body

    def test_inbound_busy_lock_per_user_not_per_identity(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """Multi-tab scenario: a busy entry on *one* of user 1's identities
        must lock out *all* identities for user 1, since the user can only
        handle one call at a time regardless of which tab they're in."""
        fake_redis.sets.presence[:] = [
            "operator-1-7-tabA",
            "operator-1-7-tabB",
            "operator-2-7-other",
        ]
        # Only one tab reported busy, but both should be excluded.
        fake_redis.sets.busy[:] = ["operator-1-7-tabA"]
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
        assert "<Client>operator-1-7-tabA</Client>" not in body
        assert "<Client>operator-1-7-tabB</Client>" not in body
        assert "<Client>operator-2-7-other</Client>" in body

    def test_inbound_dedupes_fanout_to_one_leg_per_user(
        self, client: TestClient, fake_redis: AsyncMock
    ):
        """Each user contributes at most one <Client> leg to the fan-out.

        Admin (user 1) holds identities for both the called primary inbox (7)
        and a carrier inbox (99) that routes through primary's voice
        transport. Carrier user (user 2) has only the carrier inbox identity.
        Without dedup, admin's two legs cause cross-cancellation in Twilio
        when admin rejects — collapsing to one leg per user keeps each
        operator's reject scoped to their own leg.

        Admin's leg should be the carrier-inbox identity, not the primary
        one, so the operator rings on the same inbox the conversation will
        be recorded against (resolve_record_inbox redirects primary→carrier
        once the contact is claimed).
        """
        fake_redis.sets.presence[:] = [
            "operator-1-7-adminPri",  # admin on primary inbox
            "operator-1-99-adminCar",  # admin on carrier system-default inbox
            "operator-2-99-carrUser",  # carrier user on the same carrier inbox
        ]
        celery_mock = MagicMock()
        form = {
            "CallSid": "CAabc",
            "From": "+15551234567",
            "To": "+15550000000",
            "CallStatus": "ringing",
            "Direction": "inbound",
        }
        with (
            patch.object(
                _fanout,
                "find_carrier_ids_with_contact_phone",
                new=AsyncMock(return_value=[5]),
            ),
            patch.object(
                _fanout,
                "find_inbox_ids_routing_through_primary_voice",
                new=AsyncMock(return_value=[99]),
            ),
        ):
            resp = self._post(client, form, celery_mock)

        body = resp.text
        assert "<Client>operator-1-7-adminPri</Client>" not in body
        assert "<Client>operator-1-99-adminCar</Client>" in body
        assert "<Client>operator-2-99-carrUser</Client>" in body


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
