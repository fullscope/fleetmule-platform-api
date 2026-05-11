"""Unit tests for Twilio voice webhook registration & provisioning.

Covers:
  - carrier_friendly_name / _build_url helpers
  - _ensure_twiml_app — find-or-create TwiML App (all branches)
  - _assign_twiml_app_to_number — phone number assignment (all branches)
  - register_call_webhook — async orchestrator
  - provision_voice_for_inbox — high-level inbox provisioner
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.unifiedchat_service.calls.initialize import (
    PRIMARY_FRIENDLY_NAME,
    _assign_twiml_app_to_number,
    _build_url,
    _ensure_twiml_app,
    carrier_friendly_name,
    provision_voice_for_inbox,
    register_call_webhook,
)

_MODULE = "src.services.unifiedchat_service.calls.initialize"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_app(
    sid: str = "AP123",
    friendly_name: str = "Test App",
    voice_url: str = "https://api.example.com/api/v1/unifiedchat/webhooks/calls/voice",
    voice_method: str = "POST",
    status_callback: str = "https://api.example.com/api/v1/unifiedchat/webhooks/calls/status",
    status_callback_method: str = "POST",
) -> MagicMock:
    """Return a fake Twilio application resource."""
    app = MagicMock()
    app.sid = sid
    app.friendly_name = friendly_name
    app.voice_url = voice_url
    app.voice_method = voice_method
    app.status_callback = status_callback
    app.status_callback_method = status_callback_method
    return app


def _make_number(
    sid: str = "PN123",
    phone_number: str = "+15550000000",
    voice_application_sid: str = "",
    voice_url: str = "",
    status_callback: str = "",
) -> MagicMock:
    """Return a fake Twilio incoming phone number resource."""
    num = MagicMock()
    num.sid = sid
    num.phone_number = phone_number
    num.voice_application_sid = voice_application_sid
    num.voice_url = voice_url
    num.status_callback = status_callback
    return num


# ---------------------------------------------------------------------------
# TestHelpers
# ---------------------------------------------------------------------------


class TestHelpers:
    """Tests for small pure helpers."""

    def test_carrier_friendly_name(self):
        assert carrier_friendly_name(42, "prod") == "Fleetmule Carrier 42 Voice"

    def test_carrier_friendly_name_zero(self):
        assert carrier_friendly_name(0, "prod") == "Fleetmule Carrier 0 Voice"

    def test_carrier_friendly_name_non_prod_suffixes_env(self):
        assert carrier_friendly_name(42, "dev") == "Fleetmule Carrier 42 Voice (dev)"

    def test_carrier_friendly_name_staging(self):
        assert (
            carrier_friendly_name(7, "staging") == "Fleetmule Carrier 7 Voice (staging)"
        )

    def test_build_url_strips_trailing_slash(self):
        result = _build_url("https://api.example.com/", "/api/v1/path")
        assert result == "https://api.example.com/api/v1/path"

    def test_build_url_no_trailing_slash(self):
        result = _build_url("https://api.example.com", "/api/v1/path")
        assert result == "https://api.example.com/api/v1/path"

    def test_build_url_multiple_trailing_slashes(self):
        result = _build_url("https://api.example.com///", "/api/v1/path")
        assert result == "https://api.example.com/api/v1/path"


# ---------------------------------------------------------------------------
# TestEnsureTwimlApp
# ---------------------------------------------------------------------------


VOICE_URL = "https://api.example.com/api/v1/unifiedchat/webhooks/calls/voice"
STATUS_URL = "https://api.example.com/api/v1/unifiedchat/webhooks/calls/status"
FRIENDLY_NAME = "Fleetmule Platform Voice"


class TestEnsureTwimlApp:
    """Tests for _ensure_twiml_app — sync, no async needed."""

    def test_fetch_by_known_sid(self):
        """When known_sid is provided and fetch succeeds, returns existing app's SID."""
        existing_app = _make_app(sid="AP_EXISTING", friendly_name=FRIENDLY_NAME)
        client = MagicMock()
        client.applications.return_value.fetch.return_value = existing_app
        # Urls already match so no update path will trigger
        existing_app.voice_url = VOICE_URL
        existing_app.status_callback = STATUS_URL
        existing_app.voice_method = "POST"
        existing_app.status_callback_method = "POST"

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid="AP_EXISTING"
        )

        assert result == "AP_EXISTING"
        client.applications.return_value.fetch.assert_called_once()
        # Should not have fallen back to list
        client.applications.list.assert_not_called()

    def test_known_sid_friendly_name_mismatch_falls_back_to_list(self):
        """A stale stored SID points at an app from another env (different
        friendly_name) — must be ignored so we don't update prod's TwiML
        URLs from a non-prod run."""
        # Fetched app has prod's name; we expect the dev-suffixed name.
        prod_app = _make_app(sid="AP_PROD", friendly_name=FRIENDLY_NAME)
        dev_friendly = f"{FRIENDLY_NAME} (dev)"
        dev_app = _make_app(
            sid="AP_DEV",
            friendly_name=dev_friendly,
            voice_url=VOICE_URL,
            status_callback=STATUS_URL,
        )
        client = MagicMock()
        client.applications.return_value.fetch.return_value = prod_app
        client.applications.list.return_value = [dev_app]

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, dev_friendly, known_sid="AP_PROD"
        )

        assert result == "AP_DEV"
        client.applications.list.assert_called_once()

    def test_known_sid_fetch_fails_falls_back_to_list(self):
        """When fetch raises an exception, falls back to list search."""
        fallback_app = _make_app(
            sid="AP_FALLBACK",
            friendly_name=FRIENDLY_NAME,
            voice_url=VOICE_URL,
            status_callback=STATUS_URL,
        )
        client = MagicMock()
        client.applications.return_value.fetch.side_effect = Exception("not found")
        client.applications.list.return_value = [fallback_app]

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid="AP_MISSING"
        )

        assert result == "AP_FALLBACK"
        client.applications.list.assert_called_once()

    def test_find_by_friendly_name(self):
        """No known_sid — finds app by matching friendly name in list."""
        app = _make_app(
            sid="AP_LISTED",
            friendly_name=FRIENDLY_NAME,
            voice_url=VOICE_URL,
            status_callback=STATUS_URL,
        )
        client = MagicMock()
        client.applications.list.return_value = [app]

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid=None
        )

        assert result == "AP_LISTED"

    def test_skips_apps_with_non_matching_friendly_name(self):
        """List contains apps but none match the exact friendly name — creates new."""
        other_app = _make_app(sid="AP_OTHER", friendly_name="Some Other App")
        new_app = _make_app(sid="AP_NEW")
        client = MagicMock()
        client.applications.list.return_value = [other_app]
        client.applications.create.return_value = new_app

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid=None
        )

        assert result == "AP_NEW"
        client.applications.create.assert_called_once()

    def test_creates_new_app_when_none_found(self):
        """No match anywhere — creates a new TwiML App and returns its SID."""
        created_app = _make_app(sid="AP_CREATED")
        client = MagicMock()
        client.applications.list.return_value = []
        client.applications.create.return_value = created_app

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid=None
        )

        assert result == "AP_CREATED"
        client.applications.create.assert_called_once_with(
            friendly_name=FRIENDLY_NAME,
            voice_url=VOICE_URL,
            voice_method="POST",
            status_callback=STATUS_URL,
            status_callback_method="POST",
        )

    def test_updates_existing_app_when_urls_mismatch(self):
        """Found app has wrong voice_url — updates it and returns updated SID."""
        stale_app = _make_app(
            sid="AP_STALE",
            friendly_name=FRIENDLY_NAME,
            voice_url="https://old.example.com/voice",
            status_callback=STATUS_URL,
        )
        updated_app = _make_app(sid="AP_STALE")
        client = MagicMock()
        client.applications.list.return_value = [stale_app]
        client.applications.return_value.update.return_value = updated_app

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid=None
        )

        assert result == "AP_STALE"
        client.applications.return_value.update.assert_called_once_with(
            voice_url=VOICE_URL,
            voice_method="POST",
            status_callback=STATUS_URL,
            status_callback_method="POST",
        )

    def test_updates_existing_app_when_status_url_mismatch(self):
        """Found app has wrong status_callback — updates it."""
        stale_app = _make_app(
            sid="AP_STALE2",
            friendly_name=FRIENDLY_NAME,
            voice_url=VOICE_URL,
            status_callback="https://old.example.com/status",
        )
        updated_app = _make_app(sid="AP_STALE2")
        client = MagicMock()
        client.applications.list.return_value = [stale_app]
        client.applications.return_value.update.return_value = updated_app

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid=None
        )

        assert result == "AP_STALE2"
        client.applications.return_value.update.assert_called_once()

    def test_returns_existing_when_urls_match(self):
        """Found app has correct URLs — returns as-is, no update call."""
        existing = _make_app(
            sid="AP_OK",
            friendly_name=FRIENDLY_NAME,
            voice_url=VOICE_URL,
            voice_method="POST",
            status_callback=STATUS_URL,
            status_callback_method="POST",
        )
        client = MagicMock()
        client.applications.list.return_value = [existing]

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid=None
        )

        assert result == "AP_OK"
        client.applications.return_value.update.assert_not_called()

    def test_voice_method_none_treated_as_post(self):
        """app.voice_method = None is treated as 'POST' for the match check."""
        existing = _make_app(
            sid="AP_NM",
            friendly_name=FRIENDLY_NAME,
            voice_url=VOICE_URL,
            voice_method=None,
            status_callback=STATUS_URL,
            status_callback_method=None,
        )
        client = MagicMock()
        client.applications.list.return_value = [existing]

        result = _ensure_twiml_app(
            client, VOICE_URL, STATUS_URL, FRIENDLY_NAME, known_sid=None
        )

        # None method is normalised to POST so URLs match → no update
        assert result == "AP_NM"
        client.applications.return_value.update.assert_not_called()


# ---------------------------------------------------------------------------
# TestAssignTwimlAppToNumber
# ---------------------------------------------------------------------------


class TestAssignTwimlAppToNumber:
    """Tests for _assign_twiml_app_to_number — sync, no async needed."""

    def test_no_matching_phone_number(self):
        """Empty list from Twilio → early return, update never called."""
        client = MagicMock()
        client.incoming_phone_numbers.list.return_value = []

        _assign_twiml_app_to_number(client, "+15550000000", "AP_XYZ")

        client.incoming_phone_numbers.return_value.update.assert_not_called()

    def test_already_assigned_and_clean(self):
        """Correct app_sid + no stale URLs → early return, update never called."""
        number = _make_number(
            sid="PN_CLEAN",
            voice_application_sid="AP_XYZ",
            voice_url="",
            status_callback="",
        )
        client = MagicMock()
        client.incoming_phone_numbers.list.return_value = [number]

        _assign_twiml_app_to_number(client, "+15550000000", "AP_XYZ")

        client.incoming_phone_numbers.return_value.update.assert_not_called()

    def test_assigns_and_clears_stale_urls_when_wrong_app_sid(self):
        """Different app_sid → update is called to assign the correct one."""
        number = _make_number(
            sid="PN_REASSIGN",
            voice_application_sid="AP_OLD",
            voice_url="",
            status_callback="",
        )
        client = MagicMock()
        client.incoming_phone_numbers.list.return_value = [number]
        client.incoming_phone_numbers.return_value.update.return_value = MagicMock(
            sid="PN_REASSIGN"
        )

        _assign_twiml_app_to_number(client, "+15550000000", "AP_NEW")

        client.incoming_phone_numbers.return_value.update.assert_called_once_with(
            voice_application_sid="AP_NEW",
            voice_url="",
            status_callback="",
        )

    def test_assigns_and_clears_stale_voice_url(self):
        """Already correct app_sid but stale voice_url → update clears it."""
        number = _make_number(
            sid="PN_STALE",
            voice_application_sid="AP_XYZ",
            voice_url="https://old-webhook.example.com/voice",
            status_callback="",
        )
        client = MagicMock()
        client.incoming_phone_numbers.list.return_value = [number]
        client.incoming_phone_numbers.return_value.update.return_value = MagicMock(
            sid="PN_STALE"
        )

        _assign_twiml_app_to_number(client, "+15550000000", "AP_XYZ")

        client.incoming_phone_numbers.return_value.update.assert_called_once_with(
            voice_application_sid="AP_XYZ",
            voice_url="",
            status_callback="",
        )

    def test_assigns_and_clears_stale_status_callback(self):
        """Already correct app_sid but stale status_callback → update clears it."""
        number = _make_number(
            sid="PN_STATUS",
            voice_application_sid="AP_XYZ",
            voice_url="",
            status_callback="https://old-webhook.example.com/status",
        )
        client = MagicMock()
        client.incoming_phone_numbers.list.return_value = [number]
        client.incoming_phone_numbers.return_value.update.return_value = MagicMock(
            sid="PN_STATUS"
        )

        _assign_twiml_app_to_number(client, "+15550000000", "AP_XYZ")

        client.incoming_phone_numbers.return_value.update.assert_called_once()


# ---------------------------------------------------------------------------
# TestRegisterCallWebhook
# ---------------------------------------------------------------------------


class TestRegisterCallWebhook:
    """Tests for register_call_webhook — async function wrapping sync provisioning."""

    @pytest.mark.asyncio
    async def test_successful_registration(self):
        """Returns the resolved TwiML App SID on success."""
        client = MagicMock()

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            patch(f"{_MODULE}._ensure_twiml_app", return_value="AP_SUCCESS"),
            patch(f"{_MODULE}._assign_twiml_app_to_number"),
        ):
            result = await register_call_webhook(
                client=client,
                base_url="https://api.example.com",
                phone_number="+15550000000",
                friendly_name=PRIMARY_FRIENDLY_NAME,
            )

        assert result == "AP_SUCCESS"

    @pytest.mark.asyncio
    async def test_successful_registration_passes_known_sid(self):
        """known_twiml_app_sid is forwarded to _ensure_twiml_app."""
        client = MagicMock()
        ensure_mock = MagicMock(return_value="AP_KNOWN")
        assign_mock = MagicMock()

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            patch(f"{_MODULE}._ensure_twiml_app", ensure_mock),
            patch(f"{_MODULE}._assign_twiml_app_to_number", assign_mock),
        ):
            result = await register_call_webhook(
                client=client,
                base_url="https://api.example.com",
                phone_number="+15550000000",
                friendly_name=PRIMARY_FRIENDLY_NAME,
                known_twiml_app_sid="AP_KNOWN",
            )

        assert result == "AP_KNOWN"
        call_kwargs = ensure_mock.call_args
        assert call_kwargs.args[4] == "AP_KNOWN"

    @pytest.mark.asyncio
    async def test_returns_none_on_ensure_failure(self):
        """When _ensure_twiml_app returns None, returns None without calling assign."""
        client = MagicMock()
        assign_mock = MagicMock()

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            patch(f"{_MODULE}._ensure_twiml_app", return_value=None),
            patch(f"{_MODULE}._assign_twiml_app_to_number", assign_mock),
        ):
            result = await register_call_webhook(
                client=client,
                base_url="https://api.example.com",
                phone_number="+15550000000",
                friendly_name=PRIMARY_FRIENDLY_NAME,
            )

        assert result is None
        assign_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_none_on_exception(self):
        """When to_thread raises, the exception is caught and None is returned."""
        client = MagicMock()

        with patch(
            f"{_MODULE}.asyncio.to_thread",
            side_effect=RuntimeError("twilio exploded"),
        ):
            result = await register_call_webhook(
                client=client,
                base_url="https://api.example.com",
                phone_number="+15550000000",
                friendly_name=PRIMARY_FRIENDLY_NAME,
            )

        assert result is None

    @pytest.mark.asyncio
    async def test_builds_correct_webhook_urls(self):
        """Voice and status webhook URLs are constructed from base_url."""
        client = MagicMock()
        captured_urls: dict = {}

        def fake_ensure(c, voice_url, status_url, fn, sid):
            captured_urls["voice"] = voice_url
            captured_urls["status"] = status_url
            return "AP_URL_CHECK"

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            patch(f"{_MODULE}._ensure_twiml_app", side_effect=fake_ensure),
            patch(f"{_MODULE}._assign_twiml_app_to_number"),
        ):
            await register_call_webhook(
                client=client,
                base_url="https://api.example.com/",
                phone_number="+15550000000",
                friendly_name=PRIMARY_FRIENDLY_NAME,
            )

        assert (
            captured_urls["voice"]
            == "https://api.example.com/api/v1/unifiedchat/webhooks/calls/voice"
        )
        assert (
            captured_urls["status"]
            == "https://api.example.com/api/v1/unifiedchat/webhooks/calls/status"
        )


# ---------------------------------------------------------------------------
# TestProvisionVoiceForInbox
# ---------------------------------------------------------------------------


def _make_inbox(
    inbox_id: int = 1,
    phone_number: str | None = "+15550000000",
    inbox_type: str = "custom",
    carrier_id: int | None = 10,
    twiml_app_sid: str | None = None,
) -> MagicMock:
    """Return a lightweight mock UcInbox."""
    from fleetmule_core.models.uc_inbox import UcInboxType

    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.phone_number = phone_number
    inbox.type = UcInboxType.primary if inbox_type == "primary" else UcInboxType.custom
    inbox.carrier_id = carrier_id
    inbox.twiml_app_sid = twiml_app_sid
    inbox.save = AsyncMock()
    return inbox


class TestProvisionVoiceForInbox:
    """Tests for provision_voice_for_inbox — async high-level provisioner."""

    @pytest.mark.asyncio
    async def test_skips_when_no_phone_number(self):
        """inbox.phone_number is falsy → early return, no Twilio calls."""
        inbox = _make_inbox(phone_number=None)
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"

        with patch(f"{_MODULE}.build_twilio_client") as mock_build:
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        mock_build.assert_not_called()
        inbox.save.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_when_phone_number_is_empty_string(self):
        """Empty string phone_number is falsy → early return."""
        inbox = _make_inbox(phone_number="")
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"

        with patch(f"{_MODULE}.build_twilio_client") as mock_build:
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        mock_build.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_when_custom_inbox_no_carrier_id(self):
        """inbox.type is custom with carrier_id=None → early return."""
        inbox = _make_inbox(inbox_type="custom", carrier_id=None)
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"

        with patch(f"{_MODULE}.build_twilio_client") as mock_build:
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        mock_build.assert_not_called()
        inbox.save.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_when_twilio_not_configured(self):
        """build_twilio_client returns None → early return, no provisioning."""
        inbox = _make_inbox(inbox_type="primary", carrier_id=None)
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"

        with (
            patch(f"{_MODULE}.build_twilio_client", return_value=None),
            patch(f"{_MODULE}.register_call_webhook") as mock_register,
        ):
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        mock_register.assert_not_called()
        inbox.save.assert_not_called()

    @pytest.mark.asyncio
    async def test_primary_inbox_uses_primary_friendly_name(self):
        """inbox.type=primary → uses PRIMARY_FRIENDLY_NAME constant."""
        inbox = _make_inbox(inbox_type="primary", carrier_id=None, twiml_app_sid=None)
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"
        mock_client = MagicMock()
        captured: dict = {}

        async def fake_register(**kwargs):
            captured["friendly_name"] = kwargs["friendly_name"]
            return "AP_PRIMARY"

        with (
            patch(f"{_MODULE}.build_twilio_client", return_value=mock_client),
            patch(f"{_MODULE}.register_call_webhook", side_effect=fake_register),
        ):
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        assert captured["friendly_name"] == PRIMARY_FRIENDLY_NAME

    @pytest.mark.asyncio
    async def test_custom_inbox_uses_carrier_friendly_name(self):
        """inbox.type=custom with carrier_id → uses carrier-specific friendly name."""
        inbox = _make_inbox(inbox_type="custom", carrier_id=42, twiml_app_sid=None)
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"
        mock_client = MagicMock()
        captured: dict = {}

        async def fake_register(**kwargs):
            captured["friendly_name"] = kwargs["friendly_name"]
            return "AP_CARRIER"

        # Custom inboxes resolve their Twilio client from per-inbox creds,
        # not from settings — patch the inbox-scoped builder instead of
        # build_twilio_client (which only fires for primary inboxes now).
        with (
            patch(f"{_MODULE}._build_inbox_twilio_client", return_value=mock_client),
            patch(f"{_MODULE}.register_call_webhook", side_effect=fake_register),
            patch(f"{_MODULE}.register_sms_webhook", new_callable=AsyncMock),
        ):
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        assert captured["friendly_name"] == "Fleetmule Carrier 42 Voice"

    @pytest.mark.asyncio
    async def test_saves_new_twiml_app_sid(self):
        """sid returned differs from inbox.twiml_app_sid → saves inbox."""
        inbox = _make_inbox(
            inbox_type="primary", carrier_id=None, twiml_app_sid="AP_OLD"
        )
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"
        mock_client = MagicMock()

        with (
            patch(f"{_MODULE}.build_twilio_client", return_value=mock_client),
            patch(
                f"{_MODULE}.register_call_webhook", new_callable=AsyncMock
            ) as mock_register,
            patch(
                f"{_MODULE}.register_voice_intelligence_service",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(f"{_MODULE}.register_sms_webhook", new_callable=AsyncMock),
        ):
            mock_register.return_value = "AP_NEW"
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        assert inbox.twiml_app_sid == "AP_NEW"
        inbox.save.assert_called_once_with(db)

    @pytest.mark.asyncio
    async def test_does_not_save_when_sid_unchanged(self):
        """sid returned equals current inbox.twiml_app_sid → no save call."""
        inbox = _make_inbox(
            inbox_type="primary", carrier_id=None, twiml_app_sid="AP_SAME"
        )
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"
        mock_client = MagicMock()

        with (
            patch(f"{_MODULE}.build_twilio_client", return_value=mock_client),
            patch(
                f"{_MODULE}.register_call_webhook", new_callable=AsyncMock
            ) as mock_register,
            patch(
                f"{_MODULE}.register_voice_intelligence_service",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(f"{_MODULE}.register_sms_webhook", new_callable=AsyncMock),
        ):
            mock_register.return_value = "AP_SAME"
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        inbox.save.assert_not_called()

    @pytest.mark.asyncio
    async def test_does_not_save_when_sid_is_none(self):
        """register_call_webhook returns None (failure) → no save call."""
        inbox = _make_inbox(inbox_type="primary", carrier_id=None, twiml_app_sid=None)
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"
        mock_client = MagicMock()

        with (
            patch(f"{_MODULE}.build_twilio_client", return_value=mock_client),
            patch(
                f"{_MODULE}.register_call_webhook", new_callable=AsyncMock
            ) as mock_register,
            patch(
                f"{_MODULE}.register_voice_intelligence_service",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(f"{_MODULE}.register_sms_webhook", new_callable=AsyncMock),
        ):
            mock_register.return_value = None
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        inbox.save.assert_not_called()

    @pytest.mark.asyncio
    async def test_passes_known_twiml_app_sid_to_register(self):
        """Existing twiml_app_sid on inbox is forwarded to register_call_webhook."""
        inbox = _make_inbox(
            inbox_type="primary", carrier_id=None, twiml_app_sid="AP_KNOWN"
        )
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"
        mock_client = MagicMock()
        captured: dict = {}

        async def fake_register(**kwargs):
            captured["known_twiml_app_sid"] = kwargs.get("known_twiml_app_sid")
            return "AP_KNOWN"  # Same SID → no save

        with (
            patch(f"{_MODULE}.build_twilio_client", return_value=mock_client),
            patch(f"{_MODULE}.register_call_webhook", side_effect=fake_register),
        ):
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        assert captured["known_twiml_app_sid"] == "AP_KNOWN"

    @pytest.mark.asyncio
    async def test_passes_base_url_to_register(self):
        """base_url is forwarded as-is to register_call_webhook."""
        inbox = _make_inbox(inbox_type="primary", carrier_id=None)
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "prod"
        mock_client = MagicMock()
        captured: dict = {}

        async def fake_register(**kwargs):
            captured["base_url"] = kwargs.get("base_url")
            return None

        with (
            patch(f"{_MODULE}.build_twilio_client", return_value=mock_client),
            patch(f"{_MODULE}.register_call_webhook", side_effect=fake_register),
        ):
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://platform.example.com",
            )

        assert captured["base_url"] == "https://platform.example.com"

    @pytest.mark.asyncio
    async def test_non_prod_env_uses_suffixed_friendly_name(
        self,
    ):
        """ENV=dev: friendly_name is env-suffixed. Env separation is via the
        TwiML App's env-scoped friendly name; phone assignment and SMS
        registration both run unconditionally."""
        inbox = _make_inbox(inbox_type="primary", carrier_id=None, twiml_app_sid=None)
        db = MagicMock()
        settings = MagicMock()
        settings.ENV = "dev"
        mock_client = MagicMock()
        captured: dict = {}

        async def fake_register(**kwargs):
            captured["friendly_name"] = kwargs["friendly_name"]
            return None

        with (
            patch(f"{_MODULE}.build_twilio_client", return_value=mock_client),
            patch(f"{_MODULE}.register_call_webhook", side_effect=fake_register),
            patch(
                f"{_MODULE}.register_voice_intelligence_service",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                f"{_MODULE}.register_sms_webhook", new_callable=AsyncMock
            ) as mock_sms,
        ):
            await provision_voice_for_inbox(
                db=db,
                inbox=inbox,
                settings=settings,
                base_url="https://api.example.com",
            )

        assert captured["friendly_name"] == "Fleetmule Platform Voice (dev)"
        mock_sms.assert_called_once()
