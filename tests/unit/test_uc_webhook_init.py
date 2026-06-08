"""Unit tests for UC webhook registration service modules.

Covers:
  - src.services.unifiedchat_service.sms.initialize.register_sms_webhook
  - src.services.unifiedchat_service.email.initialize.register_agentmail_webhook
  - src.services.unifiedchat_service.telegram.initialize.register_telegram_webhook
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

_SMS_MOD = "src.services.unifiedchat_service.sms.initialize"
_EMAIL_MOD = "src.services.unifiedchat_service.email.initialize"
_TG_MOD = "src.services.unifiedchat_service.telegram.initialize"

_BASE_URL = "https://api.example.com"
_SMS_EXPECTED_URL = "https://api.example.com/api/v1/unifiedchat/webhooks/sms"
_EMAIL_EXPECTED_URL = "https://api.example.com/api/v1/unifiedchat/webhooks/agentmail"
_TG_EXPECTED_URL = "https://api.example.com/api/v1/unifiedchat/webhooks/telegram"


# ---------------------------------------------------------------------------
# TestRegisterSmsWebhook
# ---------------------------------------------------------------------------


class TestRegisterSmsWebhook:
    """Tests for register_sms_webhook."""

    from src.services.unifiedchat_service.sms.initialize import register_sms_webhook

    def _make_twilio_client(
        self,
        matches: list,
    ) -> MagicMock:
        mock_client = MagicMock()
        mock_client.incoming_phone_numbers.list.return_value = matches
        return mock_client

    @pytest.mark.asyncio
    async def test_no_matching_phone_returns_early(self):
        """Empty list from Twilio → no update call made."""
        from src.services.unifiedchat_service.sms.initialize import register_sms_webhook

        twilio_client = self._make_twilio_client(matches=[])

        with patch(
            f"{_SMS_MOD}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            await register_sms_webhook(twilio_client, "+15550001111", _BASE_URL)

        twilio_client.incoming_phone_numbers.assert_not_called()
        twilio_client.incoming_phone_numbers.return_value.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_already_registered_skips_update(self):
        """Number's sms_url already matches → update not called."""
        from src.services.unifiedchat_service.sms.initialize import register_sms_webhook

        number = MagicMock()
        number.sid = "PN123"
        number.sms_url = _SMS_EXPECTED_URL
        number.sms_method = "POST"

        twilio_client = self._make_twilio_client(matches=[number])

        with patch(
            f"{_SMS_MOD}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            await register_sms_webhook(twilio_client, "+15550001111", _BASE_URL)

        twilio_client.incoming_phone_numbers.assert_not_called()

    @pytest.mark.asyncio
    async def test_registers_when_url_differs(self):
        """Number's sms_url differs from expected → update is called."""
        from src.services.unifiedchat_service.sms.initialize import register_sms_webhook

        number = MagicMock()
        number.sid = "PN456"
        number.sms_url = "https://old.example.com/sms"
        number.sms_method = "POST"

        mock_updated = MagicMock()
        mock_updated.sid = "PN456"

        twilio_client = self._make_twilio_client(matches=[number])
        twilio_client.incoming_phone_numbers.return_value.update.return_value = (
            mock_updated
        )

        with patch(
            f"{_SMS_MOD}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            await register_sms_webhook(twilio_client, "+15550001111", _BASE_URL)

        twilio_client.incoming_phone_numbers.assert_called_once_with("PN456")
        twilio_client.incoming_phone_numbers.return_value.update.assert_called_once_with(
            sms_url=_SMS_EXPECTED_URL, sms_method="POST"
        )

    @pytest.mark.asyncio
    async def test_sms_method_none_treated_as_POST(self):
        """sms_method=None is treated as 'POST', so no update should be triggered."""
        from src.services.unifiedchat_service.sms.initialize import register_sms_webhook

        number = MagicMock()
        number.sid = "PN789"
        number.sms_url = _SMS_EXPECTED_URL
        number.sms_method = None  # None → treated as POST

        twilio_client = self._make_twilio_client(matches=[number])

        with patch(
            f"{_SMS_MOD}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            await register_sms_webhook(twilio_client, "+15550001111", _BASE_URL)

        twilio_client.incoming_phone_numbers.assert_not_called()

    @pytest.mark.asyncio
    async def test_exception_caught_gracefully(self):
        """to_thread raising an exception is caught; no crash propagates."""
        from src.services.unifiedchat_service.sms.initialize import register_sms_webhook

        twilio_client = MagicMock()

        with patch(
            f"{_SMS_MOD}.asyncio.to_thread",
            side_effect=RuntimeError("Twilio exploded"),
        ):
            # Must not raise
            await register_sms_webhook(twilio_client, "+15550001111", _BASE_URL)


# ---------------------------------------------------------------------------
# TestRegisterAgentmailWebhook
# ---------------------------------------------------------------------------


class TestRegisterAgentmailWebhook:
    """Tests for register_agentmail_webhook."""

    def _make_settings(self, api_key: str = "am_key_123") -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.unifiedchat.agentmail.api_key = SecretStr(api_key)
        return mock_settings

    def _make_agentmail_module(
        self,
        existing_urls: list[str] | None = None,
        create_side_effect=None,
    ) -> MagicMock:
        """Build a fake agentmail module with AgentMail class."""
        existing_urls = existing_urls or []

        hooks = []
        for url in existing_urls:
            hook = MagicMock()
            hook.url = url
            hooks.append(hook)

        webhooks_list_result = MagicMock()
        webhooks_list_result.webhooks = hooks

        mock_webhooks = MagicMock()
        mock_webhooks.list.return_value = webhooks_list_result

        if create_side_effect is not None:
            mock_webhooks.create.side_effect = create_side_effect
        else:
            created = MagicMock()
            created.webhook_id = "wh_new_001"
            mock_webhooks.create.return_value = created

        mock_client_instance = MagicMock()
        mock_client_instance.webhooks = mock_webhooks

        mock_agentmail_cls = MagicMock(return_value=mock_client_instance)

        fake_module = MagicMock()
        fake_module.AgentMail = mock_agentmail_cls

        return fake_module

    @pytest.mark.asyncio
    async def test_skips_when_no_api_key(self):
        """Empty api_key → early return, agentmail SDK never touched."""
        from src.services.unifiedchat_service.email.initialize import (
            register_agentmail_webhook,
        )

        settings = self._make_settings(api_key="")

        with patch(
            f"{_EMAIL_MOD}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ) as mock_thread:
            await register_agentmail_webhook(settings, _BASE_URL)

        mock_thread.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_when_sdk_not_installed(self):
        """ImportError on agentmail → early return, no exception propagated."""
        from src.services.unifiedchat_service.email.initialize import (
            register_agentmail_webhook,
        )

        settings = self._make_settings(api_key="am_key_123")

        with (
            patch.dict("sys.modules", {"agentmail": None}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ) as mock_thread,
        ):
            await register_agentmail_webhook(settings, _BASE_URL)

        mock_thread.assert_not_called()

    @pytest.mark.asyncio
    async def test_existing_webhook_skips_create(self):
        """Existing webhook with matching URL → create not called."""
        from src.services.unifiedchat_service.email.initialize import (
            register_agentmail_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_agentmail_module(existing_urls=[_EMAIL_EXPECTED_URL])

        with (
            patch.dict("sys.modules", {"agentmail": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
        ):
            await register_agentmail_webhook(settings, _BASE_URL)

        fake_module.AgentMail.return_value.webhooks.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_creates_webhook_when_not_found(self):
        """No matching webhook in existing list → create is called with correct args."""
        from src.services.unifiedchat_service.email.initialize import (
            register_agentmail_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_agentmail_module(
            existing_urls=["https://other.com/hook"]
        )

        with (
            patch.dict("sys.modules", {"agentmail": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
        ):
            await register_agentmail_webhook(settings, _BASE_URL)

        fake_module.AgentMail.return_value.webhooks.create.assert_called_once_with(
            url=_EMAIL_EXPECTED_URL,
            event_types=["message.received"],
        )

    @pytest.mark.asyncio
    async def test_exception_caught_gracefully(self):
        """to_thread raising an exception is caught; no crash propagates."""
        from src.services.unifiedchat_service.email.initialize import (
            register_agentmail_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_agentmail_module()

        with (
            patch.dict("sys.modules", {"agentmail": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=RuntimeError("AgentMail API down"),
            ),
        ):
            # Must not raise
            await register_agentmail_webhook(settings, _BASE_URL)


_RESEND_EXPECTED_URL = "https://api.example.com/api/v1/unifiedchat/webhooks/resend"


# ---------------------------------------------------------------------------
# TestDeregisterAgentmailWebhook
# ---------------------------------------------------------------------------


class TestDeregisterAgentmailWebhook:
    """Tests for deregister_agentmail_webhook."""

    def _make_settings(self, api_key: str = "am_key_123") -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.unifiedchat.agentmail.api_key = SecretStr(api_key)
        return mock_settings

    def _make_agentmail_module(
        self, existing_urls: list[str] | None = None
    ) -> MagicMock:
        existing_urls = existing_urls or []
        hooks = []
        for i, url in enumerate(existing_urls):
            hook = MagicMock()
            hook.url = url
            hook.webhook_id = f"wh_{i}"
            hooks.append(hook)

        webhooks_list_result = MagicMock()
        webhooks_list_result.webhooks = hooks

        mock_webhooks = MagicMock()
        mock_webhooks.list.return_value = webhooks_list_result

        mock_client_instance = MagicMock()
        mock_client_instance.webhooks = mock_webhooks

        fake_module = MagicMock()
        fake_module.AgentMail = MagicMock(return_value=mock_client_instance)
        return fake_module

    @pytest.mark.asyncio
    async def test_skips_when_no_api_key(self):
        from src.services.unifiedchat_service.email.initialize import (
            deregister_agentmail_webhook,
        )

        settings = self._make_settings(api_key="")

        with patch(
            f"{_EMAIL_MOD}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ) as mock_thread:
            await deregister_agentmail_webhook(settings, _BASE_URL)

        mock_thread.assert_not_called()

    @pytest.mark.asyncio
    async def test_deletes_matching_webhook(self):
        from src.services.unifiedchat_service.email.initialize import (
            deregister_agentmail_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_agentmail_module(
            existing_urls=[_EMAIL_EXPECTED_URL, "https://other.com/hook"]
        )

        with (
            patch.dict("sys.modules", {"agentmail": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
        ):
            await deregister_agentmail_webhook(settings, _BASE_URL)

        delete = fake_module.AgentMail.return_value.webhooks.delete
        delete.assert_called_once_with(webhook_id="wh_0")

    @pytest.mark.asyncio
    async def test_no_delete_when_no_match(self):
        from src.services.unifiedchat_service.email.initialize import (
            deregister_agentmail_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_agentmail_module(existing_urls=["https://other.com/x"])

        with (
            patch.dict("sys.modules", {"agentmail": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
        ):
            await deregister_agentmail_webhook(settings, _BASE_URL)

        fake_module.AgentMail.return_value.webhooks.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_exception_caught_gracefully(self):
        from src.services.unifiedchat_service.email.initialize import (
            deregister_agentmail_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_agentmail_module()

        with (
            patch.dict("sys.modules", {"agentmail": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=RuntimeError("AgentMail API down"),
            ),
        ):
            await deregister_agentmail_webhook(settings, _BASE_URL)


# ---------------------------------------------------------------------------
# TestDeregisterResendWebhook
# ---------------------------------------------------------------------------


class TestDeregisterResendWebhook:
    """Tests for deregister_resend_webhook."""

    def _make_settings(self, api_key: str = "re_key_123") -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.unifiedchat.resend.api_key = SecretStr(api_key)
        return mock_settings

    def _make_resend_module(self, endpoints: list[str] | None = None) -> MagicMock:
        endpoints = endpoints or []
        hooks = [{"id": f"wh_{i}", "endpoint": ep} for i, ep in enumerate(endpoints)]

        fake_module = MagicMock()
        fake_module.Webhooks.list.return_value = {"data": hooks}
        return fake_module

    @pytest.mark.asyncio
    async def test_skips_when_no_api_key(self):
        from src.services.unifiedchat_service.email.initialize import (
            deregister_resend_webhook,
        )

        settings = self._make_settings(api_key="")

        with patch(
            f"{_EMAIL_MOD}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ) as mock_thread:
            await deregister_resend_webhook(settings, _BASE_URL)

        mock_thread.assert_not_called()

    @pytest.mark.asyncio
    async def test_deletes_matching_webhook(self):
        from src.services.unifiedchat_service.email.initialize import (
            deregister_resend_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_resend_module(
            endpoints=[_RESEND_EXPECTED_URL, "https://other.com/hook"]
        )

        with (
            patch.dict("sys.modules", {"resend": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
        ):
            await deregister_resend_webhook(settings, _BASE_URL)

        fake_module.Webhooks.remove.assert_called_once_with(webhook_id="wh_0")

    @pytest.mark.asyncio
    async def test_no_delete_when_no_match(self):
        from src.services.unifiedchat_service.email.initialize import (
            deregister_resend_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_resend_module(endpoints=["https://other.com/x"])

        with (
            patch.dict("sys.modules", {"resend": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
        ):
            await deregister_resend_webhook(settings, _BASE_URL)

        fake_module.Webhooks.remove.assert_not_called()

    @pytest.mark.asyncio
    async def test_exception_caught_gracefully(self):
        from src.services.unifiedchat_service.email.initialize import (
            deregister_resend_webhook,
        )

        settings = self._make_settings()
        fake_module = self._make_resend_module()

        with (
            patch.dict("sys.modules", {"resend": fake_module}),
            patch(
                f"{_EMAIL_MOD}.asyncio.to_thread",
                side_effect=RuntimeError("Resend API down"),
            ),
        ):
            await deregister_resend_webhook(settings, _BASE_URL)


# ---------------------------------------------------------------------------
# TestRegisterTelegramWebhook
# ---------------------------------------------------------------------------


class TestRegisterTelegramWebhook:
    """Tests for register_telegram_webhook."""

    def _make_settings(
        self,
        bot_token: str = "123456:ABCDEF",
        webhook_secret: str = "",
    ) -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.unifiedchat.telegram.bot_token = SecretStr(bot_token)
        mock_settings.unifiedchat.telegram.webhook_secret = SecretStr(webhook_secret)
        return mock_settings

    def _make_httpx_client(
        self,
        current_url: str = "",
        set_webhook_ok: bool = True,
        raise_on_get: Exception | None = None,
        raise_on_post: Exception | None = None,
    ) -> MagicMock:
        """Build a mock httpx.AsyncClient for use as async context manager."""
        mock_client = AsyncMock()

        # getWebhookInfo response
        info_response = MagicMock()
        info_response.raise_for_status = MagicMock()
        info_response.json.return_value = {"result": {"url": current_url}}

        if raise_on_get is not None:
            mock_client.get = AsyncMock(side_effect=raise_on_get)
        else:
            mock_client.get = AsyncMock(return_value=info_response)

        # setWebhook response
        set_response = MagicMock()
        set_response.raise_for_status = MagicMock()
        set_response.json.return_value = {"ok": set_webhook_ok}

        if raise_on_post is not None:
            mock_client.post = AsyncMock(side_effect=raise_on_post)
        else:
            mock_client.post = AsyncMock(return_value=set_response)

        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        return mock_client

    @pytest.mark.asyncio
    async def test_skips_when_no_bot_token(self):
        """Empty bot_token → early return, no HTTP calls made."""
        from src.services.unifiedchat_service.telegram.initialize import (
            register_telegram_webhook,
        )

        settings = self._make_settings(bot_token="")

        with patch(f"{_TG_MOD}.httpx.AsyncClient") as mock_cls:
            await register_telegram_webhook(settings, _BASE_URL)

        mock_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_already_registered_skips_set(self):
        """getWebhookInfo returns matching URL → setWebhook not called."""
        from src.services.unifiedchat_service.telegram.initialize import (
            register_telegram_webhook,
        )

        settings = self._make_settings(bot_token="123456:ABCDEF")
        mock_client = self._make_httpx_client(current_url=_TG_EXPECTED_URL)

        with patch(f"{_TG_MOD}.httpx.AsyncClient", return_value=mock_client):
            await register_telegram_webhook(settings, _BASE_URL)

        mock_client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_registers_when_url_differs(self):
        """Current webhook URL differs → setWebhook called with correct URL."""
        from src.services.unifiedchat_service.telegram.initialize import (
            register_telegram_webhook,
        )

        settings = self._make_settings(bot_token="123456:ABCDEF")
        mock_client = self._make_httpx_client(
            current_url="https://old.example.com/tg", set_webhook_ok=True
        )

        with patch(f"{_TG_MOD}.httpx.AsyncClient", return_value=mock_client):
            await register_telegram_webhook(settings, _BASE_URL)

        mock_client.post.assert_called_once()
        call_kwargs = mock_client.post.call_args
        assert (
            _TG_EXPECTED_URL in str(call_kwargs)
            or call_kwargs[1].get("data", {}).get("url") == _TG_EXPECTED_URL
            or call_kwargs[0][1] == {"url": _TG_EXPECTED_URL}
            or (
                len(call_kwargs.args) > 0
                and call_kwargs.kwargs.get("data", {}).get("url") == _TG_EXPECTED_URL
            )
        )
        # Verify data payload contains the expected URL
        posted_data = mock_client.post.call_args.kwargs.get("data", {})
        assert posted_data.get("url") == _TG_EXPECTED_URL

    @pytest.mark.asyncio
    async def test_includes_secret_token_in_payload(self):
        """webhook_secret set → secret_token included in setWebhook payload."""
        from src.services.unifiedchat_service.telegram.initialize import (
            register_telegram_webhook,
        )

        settings = self._make_settings(
            bot_token="123456:ABCDEF", webhook_secret="my_secret"
        )
        mock_client = self._make_httpx_client(
            current_url="https://old.example.com/tg", set_webhook_ok=True
        )

        with patch(f"{_TG_MOD}.httpx.AsyncClient", return_value=mock_client):
            await register_telegram_webhook(settings, _BASE_URL)

        posted_data = mock_client.post.call_args.kwargs.get("data", {})
        assert posted_data.get("secret_token") == "my_secret"

    @pytest.mark.asyncio
    async def test_handles_not_ok_response(self):
        """setWebhook returns {"ok": false} → no exception, graceful return."""
        from src.services.unifiedchat_service.telegram.initialize import (
            register_telegram_webhook,
        )

        settings = self._make_settings(bot_token="123456:ABCDEF")
        mock_client = self._make_httpx_client(
            current_url="https://old.example.com/tg", set_webhook_ok=False
        )

        with patch(f"{_TG_MOD}.httpx.AsyncClient", return_value=mock_client):
            # Must not raise
            await register_telegram_webhook(settings, _BASE_URL)

        mock_client.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_exception_caught_gracefully(self):
        """httpx raising an exception is caught; no crash propagates."""
        import httpx

        from src.services.unifiedchat_service.telegram.initialize import (
            register_telegram_webhook,
        )

        settings = self._make_settings(bot_token="123456:ABCDEF")
        mock_client = self._make_httpx_client(
            raise_on_get=httpx.ConnectError("network unreachable")
        )

        with patch(f"{_TG_MOD}.httpx.AsyncClient", return_value=mock_client):
            # Must not raise
            await register_telegram_webhook(settings, _BASE_URL)
