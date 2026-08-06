"""Unit tests for src/services/unifiedchat_service/providers/smtp_provider.py.

Focused on credential resolution and the SASL handshake: a manually
configured inbox logs in with its password, a mailbox connected through the
one-click flow authenticates with XOAUTH2, and a token renewed mid-send is
reported back so the caller persists it.  smtplib is mocked throughout.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

from src.services.unifiedchat_service.providers import smtp_provider

_MODULE = "src.services.unifiedchat_service.providers.smtp_provider"

pytestmark = pytest.mark.usefixtures("mock_get_settings")


def _make_inbox(email_cfg: dict) -> UcInbox:
    return UcInbox(
        id=42,
        name="Dispatch",
        type=UcInboxType.custom,
        carrier_id=7,
        additional_attributes={"channels": {"email": email_cfg}},
    )


def _password_inbox() -> UcInbox:
    return _make_inbox(
        {
            "server_type": "gmail",
            "username": "ops@carrier.com",
            "smtp_password_encrypted": "ciphertext",
        }
    )


def _oauth_inbox() -> UcInbox:
    return _make_inbox(
        {
            "server_type": "gmail",
            "username": "ops@carrier.com",
            "auth_method": "oauth",
            "oauth_provider": "google",
            "oauth_refresh_token_encrypted": "ciphertext",
        }
    )


class TestResolveSmtpConfig:
    def test_password_inbox_resolves_preset_endpoints_and_password(self):
        with patch(f"{_MODULE}.decrypt_secret", return_value="app-password"):
            cfg = smtp_provider._resolve_smtp_config(_password_inbox())

        assert cfg["host"] == "smtp.gmail.com"
        assert cfg["port"] == 465
        assert cfg["password"] == "app-password"
        assert cfg["access_token"] == ""
        assert cfg["oauth_refreshed"] is False

    def test_oauth_inbox_resolves_a_token_instead_of_a_password(self):
        with patch(
            f"{_MODULE}.ensure_access_token", return_value=("tok-1", True)
        ) as ensure:
            cfg = smtp_provider._resolve_smtp_config(_oauth_inbox())

        ensure.assert_called_once()
        assert cfg["access_token"] == "tok-1"
        assert cfg["password"] == ""
        # Signals the caller to persist the renewed token.
        assert cfg["oauth_refreshed"] is True

    def test_missing_credentials_raise(self):
        inbox = _make_inbox({"server_type": "gmail", "username": "ops@carrier.com"})

        with pytest.raises(smtp_provider.SmtpConfigError):
            smtp_provider._resolve_smtp_config(inbox)


class TestAuthenticate:
    def _cfg(self, **overrides) -> dict:
        cfg = {
            "username": "ops@carrier.com",
            "password": "app-password",
            "access_token": "",
        }
        cfg.update(overrides)
        return cfg

    def test_password_path_uses_login(self):
        smtp = MagicMock()

        smtp_provider.SmtpEmailService._authenticate(smtp, self._cfg())

        smtp.login.assert_called_once_with("ops@carrier.com", "app-password")
        smtp.auth.assert_not_called()

    def test_oauth_path_greets_then_authenticates_with_xoauth2(self):
        smtp = MagicMock()

        smtp_provider.SmtpEmailService._authenticate(
            smtp, self._cfg(access_token="tok-1", password="")
        )

        smtp.login.assert_not_called()
        # SMTP.auth reads the mechanism list EHLO populates, and unlike
        # SMTP.login it doesn't send one itself.
        smtp.ehlo.assert_called_once()
        mechanism, authobject = smtp.auth.call_args.args
        assert mechanism == "XOAUTH2"
        # smtplib base64-encodes the returned string itself.
        assert authobject() == "user=ops@carrier.com\x01auth=Bearer tok-1\x01\x01"


class TestSendResult:
    async def test_send_reports_a_token_renewed_mid_send(self):
        inbox = _oauth_inbox()

        with (
            patch(
                f"{_MODULE}._resolve_smtp_config",
                return_value={
                    "host": "smtp.gmail.com",
                    "port": 465,
                    "username": "ops@carrier.com",
                    "password": "",
                    "access_token": "tok-1",
                    "oauth_refreshed": True,
                    "use_tls": True,
                    "from_address": "ops@carrier.com",
                    "from_name": "",
                },
            ),
            patch.object(smtp_provider.SmtpEmailService, "_send_sync"),
        ):
            result, _ = await smtp_provider.SmtpEmailService().send_unifiedchat_email(
                inbox=inbox, to="driver@x.com", subject="Hi", body_html="<p>hi</p>"
            )

        assert result.oauth_token_refreshed is True
        assert result.message_id

    async def test_password_send_reports_no_refresh(self):
        inbox = _password_inbox()

        with (
            patch(f"{_MODULE}.decrypt_secret", return_value="app-password"),
            patch.object(smtp_provider.SmtpEmailService, "_send_sync"),
        ):
            result, _ = await smtp_provider.SmtpEmailService().send_unifiedchat_email(
                inbox=inbox, to="driver@x.com", subject="Hi", body_html="<p>hi</p>"
            )

        assert result.oauth_token_refreshed is False
