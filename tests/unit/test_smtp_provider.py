"""Unit tests for src/services/unifiedchat_service/providers/smtp_provider.py.

Focused on credential resolution and login for password-configured inboxes —
the only kind that reaches this transport. Mailboxes connected through the
one-click flow are driven by their provider's API instead; the tests that guard
that boundary live in ``test_gmail_provider.py`` and ``test_graph_provider.py``.
smtplib is mocked throughout.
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


class TestResolveSmtpConfig:
    def test_password_inbox_resolves_preset_endpoints_and_password(self):
        with patch(f"{_MODULE}.decrypt_secret", return_value="app-password"):
            cfg = smtp_provider._resolve_smtp_config(_password_inbox())

        assert cfg["host"] == "smtp.gmail.com"
        assert cfg["port"] == 465
        assert cfg["password"] == "app-password"
        assert cfg["from_address"] == "ops@carrier.com"

    def test_missing_credentials_raise(self):
        inbox = _make_inbox({"server_type": "gmail", "username": "ops@carrier.com"})

        with pytest.raises(smtp_provider.SmtpConfigError):
            smtp_provider._resolve_smtp_config(inbox)

    def test_oauth_grant_is_not_a_substitute_for_a_password(self):
        """An OAuth mailbox has no business here — it sends through its
        provider's API — so this transport must not treat a grant as
        credentials and try to open a socket it can't authenticate."""
        inbox = _make_inbox(
            {
                "server_type": "outlook",
                "username": "ops@carrier.com",
                "auth_method": "oauth",
                "oauth_provider": "microsoft",
                "oauth_refresh_token_encrypted": "ciphertext",
            }
        )

        assert smtp_provider.has_smtp_config(inbox) is False
        with pytest.raises(smtp_provider.SmtpConfigError):
            smtp_provider._resolve_smtp_config(inbox)


class TestSend:
    async def test_password_send_logs_in_and_reports_no_refresh(self):
        inbox = _password_inbox()

        with (
            patch(f"{_MODULE}.decrypt_secret", return_value="app-password"),
            patch.object(smtp_provider.SmtpEmailService, "_send_sync") as send_sync,
        ):
            result, _ = await smtp_provider.SmtpEmailService().send_unifiedchat_email(
                inbox=inbox, to="driver@x.com", subject="Hi", body_html="<p>hi</p>"
            )

        assert result.message_id
        # No grant to renew on this transport, but the flag is still answered so
        # SendEmailService needs no branch.
        assert result.oauth_token_refreshed is False
        cfg, msg = send_sync.call_args.args
        assert cfg["password"] == "app-password"
        assert msg["To"] == "driver@x.com"

    def test_implicit_tls_port_logs_in_over_smtp_ssl(self):
        cfg = {
            "host": "smtp.gmail.com",
            "port": 465,
            "username": "ops@carrier.com",
            "password": "app-password",
            "use_tls": True,
        }
        smtp = MagicMock()

        with patch(f"{_MODULE}.smtplib.SMTP_SSL") as ssl_cls:
            ssl_cls.return_value.__enter__.return_value = smtp
            smtp_provider.SmtpEmailService._send_sync(cfg, MagicMock())

        smtp.login.assert_called_once_with("ops@carrier.com", "app-password")
        smtp.starttls.assert_not_called()

    def test_submission_port_starts_tls_before_logging_in(self):
        cfg = {
            "host": "smtp.office365.com",
            "port": 587,
            "username": "ops@carrier.com",
            "password": "app-password",
            "use_tls": True,
        }
        smtp = MagicMock()

        with patch(f"{_MODULE}.smtplib.SMTP") as smtp_cls:
            smtp_cls.return_value.__enter__.return_value = smtp
            smtp_provider.SmtpEmailService._send_sync(cfg, MagicMock())

        smtp.starttls.assert_called_once()
        smtp.login.assert_called_once_with("ops@carrier.com", "app-password")
