"""Unit tests for src/services/unifiedchat_service/email_oauth.py.

Covers the signed ``state`` round-trip, how a grant is persisted onto the
inbox's email channel, the access-token reuse/refresh decision, and the
fallback guarantees that keep the manual username/password path working.
No network: the provider token endpoint is mocked throughout.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import jwt
import pytest
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from pydantic import SecretStr

from src.services.unifiedchat_service import email_oauth
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    EMAIL_AUTH_OAUTH,
    EMAIL_AUTH_PASSWORD,
    MAILBOX_TRANSPORT_IMAP_SMTP,
    clear_email_mailbox,
    decrypt_secret,
    ensure_email_carrier_uid,
    get_channel_config,
    get_channels_view,
    get_email_auth_method,
    get_mailbox_transport,
    has_email_oauth,
    set_channel_config,
)
from src.services.unifiedchat_service.providers import (
    has_incoming_email_config,
    sends_from_own_mailbox,
)
from src.services.unifiedchat_service.providers.imap_provider import has_imap_config
from src.services.unifiedchat_service.providers.smtp_provider import has_smtp_config

_MODULE = "src.services.unifiedchat_service.email_oauth"

pytestmark = pytest.mark.usefixtures("mock_get_settings")


def _make_inbox(email_cfg: dict | None = None) -> UcInbox:
    return UcInbox(
        id=42,
        name="Dispatch",
        type=UcInboxType.custom,
        carrier_id=7,
        additional_attributes={"channels": {"email": email_cfg}} if email_cfg else {},
    )


def _connected_inbox(**overrides) -> UcInbox:
    """An inbox with a stored Google grant, expiring an hour from now."""
    inbox = _make_inbox()
    email_oauth.store_tokens(
        inbox,
        provider_key=email_oauth.PROVIDER_GOOGLE,
        tokens={
            "access_token": "access-1",
            "refresh_token": "refresh-1",
            "expires_in": 3600,
            **overrides,
        },
        account_email="dispatch@carrier.com",
    )
    return inbox


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------


class TestState:
    def test_round_trip_carries_inbox_user_and_provider(self):
        state = email_oauth.build_state(inbox_id=42, user_id=9, provider="google")
        payload = email_oauth.decode_state(state)

        assert payload["inbox_id"] == 42
        assert payload["user_id"] == 9
        assert payload["provider"] == "google"

    def test_tampered_state_is_rejected(self):
        state = email_oauth.build_state(inbox_id=42, user_id=9, provider="google")

        with pytest.raises(email_oauth.EmailOAuthError):
            email_oauth.decode_state(state + "x")

    def test_expired_state_is_rejected(self):
        with patch(f"{_MODULE}.time.time", return_value=time.time() - 3600):
            state = email_oauth.build_state(inbox_id=42, user_id=9, provider="google")

        with pytest.raises(email_oauth.EmailOAuthError):
            email_oauth.decode_state(state)

    def test_foreign_token_type_is_rejected(self):
        """A token signed with the same key but minted for another purpose
        (e.g. an access token) must not pass as consent state."""
        secret = email_oauth._state_secret()
        forged = jwt.encode(
            {"typ": "access", "inbox_id": 42, "exp": int(time.time()) + 600},
            secret,
            algorithm="HS256",
        )

        with pytest.raises(email_oauth.EmailOAuthError):
            email_oauth.decode_state(forged)


# ---------------------------------------------------------------------------
# Provider availability
# ---------------------------------------------------------------------------


class TestProviderAvailability:
    def test_unconfigured_environment_offers_nothing(self):
        """With no OAuth app registered the UI gets an empty list and falls
        back to the manual form."""
        assert email_oauth.available_providers() == []
        assert email_oauth.provider_configured("google") is False

    def test_configured_provider_is_offered(self, google_email_oauth_app):
        assert {"provider": "google", "label": "Gmail"} in (
            email_oauth.available_providers()
        )
        assert email_oauth.provider_configured("google") is True

    def test_unknown_provider_key_raises(self):
        with pytest.raises(email_oauth.EmailOAuthError):
            email_oauth.get_provider("yahoo")


class TestAuthorizationUrl:
    def test_requires_configured_app(self):
        with pytest.raises(email_oauth.EmailOAuthError):
            email_oauth.build_authorization_url(provider_key="google", state="s")

    def test_google_url_requests_offline_access_and_gmail_scopes(
        self, google_email_oauth_app
    ):
        url = email_oauth.build_authorization_url(
            provider_key="google", state="the-state"
        )

        assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
        assert "access_type=offline" in url
        assert "prompt=consent" in url
        assert "state=the-state" in url
        assert (
            "redirect_uri=https%3A%2F%2Fapi.example.com%2Fapi%2Fv1%2F"
            "unifiedchat%2Finboxes%2Femail-oauth%2Fcallback" in url
        )

    def test_google_asks_only_for_the_two_gmail_scopes(self, google_email_oauth_app):
        """Google's OAuth verification compares the authorization URI against
        the Cloud Console scope list as exact strings, and grants a restricted
        scope only against demonstrated need. Requesting anything beyond
        reading the inbox and sending replies — an identity scope, or the
        ``https://mail.google.com/`` scope that IMAP/SMTP would need and that
        also authorises deleting mail — reopens that review."""
        provider = email_oauth.get_provider("google")

        assert provider.scopes == (
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.send",
        )

        url = email_oauth.build_authorization_url(
            provider_key="google", state="the-state"
        )
        scope_param = parse_qs(urlsplit(url).query)["scope"][0]
        assert scope_param.split(" ") == list(provider.scopes)

    def test_microsoft_url_uses_configured_tenant(self, monkeypatch, test_settings):
        cfg = test_settings.unifiedchat.email_oauth
        monkeypatch.setattr(cfg, "microsoft_client_id", "cid")
        monkeypatch.setattr(cfg, "microsoft_client_secret", SecretStr("secret"))
        monkeypatch.setattr(cfg, "microsoft_tenant", "contoso-tenant")
        monkeypatch.setattr(test_settings, "API_BASE_URL", "https://api.example.com")

        url = email_oauth.build_authorization_url(provider_key="microsoft", state="s")

        assert url.startswith(
            "https://login.microsoftonline.com/contoso-tenant/oauth2/v2.0/authorize?"
        )

    def test_microsoft_asks_for_graph_not_exchange_scopes(
        self, monkeypatch, test_settings
    ):
        """Graph, not IMAP/SMTP. A token is issued for a single resource, so
        these cannot be mixed with ``outlook.office.com`` scopes — and the
        Exchange ones left sending at the mercy of a tenant's SMTP AUTH switch,
        which is the failure this transport exists to avoid."""
        cfg = test_settings.unifiedchat.email_oauth
        monkeypatch.setattr(cfg, "microsoft_client_id", "cid")
        monkeypatch.setattr(cfg, "microsoft_client_secret", SecretStr("secret"))
        monkeypatch.setattr(test_settings, "API_BASE_URL", "https://api.example.com")

        provider = email_oauth.get_provider("microsoft")
        assert provider.scopes == (
            "openid",
            "email",
            "profile",
            "offline_access",
            "https://graph.microsoft.com/User.Read",
            "https://graph.microsoft.com/Mail.Read",
            "https://graph.microsoft.com/Mail.Send",
        )

        url = email_oauth.build_authorization_url(provider_key="microsoft", state="s")
        scope_param = parse_qs(urlsplit(url).query)["scope"][0]
        assert scope_param.split(" ") == list(provider.scopes)
        assert "outlook.office.com" not in url

    def test_microsoft_asks_for_the_address_claims_as_well_as_mail(
        self, monkeypatch, test_settings
    ):
        """A managed work account gets no ``email`` claim from the ``email``
        scope alone — Entra emits that one by default only for guests. Without
        ``profile`` (for ``preferred_username``) or ``User.Read`` (for Graph's
        ``/me``) a Microsoft 365 mailbox connects with no address at all."""
        cfg = test_settings.unifiedchat.email_oauth
        monkeypatch.setattr(cfg, "microsoft_client_id", "cid")
        monkeypatch.setattr(cfg, "microsoft_client_secret", SecretStr("secret"))
        monkeypatch.setattr(test_settings, "API_BASE_URL", "https://api.example.com")

        url = email_oauth.build_authorization_url(provider_key="microsoft", state="s")
        scopes = parse_qs(urlsplit(url).query)["scope"][0].split(" ")

        assert "profile" in scopes
        assert "https://graph.microsoft.com/User.Read" in scopes


# ---------------------------------------------------------------------------
# Storing a grant
# ---------------------------------------------------------------------------


class TestStoreTokens:
    def test_grant_is_encrypted_and_marks_the_inbox_oauth(self):
        inbox = _connected_inbox()
        cfg = get_channel_config(inbox, CHANNEL_EMAIL)

        assert cfg["auth_method"] == EMAIL_AUTH_OAUTH
        assert cfg["oauth_provider"] == "google"
        # Endpoint resolution reuses the existing Gmail preset.
        assert cfg["server_type"] == "gmail"
        assert decrypt_secret(cfg["oauth_refresh_token_encrypted"]) == "refresh-1"
        assert decrypt_secret(cfg["oauth_access_token_encrypted"]) == "access-1"
        # Plaintext never lands on the row.
        assert "oauth_refresh_token" not in cfg
        assert "oauth_access_token" not in cfg

    def test_connected_address_becomes_the_inbox_identity(self):
        inbox = _connected_inbox()

        assert inbox.email == "dispatch@carrier.com"
        assert get_channel_config(inbox, CHANNEL_EMAIL)["username"] == (
            "dispatch@carrier.com"
        )

    def test_refresh_without_a_new_refresh_token_keeps_the_old_one(self):
        """Google only issues a refresh token on the first consent — a renewal
        that omits it must not wipe the stored one."""
        inbox = _connected_inbox()

        email_oauth.store_tokens(
            inbox,
            provider_key="google",
            tokens={"access_token": "access-2", "expires_in": 3600},
        )

        cfg = get_channel_config(inbox, CHANNEL_EMAIL)
        assert decrypt_secret(cfg["oauth_refresh_token_encrypted"]) == "refresh-1"
        assert decrypt_secret(cfg["oauth_access_token_encrypted"]) == "access-2"

    def test_missing_expires_in_is_treated_as_stale(self):
        inbox = _connected_inbox()
        email_oauth.store_tokens(
            inbox, provider_key="google", tokens={"access_token": "a"}
        )

        assert get_channel_config(inbox, CHANNEL_EMAIL)["oauth_expires_at"] == 0

    def test_tokens_are_not_exposed_in_the_masked_read_view(self):
        """The settings modal must never receive anything token-shaped."""
        view = get_channels_view(_connected_inbox())["email"]

        assert view["oauth_access_token"] == "********"
        assert "oauth_access_token_encrypted" not in view
        assert "oauth_refresh_token_encrypted" not in view


class TestAccountEmailFromTokens:
    def test_reads_the_email_claim(self):
        id_token = jwt.encode({"email": "ops@carrier.com"}, "irrelevant")

        assert (
            email_oauth.account_email_from_tokens({"id_token": id_token})
            == "ops@carrier.com"
        )

    def test_falls_back_to_upn_for_microsoft(self):
        id_token = jwt.encode({"preferred_username": "ops@contoso.com"}, "irrelevant")

        assert (
            email_oauth.account_email_from_tokens({"id_token": id_token})
            == "ops@contoso.com"
        )

    def test_missing_or_unreadable_id_token_yields_empty(self):
        assert email_oauth.account_email_from_tokens({}) == ""
        assert email_oauth.account_email_from_tokens({"id_token": "not-a-jwt"}) == ""


# ---------------------------------------------------------------------------
# Access-token lifecycle
# ---------------------------------------------------------------------------


class TestEnsureAccessToken:
    def test_live_token_is_reused_without_a_network_call(self):
        inbox = _connected_inbox()

        with patch(f"{_MODULE}._refresh_tokens_sync") as refresh:
            token, refreshed = email_oauth.ensure_access_token(inbox)

        assert (token, refreshed) == ("access-1", False)
        refresh.assert_not_called()

    def test_expired_token_is_refreshed_and_written_back(self):
        inbox = _connected_inbox(expires_in=1)

        with patch(
            f"{_MODULE}._refresh_tokens_sync",
            return_value={"access_token": "access-2", "expires_in": 3600},
        ) as refresh:
            token, refreshed = email_oauth.ensure_access_token(inbox)

        assert (token, refreshed) == ("access-2", True)
        refresh.assert_called_once()
        cfg = get_channel_config(inbox, CHANNEL_EMAIL)
        assert decrypt_secret(cfg["oauth_access_token_encrypted"]) == "access-2"

    def test_token_inside_the_skew_window_is_refreshed_early(self):
        """A token expiring in a minute would lapse mid-poll, so it renews now."""
        inbox = _connected_inbox(expires_in=60)

        with patch(
            f"{_MODULE}._refresh_tokens_sync",
            return_value={"access_token": "access-2", "expires_in": 3600},
        ) as refresh:
            _, refreshed = email_oauth.ensure_access_token(inbox)

        assert refreshed is True
        refresh.assert_called_once()

    def test_missing_refresh_token_raises(self):
        inbox = _make_inbox(
            {"auth_method": EMAIL_AUTH_OAUTH, "oauth_provider": "google"}
        )

        with pytest.raises(email_oauth.EmailOAuthReconnectRequired):
            email_oauth.ensure_access_token(inbox)


class TestTokenErrors:
    """Which provider refusals mean "reconnect this mailbox" (ENG-1013)."""

    @staticmethod
    def _refuse(status_code: int, body: object) -> None:
        response = MagicMock(status_code=status_code)
        if isinstance(body, Exception):
            response.json.side_effect = body
        else:
            response.json.return_value = body
        email_oauth._parse_token_response(response)

    @pytest.mark.parametrize("code", ["invalid_grant", "consent_required"])
    def test_dead_grant_requires_a_reconnect(self, code):
        with pytest.raises(email_oauth.EmailOAuthReconnectRequired) as caught:
            self._refuse(400, {"error": code, "error_description": "secret detail"})

        assert code in str(caught.value)
        assert "secret detail" not in str(caught.value)

    @pytest.mark.parametrize(
        "body",
        [{"error": "invalid_client"}, {"error": "temporarily_unavailable"}, {}],
    )
    def test_other_refusals_are_not_the_mailboxs_fault(self, body):
        with pytest.raises(email_oauth.EmailOAuthError) as caught:
            self._refuse(400, body)

        assert not isinstance(caught.value, email_oauth.EmailOAuthReconnectRequired)

    def test_unreadable_error_body_is_not_a_reconnect(self):
        with pytest.raises(email_oauth.EmailOAuthError) as caught:
            self._refuse(502, ValueError("not json"))

        assert not isinstance(caught.value, email_oauth.EmailOAuthReconnectRequired)


class TestRefreshScopes:
    def _refresh_microsoft(self) -> dict[str, str]:
        """Renew a Microsoft grant and return the form data Azure was sent."""
        response = MagicMock(status_code=200)
        response.json.return_value = {"access_token": "access-2", "expires_in": 3600}

        with patch(f"{_MODULE}.httpx.Client") as client_cls:
            client_cls.return_value.__enter__.return_value.post.return_value = response
            email_oauth._refresh_tokens_sync(
                email_oauth.get_provider("microsoft"), "refresh-1"
            )

        post = client_cls.return_value.__enter__.return_value.post
        return post.call_args.kwargs["data"]

    def test_renewal_asks_only_for_what_the_transport_uses(self):
        """Azure re-issues against the scopes named here, and refuses any the
        mailbox was never connected under. Restating the consent in full would
        mean every scope added to the connect flow breaks renewal for every
        mailbox connected before it."""
        scopes = self._refresh_microsoft()["scope"].split(" ")

        assert scopes == [
            "offline_access",
            "https://graph.microsoft.com/Mail.Read",
            "https://graph.microsoft.com/Mail.Send",
        ]

    def test_renewal_still_names_graph(self):
        """Omitting the resource entirely returns a token without Graph access —
        the reason the scope is restated at all."""
        assert (
            "https://graph.microsoft.com/Mail.Read"
            in self._refresh_microsoft()["scope"]
        )


class TestRevoke:
    def test_google_grant_is_revoked_best_effort(self):
        inbox = _connected_inbox()

        with patch(f"{_MODULE}.httpx.Client") as client_cls:
            email_oauth.revoke_tokens(inbox)

        post = client_cls.return_value.__enter__.return_value.post
        post.assert_called_once()
        assert post.call_args.kwargs["data"] == {"token": "refresh-1"}

    def test_provider_failure_does_not_propagate(self):
        inbox = _connected_inbox()

        with patch(f"{_MODULE}.httpx.Client", side_effect=RuntimeError("down")):
            email_oauth.revoke_tokens(inbox)  # must not raise

    def test_microsoft_has_no_revocation_endpoint(self):
        inbox = _make_inbox()
        email_oauth.store_tokens(
            inbox,
            provider_key="microsoft",
            tokens={"access_token": "a", "refresh_token": "r", "expires_in": 3600},
        )

        with patch(f"{_MODULE}.httpx.Client") as client_cls:
            email_oauth.revoke_tokens(inbox)

        client_cls.assert_not_called()


# ---------------------------------------------------------------------------
# Interaction with the manual (password) path
# ---------------------------------------------------------------------------


class TestPasswordFallback:
    def test_a_password_inbox_is_untouched_by_the_oauth_flag(self):
        inbox = _make_inbox()
        set_channel_config(
            inbox,
            CHANNEL_EMAIL,
            {
                "server_type": "gmail",
                "username": "ops@carrier.com",
                "smtp_password": "app-password",
            },
        )

        assert get_email_auth_method(inbox) == EMAIL_AUTH_PASSWORD
        assert has_email_oauth(inbox) is False
        assert has_imap_config(inbox) is True
        assert has_smtp_config(inbox) is True

    def test_oauth_flag_without_a_refresh_token_falls_back_to_password(self):
        """A consent that died between the flag and the token must not route the
        inbox to a provider API it has nothing to authenticate with."""
        inbox = _make_inbox(
            {
                "auth_method": EMAIL_AUTH_OAUTH,
                "oauth_provider": "google",
                "server_type": "gmail",
                "username": "ops@carrier.com",
            }
        )

        assert get_email_auth_method(inbox) == EMAIL_AUTH_PASSWORD
        assert get_mailbox_transport(inbox) == MAILBOX_TRANSPORT_IMAP_SMTP
        # No password either, so the inbox is simply not pollable/sendable.
        assert has_incoming_email_config(inbox) is False
        assert sends_from_own_mailbox(inbox) is False

    def test_connected_inbox_is_pollable_and_sendable_without_a_password(self):
        """A grant replaces the password outright: the inbox has no IMAP/SMTP
        credentials and must never be judged by the IMAP/SMTP predicates, which
        would report it as unusable."""
        inbox = _connected_inbox()

        assert has_email_oauth(inbox) is True
        assert has_imap_config(inbox) is False
        assert has_smtp_config(inbox) is False
        assert has_incoming_email_config(inbox) is True
        assert sends_from_own_mailbox(inbox) is True

    def test_disconnect_removes_the_whole_mailbox_configuration(self):
        """Disconnecting leaves nothing behind that would read as a configured
        mailbox — the leftover address plus a ``gmail`` server type used to
        resolve preset endpoints and render as a custom mail server the inbox
        had no credentials for."""
        inbox = _connected_inbox()

        clear_email_mailbox(inbox)

        cfg = get_channel_config(inbox, CHANNEL_EMAIL)
        assert get_email_auth_method(inbox) == EMAIL_AUTH_PASSWORD
        assert "oauth_refresh_token_encrypted" not in cfg
        assert "oauth_access_token_encrypted" not in cfg
        assert "username" not in cfg
        assert "server_type" not in cfg
        assert "gmail_history_id" not in cfg
        # The mirrored column follows the configuration it came from.
        assert inbox.email is None
        assert has_imap_config(inbox) is False
        assert has_smtp_config(inbox) is False
        assert has_incoming_email_config(inbox) is False
        assert sends_from_own_mailbox(inbox) is False

    def test_disconnect_keeps_the_carrier_forwarding_address(self):
        """It is derived from the carrier and routes mail forwarded *to* the
        platform, so it outlives any mailbox the carrier connects.

        The base address is patched rather than read from settings:
        ``build_forwarding_address`` returns ``""`` when
        ``APP_UNIFIEDCHAT__AGENTMAIL__INBOXES`` is unset, so without this the
        assertion passes or fails on the environment's configuration instead of
        on what ``clear_email_mailbox`` keeps.
        """
        from unittest.mock import patch as _patch

        from src.services.unifiedchat_service import inbox_channels

        with _patch.object(
            inbox_channels,
            "_base_agentmail_address",
            return_value="fleetmule.support@agentmail.to",
        ):
            inbox = _connected_inbox()
            uid = ensure_email_carrier_uid(inbox)
            before = get_channel_config(inbox, CHANNEL_EMAIL)["forwarding_address"]
            assert before, "the fixture produced no address; this proves nothing"

            clear_email_mailbox(inbox)

            cfg = get_channel_config(inbox, CHANNEL_EMAIL)
            assert cfg["carrier_uid"] == uid
            assert cfg["forwarding_address"] == before


class TestCallbackOrigin:
    def test_derived_from_the_api_base_url(self, google_email_oauth_app):
        """Published to the settings modal so its popup listener doesn't have
        to assume the SPA's API base matches APP_API_BASE_URL."""
        assert email_oauth.callback_origin() == "https://api.example.com"

    def test_empty_when_no_api_base_url_is_configured(self, monkeypatch, test_settings):
        """Without a public API URL there is no redirect URI to register, so
        no provider can be offered at all."""
        monkeypatch.setattr(test_settings, "API_BASE_URL", "")

        assert email_oauth.callback_origin() == ""
        assert email_oauth.redirect_uri() == ""
        assert email_oauth.available_providers() == []
