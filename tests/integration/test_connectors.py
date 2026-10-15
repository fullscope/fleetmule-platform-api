"""Integration tests for the Molly connectors directory endpoints.

Outbound HTTP (discovery, DCR, token endpoint) is mocked through
``src.services.connectors.http.make_client``; the live MCP handshake used to
validate API keys is mocked at ``probe.list_tool_names``.
"""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

pytest.importorskip("fleetmule_core.connectors")
pytest.importorskip("fleetmule_core.services.mcp_oauth_client_service")

from fleetmule_core.connectors.catalog import (  # noqa: E402
    get_connector,
    list_connectors,
)
from fleetmule_core.models.user_connection import ConnectionStatus  # noqa: E402
from fleetmule_core.services import (  # noqa: E402
    mcp_oauth_client_service,
    user_connection_service,
)

from src.services.connectors import (  # noqa: E402
    credentials,
    http,
    oauth_flow,
    probe,
    token_cache,
)

AS = "https://auth.example.com"
NOTION = get_connector("notion")
NOTION_ORIGIN = "https://" + urlsplit(NOTION.mcp_url).netloc


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


BOT_KEY = "test-bot-key"


def _bot(token: str) -> dict[str, str]:
    """A user resolved on the Tier-2 back-channel: JWT plus the shared bot key."""
    return {**_auth(token), "X-Bot-Api-Key": BOT_KEY}


@pytest.fixture(autouse=True)
def bot_key(monkeypatch):
    from pydantic import SecretStr

    from src.settings import get_settings

    monkeypatch.setattr(get_settings(), "BOT_API_KEY", SecretStr(BOT_KEY))
    return BOT_KEY


@pytest.fixture(autouse=True)
def _no_redis(monkeypatch):
    token_cache.reset_for_tests()
    monkeypatch.setattr(token_cache, "_redis", lambda: None)


class FakeOAuthWorld:
    """A mock authorization server + MCP server for one connector."""

    def __init__(
        self, monkeypatch, *, token_status=200, token_body=None, redirect=None
    ):
        self.requests: list[httpx.Request] = []
        self.token_status = token_status
        self.redirect_token_to = redirect
        self.token_body = token_body or {
            "access_token": "at-1",
            "refresh_token": "rt-1",
            "expires_in": 3600,
            "scope": "read",
        }
        self.iss_flag = False
        self.client_id = "dyn-client-1"
        transport = httpx.MockTransport(self.handle)
        monkeypatch.setattr(
            http,
            "make_client",
            lambda timeout=10.0: httpx.AsyncClient(
                transport=transport, follow_redirects=False
            ),
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url.endswith("/.well-known/oauth-authorization-server"):
            return httpx.Response(
                200,
                json={
                    "issuer": AS,
                    "authorization_endpoint": f"{AS}/authorize",
                    "token_endpoint": f"{AS}/token",
                    "registration_endpoint": f"{AS}/register",
                    "revocation_endpoint": f"{AS}/revoke",
                    "code_challenge_methods_supported": ["S256"],
                    "token_endpoint_auth_methods_supported": ["none"],
                    "authorization_response_iss_parameter_supported": self.iss_flag,
                },
            )
        if "oauth-protected-resource" in url:
            return httpx.Response(200, json={"authorization_servers": [AS]})
        if url == f"{AS}/register":
            return httpx.Response(201, json={"client_id": self.client_id})
        if url == f"{AS}/token":
            if self.redirect_token_to:
                return httpx.Response(302, headers={"location": self.redirect_token_to})
            return httpx.Response(self.token_status, json=self.token_body)
        if url == f"{AS}/revoke":
            return httpx.Response(200)
        return httpx.Response(404)

    def token_requests(self) -> list[dict[str, list[str]]]:
        return [
            parse_qs(r.content.decode())
            for r in self.requests
            if str(r.url) == f"{AS}/token"
        ]


async def _authorize(client, token, slug="notion", return_to="settings"):
    response = await client.post(
        f"/api/v1/users/me/connectors/{slug}/authorize",
        json={"return_to": return_to},
        headers=_auth(token),
    )
    assert response.status_code == 200, response.text
    return response.json()["authorize_url"]


def _state_of(url: str) -> str:
    return parse_qs(urlsplit(url).query)["state"][0]


async def _complete(client, token, state, *, code="the-code", slug="notion", iss=None):
    body = {"code": code, "state": state}
    if iss:
        body["iss"] = iss
    return await client.post(
        f"/api/v1/users/me/connectors/{slug}/complete",
        json=body,
        headers=_auth(token),
    )


# ── catalog ──────────────────────────────────────────────────────────────────


class TestCatalogEndpoint:
    async def test_requires_auth(self, client):
        assert (await client.get("/api/v1/connectors/catalog")).status_code == 401

    async def test_shape_and_states(self, client, test_user, test_token, monkeypatch):
        monkeypatch.setenv("APP_GOOGLE_MAPS_MCP_API_KEY", "maps-key")
        response = await client.get(
            "/api/v1/connectors/catalog", headers=_auth(test_token)
        )
        assert response.status_code == 200
        body = response.json()
        assert {"key", "label"} == set(body["categories"][0])
        by_slug = {c["slug"]: c for c in body["connectors"]}
        notion = by_slug["notion"]
        assert notion["auth_kind"] == "mcp_oauth"
        assert "read_only" not in notion
        assert notion["molly_hint"]
        assert notion["connection"]["status"] == "not_connected"
        assert notion["carrier_integration"] is None
        assert by_slug["google_maps"]["connection"]["status"] == "built_in"
        assert by_slug["samsara"]["connection"]["status"] == "carrier_managed"
        assert by_slug["zapier"]["api_key_label"]
        # The platform key never rides along on a card.
        assert "maps-key" not in response.text

    async def test_cards_never_carry_secret_values_or_fields(
        self, client, db, test_user, test_token
    ):
        await user_connection_service.upsert_oauth_connection(
            db,
            test_user.id,
            "notion",
            auth_kind="mcp_oauth",
            access_token="at-SECRET",
            refresh_token="rt-SECRET",
            access_token_expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        response = await client.get(
            "/api/v1/connectors/catalog", headers=_auth(test_token)
        )
        assert "at-SECRET" not in response.text
        assert "rt-SECRET" not in response.text
        for card in response.json()["connectors"]:
            assert not {"access_token", "refresh_token", "headers"} & set(card)
            assert not {"access_token", "refresh_token"} & set(card["connection"])

    async def test_unset_platform_key_is_not_configured(
        self, client, test_user, test_token, monkeypatch
    ):
        monkeypatch.delenv("APP_GOOGLE_MAPS_MCP_API_KEY", raising=False)
        body = (
            await client.get("/api/v1/connectors/catalog", headers=_auth(test_token))
        ).json()
        maps = next(c for c in body["connectors"] if c["slug"] == "google_maps")
        assert maps["connection"]["status"] == "not_connected"

    async def test_non_member_client_id_is_refused(self, client, test_user, test_token):
        response = await client.get(
            "/api/v1/connectors/catalog?client_id=999999", headers=_auth(test_token)
        )
        assert response.status_code in (403, 404)

    async def test_member_client_id_populates_carrier_integration(
        self, client, db, test_user, test_token
    ):
        from fleetmule_core.models.carrier import Carrier
        from fleetmule_core.models.carrier_integration import (
            CarrierIntegration,
            IntegrationProvider,
            IntegrationStatus,
        )

        from tests.conftest import give_carrier_access

        carrier = Carrier(
            name="Conn Carrier", usdot_number="7771", driver_count=0, vehicle_count=0
        )
        await carrier.save(db)
        await give_carrier_access(db, test_user, carrier)
        await CarrierIntegration(
            client_id=carrier.id,
            provider=IntegrationProvider.samsara,
            status=IntegrationStatus.active,
        ).save(db)
        body = (
            await client.get(
                f"/api/v1/connectors/catalog?client_id={carrier.id}",
                headers=_auth(test_token),
            )
        ).json()
        by_slug = {c["slug"]: c for c in body["connectors"]}
        assert by_slug["samsara"]["carrier_integration"] == {
            "provider": "samsara",
            "status": "connected",
        }
        assert by_slug["motive"]["carrier_integration"]["status"] == "not_connected"

    async def test_connected_connector_is_reported(
        self, client, db, test_user, test_token
    ):
        await user_connection_service.upsert_oauth_connection(
            db,
            test_user.id,
            "notion",
            auth_kind="mcp_oauth",
            access_token="at",
            refresh_token="rt",
            access_token_expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        body = (
            await client.get("/api/v1/connectors/catalog", headers=_auth(test_token))
        ).json()
        notion = next(c for c in body["connectors"] if c["slug"] == "notion")
        assert notion["connection"]["status"] == "active"
        assert notion["connection"]["connected_at"]


# ── authorize ────────────────────────────────────────────────────────────────


class TestAuthorize:
    async def test_unknown_slug_404(self, client, test_user, test_token):
        response = await client.post(
            "/api/v1/users/me/connectors/nope/authorize", headers=_auth(test_token)
        )
        assert response.status_code == 404

    async def test_api_key_connector_cannot_authorize(
        self, client, test_user, test_token
    ):
        response = await client.post(
            "/api/v1/users/me/connectors/zapier/authorize", headers=_auth(test_token)
        )
        assert response.status_code == 400

    async def test_google_authorize_uses_legacy_redirect_uri(
        self, client, test_user, test_token, monkeypatch
    ):
        monkeypatch.setenv("APP_GOOGLE_CLIENT_ID", "gid")
        monkeypatch.setenv("APP_GOOGLE_CLIENT_SECRET", "gsecret")
        url = await _authorize(client, test_token, slug="google_gmail")
        query = parse_qs(urlsplit(url).query)
        assert url.startswith("https://accounts.google.com/")
        assert query["redirect_uri"][0].endswith(
            "/api/v1/connections/google-gmail/callback"
        )

    async def test_mcp_oauth_url_has_pkce_resource_state_and_cid(
        self, client, test_user, test_token, monkeypatch
    ):
        FakeOAuthWorld(monkeypatch)
        url = await _authorize(client, test_token)
        query = parse_qs(urlsplit(url).query)
        assert url.startswith(f"{AS}/authorize?")
        assert query["client_id"] == ["dyn-client-1"]
        assert query["code_challenge_method"] == ["S256"]
        assert query["resource"]
        assert query["redirect_uri"][0].endswith("/api/v1/connectors/notion/callback")
        assert "code_verifier" not in url
        assert oauth_flow.decode_state(query["state"][0]).client_id == "dyn-client-1"

    async def test_registration_happens_once(
        self, client, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        await _authorize(client, test_token)
        await _authorize(client, test_token)
        registrations = [r for r in world.requests if str(r.url) == f"{AS}/register"]
        assert len(registrations) == 1
        body = json.loads(registrations[0].content)
        assert body["client_name"] == "Fleetmule"
        assert body["token_endpoint_auth_method"] == "none"
        assert "refresh_token" in body["grant_types"]

    async def test_server_without_dcr_is_502(
        self, client, test_user, test_token, monkeypatch
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url).endswith("/.well-known/oauth-authorization-server"):
                return httpx.Response(
                    200,
                    json={
                        "issuer": NOTION_ORIGIN,
                        "authorization_endpoint": f"{AS}/authorize",
                        "token_endpoint": f"{AS}/token",
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            http,
            "make_client",
            lambda timeout=10.0: httpx.AsyncClient(transport=transport),
        )
        response = await client.post(
            "/api/v1/users/me/connectors/notion/authorize", headers=_auth(test_token)
        )
        assert response.status_code == 502
        assert response.json()["detail"]["code"] == "registration_unsupported"

    async def test_preregistered_without_env_is_not_configured(
        self, client, test_user, test_token, monkeypatch
    ):
        defn = get_connector("slack")
        if defn.coming_soon:
            pytest.skip("slack is coming_soon in this catalog")
        monkeypatch.delenv(defn.oauth.client_id_env, raising=False)
        response = await client.post(
            "/api/v1/users/me/connectors/slack/authorize", headers=_auth(test_token)
        )
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "not_configured"

    async def test_preregistered_with_env_builds_vendor_url(
        self, client, test_user, test_token, monkeypatch
    ):
        defn = get_connector("slack")
        if defn.coming_soon:
            pytest.skip("slack is coming_soon in this catalog")
        monkeypatch.setenv(defn.oauth.client_id_env, "slack-id")
        monkeypatch.setenv(defn.oauth.client_secret_env, "slack-secret")
        url = await _authorize(client, test_token, slug="slack")
        query = parse_qs(urlsplit(url).query)
        assert url.startswith(defn.oauth.authorize_url)
        assert query["client_id"] == ["slack-id"]
        assert "resource" not in query
        assert "slack-secret" not in url


# ── callback (unauthenticated, exchanges nothing) ────────────────────────────


class TestCallback:
    async def test_valid_callback_forwards_to_complete_page_without_exchanging(
        self, client, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        url = await _authorize(client, test_token)
        state = _state_of(url)
        response = await client.get(
            "/api/v1/connectors/notion/callback",
            params={"code": "abc", "state": state, "iss": AS},
            follow_redirects=False,
        )
        assert response.status_code == 302
        target = urlsplit(response.headers["location"])
        assert target.path == "/settings/connectors/complete"
        query = parse_qs(target.query)
        assert query["slug"] == ["notion"]
        assert query["code"] == ["abc"]
        assert query["state"] == [state]
        assert query["iss"] == [AS]
        assert world.token_requests() == []  # nothing was exchanged

    async def test_provider_denied(self, client, test_user, test_token, monkeypatch):
        FakeOAuthWorld(monkeypatch)
        url = await _authorize(client, test_token, return_to="chat")
        response = await client.get(
            "/api/v1/connectors/notion/callback",
            params={"error": "access_denied", "state": _state_of(url)},
            follow_redirects=False,
        )
        location = response.headers["location"]
        assert urlsplit(location).path == "/chat"
        assert parse_qs(urlsplit(location).query) == {
            "connect_error": ["consent_denied"],
            "connector": ["notion"],
        }

    async def test_bad_state(self, client):
        response = await client.get(
            "/api/v1/connectors/notion/callback",
            params={"code": "x", "state": "garbage"},
            follow_redirects=False,
        )
        assert "connect_error=expired_state" in response.headers["location"]

    async def test_state_for_other_connector_is_rejected(
        self, client, test_user, test_token, monkeypatch
    ):
        FakeOAuthWorld(monkeypatch)
        url = await _authorize(client, test_token, slug="notion")
        response = await client.get(
            "/api/v1/connectors/linear/callback",
            params={"code": "x", "state": _state_of(url)},
            follow_redirects=False,
        )
        assert "connect_error=invalid_callback" in response.headers["location"]

    async def test_unknown_slug_is_not_echoed_into_the_redirect(self, client):
        response = await client.get(
            "/api/v1/connectors/x%26foo%3Dbar%23z/callback",
            params={"error": "boom"},
            follow_redirects=False,
        )
        location = response.headers["location"]
        query = parse_qs(urlsplit(location).query)
        assert query == {"connect_error": ["provider_error"]}
        assert "foo" not in location
        assert "#" not in location


# ── complete (authenticated, binds the flow to the signed-in user) ───────────


class TestComplete:
    async def test_happy_path_stores_connection_and_returns_card(
        self, client, db, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        state = _state_of(await _authorize(client, test_token, return_to="chat"))
        response = await _complete(client, test_token, state)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["return_to"] == "chat"
        assert body["card"]["slug"] == "notion"
        assert body["card"]["connection"]["status"] == "active"
        [call] = world.token_requests()
        assert call["grant_type"] == ["authorization_code"]
        assert call["code"] == ["the-code"]
        assert call["code_verifier"]  # PKCE verifier recovered from state
        assert call["resource"]
        connection = await user_connection_service.get_connection(
            db, test_user.id, "notion"
        )
        assert connection.status == ConnectionStatus.active
        assert connection.access_token_decrypted == "at-1"
        assert connection.refresh_token_decrypted == "rt-1"
        assert connection.access_token_expires_at is not None
        assert connection.credential_metadata["client_id"] == "dyn-client-1"

    async def test_another_users_state_is_refused_and_stores_nothing(
        self, client, db, test_user, admin_user, test_token, admin_token, monkeypatch
    ):
        """The account-linking CSRF: A mints a state, V (logged in) completes it."""
        world = FakeOAuthWorld(monkeypatch)
        state_of_a = _state_of(await _authorize(client, test_token))
        response = await _complete(client, admin_token, state_of_a)
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "state_user_mismatch"
        assert world.token_requests() == []
        for user in (test_user, admin_user):
            assert (
                await user_connection_service.get_connection(db, user.id, "notion")
                is None
            )
        # The refusal did not burn A's state: A can still finish.
        assert (await _complete(client, test_token, state_of_a)).status_code == 200

    async def test_requires_auth(self, client):
        response = await client.post(
            "/api/v1/users/me/connectors/notion/complete",
            json={"code": "c", "state": "s"},
        )
        assert response.status_code == 401

    async def test_replay_is_refused(self, client, test_user, test_token, monkeypatch):
        FakeOAuthWorld(monkeypatch)
        state = _state_of(await _authorize(client, test_token))
        assert (await _complete(client, test_token, state)).status_code == 200
        again = await _complete(client, test_token, state)
        assert again.status_code == 409
        assert again.json()["detail"]["code"] == "state_already_used"

    async def test_garbage_state(self, client, test_user, test_token):
        response = await _complete(client, test_token, "garbage")
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "expired_state"

    async def test_state_for_another_slug(
        self, client, test_user, test_token, monkeypatch
    ):
        FakeOAuthWorld(monkeypatch)
        state = _state_of(await _authorize(client, test_token, slug="notion"))
        response = await _complete(client, test_token, state, slug="linear")
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_callback"

    async def test_exchange_failure_stores_nothing(
        self, client, db, test_user, test_token, monkeypatch
    ):
        FakeOAuthWorld(
            monkeypatch,
            token_status=400,
            token_body={"error": "invalid_grant"},
        )
        user_id = test_user.id
        state = _state_of(await _authorize(client, test_token))
        response = await _complete(client, test_token, state)
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "exchange_failed"
        assert (
            await user_connection_service.get_connection(db, user_id, "notion") is None
        )

    async def test_token_endpoint_redirect_is_never_followed(
        self, client, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch, redirect="https://evil.example/steal")
        state = _state_of(await _authorize(client, test_token))
        response = await _complete(client, test_token, state)
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "exchange_failed"
        assert all(r.url.host != "evil.example" for r in world.requests)

    async def test_issuer_mismatch(self, client, test_user, test_token, monkeypatch):
        world = FakeOAuthWorld(monkeypatch)
        state = _state_of(await _authorize(client, test_token))
        response = await _complete(
            client, test_token, state, iss="https://evil.example"
        )
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "issuer_mismatch"
        assert world.token_requests() == []

    async def test_missing_iss_when_server_advertises_it(
        self, client, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        world.iss_flag = True
        state = _state_of(await _authorize(client, test_token))
        response = await _complete(client, test_token, state)
        assert response.json()["detail"]["code"] == "issuer_mismatch"

    async def test_replaced_registration_fails_without_deleting_anything(
        self, client, db, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        state = _state_of(await _authorize(client, test_token))  # cid = client 1
        await mcp_oauth_client_service.save_registration(
            db,
            "notion",
            issuer=AS,
            authorization_endpoint=f"{AS}/authorize",
            token_endpoint=f"{AS}/token",
            client_id="dyn-client-2",
            redirect_uri="http://localhost:8000/api/v1/connectors/notion/callback",
        )
        # The endpoint rolls back on failure and shares this session, which
        # undoes every row in this test's transaction, so the registration
        # cannot be read back afterwards: assert nothing tried to delete it.
        deleted: list[str] = []

        async def _spy_delete(_db, slug):
            deleted.append(slug)
            return True

        monkeypatch.setattr(mcp_oauth_client_service, "delete", _spy_delete)
        response = await _complete(client, test_token, state)
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "registration_stale"
        assert world.token_requests() == []
        assert deleted == []

    async def test_invalid_client_for_current_registration_drops_it(
        self, client, db, test_user, test_token, monkeypatch
    ):
        FakeOAuthWorld(
            monkeypatch, token_status=401, token_body={"error": "invalid_client"}
        )
        state = _state_of(await _authorize(client, test_token))
        response = await _complete(client, test_token, state)
        assert response.json()["detail"]["code"] == "registration_stale"
        assert await mcp_oauth_client_service.get_by_slug(db, "notion") is None


# ── credentials ──────────────────────────────────────────────────────────────


async def _store_oauth(
    db,
    user_id,
    *,
    expires_in=3600,
    refresh="rt-old",
    slug="notion",
    client_id="c1",
    extra_meta=None,
):
    await user_connection_service.upsert_oauth_connection(
        db,
        user_id,
        slug,
        auth_kind="mcp_oauth",
        access_token="at-stored",
        refresh_token=refresh,
        access_token_expires_at=datetime.now(UTC) + timedelta(seconds=expires_in),
        credential_metadata={
            "client_id": client_id,
            "token_endpoint": f"{AS}/token",
            "token_endpoint_auth_method": "none",
            "resource": get_connector(slug).mcp_url,
            **(extra_meta or {}),
        },
    )
    await db.commit()


class TestCredentials:
    URL = "/api/v1/users/me/connectors/{slug}/credentials"

    async def test_requires_auth(self, client):
        response = await client.get(self.URL.format(slug="notion"))
        assert response.status_code in (401, 403)

    async def test_unknown_slug(self, client, test_user, test_token):
        response = await client.get(
            self.URL.format(slug="nope"), headers=_bot(test_token)
        )
        assert response.status_code == 404

    async def test_not_connected_404(self, client, test_user, test_token):
        response = await client.get(
            self.URL.format(slug="notion"), headers=_bot(test_token)
        )
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "not_connected"

    async def test_valid_stored_token_is_returned_without_refresh(
        self, client, db, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        await _store_oauth(db, test_user.id)
        response = await client.get(
            self.URL.format(slug="notion"), headers=_bot(test_token)
        )
        assert response.status_code == 200
        body = response.json()
        assert body["slug"] == "notion"
        assert body["mcp_url"] == NOTION.mcp_url
        assert body["transport"] in ("streamable_http", "sse")
        assert body["headers"] == {"Authorization": "Bearer at-stored"}
        assert world.token_requests() == []

    async def test_expiring_token_refreshes_and_rotates_with_connection_client(
        self, client, db, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(
            monkeypatch,
            token_body={
                "access_token": "at-new",
                "refresh_token": "rt-new",
                "expires_in": 3600,
            },
        )
        # The connector was re-registered since this grant was issued: refresh
        # must still use the client id stored on the connection.
        await mcp_oauth_client_service.save_registration(
            db,
            "notion",
            issuer=AS,
            authorization_endpoint=f"{AS}/authorize",
            token_endpoint=f"{AS}/token",
            client_id="c2-new-registration",
            redirect_uri="http://localhost:8000/api/v1/connectors/notion/callback",
        )
        await _store_oauth(db, test_user.id, expires_in=30, client_id="c1")
        response = await client.get(
            self.URL.format(slug="notion"), headers=_bot(test_token)
        )
        assert response.status_code == 200
        assert response.json()["headers"] == {"Authorization": "Bearer at-new"}
        [call] = world.token_requests()
        assert call["grant_type"] == ["refresh_token"]
        assert call["refresh_token"] == ["rt-old"]
        assert call["client_id"] == ["c1"]
        connection = await user_connection_service.get_connection(
            db, test_user.id, "notion"
        )
        assert connection.refresh_token_decrypted == "rt-new"
        # Second call is served from the cache: no second token request.
        await client.get(self.URL.format(slug="notion"), headers=_bot(test_token))
        assert len(world.token_requests()) == 1

    async def test_invalid_grant_marks_error_and_409(
        self, client, db, test_user, test_token, monkeypatch
    ):
        FakeOAuthWorld(
            monkeypatch, token_status=400, token_body={"error": "invalid_grant"}
        )
        await _store_oauth(db, test_user.id, expires_in=0)
        response = await client.get(
            self.URL.format(slug="notion"), headers=_bot(test_token)
        )
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "reconnect_required"
        connection = await user_connection_service.get_connection(
            db, test_user.id, "notion"
        )
        assert connection.status == ConnectionStatus.error
        again = await client.get(
            self.URL.format(slug="notion"), headers=_bot(test_token)
        )
        assert again.status_code == 409

    async def test_invalid_client_on_refresh_means_reconnect(
        self, client, db, test_user, test_token, monkeypatch
    ):
        FakeOAuthWorld(
            monkeypatch, token_status=401, token_body={"error": "invalid_client"}
        )
        await _store_oauth(db, test_user.id, expires_in=0)
        response = await client.get(
            self.URL.format(slug="notion"), headers=_bot(test_token)
        )
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "reconnect_required"
        connection = await user_connection_service.get_connection(
            db, test_user.id, "notion"
        )
        assert connection.status == ConnectionStatus.error

    async def test_rotation_race_does_not_kill_the_connection(
        self, db, test_user, monkeypatch
    ):
        """Another process rotates the token between our read and our refresh."""
        await _store_oauth(db, test_user.id, expires_in=0, refresh="rt-old")
        calls: list[str] = []

        async def racing_refresh(client, refresh_token):
            calls.append(refresh_token)
            if refresh_token == "rt-old":
                # The winner commits its rotation, then the server rejects ours.
                await user_connection_service.update_access_token(
                    db,
                    test_user.id,
                    "notion",
                    access_token="at-winner",
                    access_token_expires_at=datetime.now(UTC) + timedelta(hours=1),
                    refresh_token="rt-new",
                )
                await db.commit()
                raise oauth_flow.InvalidGrant("spent")
            raise AssertionError("must not refresh again")

        monkeypatch.setattr(oauth_flow, "refresh_access_token", racing_refresh)
        headers = await credentials.headers_for(db, test_user, "notion")
        assert headers == {"Authorization": "Bearer at-winner"}
        assert calls == ["rt-old"]
        connection = await user_connection_service.get_connection(
            db, test_user.id, "notion"
        )
        assert connection.status == ConnectionStatus.active

    async def test_browser_session_is_refused_for_every_auth_kind(
        self, client, db, test_user, test_token, monkeypatch, bot_key
    ):
        """A user must never read their own tokens or the platform key back."""
        monkeypatch.setenv("APP_GOOGLE_MAPS_MCP_API_KEY", "maps-key")
        await _store_oauth(db, test_user.id)
        for slug in ("notion", "google_maps", "zapier", "samsara"):
            response = await client.get(
                self.URL.format(slug=slug), headers=_auth(test_token)
            )
            assert response.status_code == 403, slug
            assert "maps-key" not in response.text
            assert "at-stored" not in response.text

    async def test_wrong_bot_key_is_refused(
        self, client, test_user, test_token, bot_key
    ):
        response = await client.get(
            self.URL.format(slug="notion"),
            headers={**_auth(test_token), "X-Bot-Api-Key": "nope"},
        )
        assert response.status_code == 403

    async def test_platform_key_is_served_to_the_bot_back_channel(
        self, client, test_user, test_token, monkeypatch
    ):
        monkeypatch.setenv("APP_GOOGLE_MAPS_MCP_API_KEY", "maps-key")
        response = await client.get(
            self.URL.format(slug="google_maps"), headers=_bot(test_token)
        )
        assert response.status_code == 200
        assert response.json()["headers"] == {"X-Goog-Api-Key": "maps-key"}

    async def test_route_is_not_in_the_openapi_schema(self):
        from src.main import app

        schema = app.openapi()
        assert schema.get("paths"), "OpenAPI schema is empty; the check proves nothing"
        assert any("/connectors/" in path for path in schema["paths"])
        assert not any(
            path.endswith("/credentials") and "/connectors/" in path
            for path in schema.get("paths", {})
        )

    async def test_platform_key_headers_helper_for_in_process_callers(
        self, monkeypatch
    ):
        monkeypatch.setenv("APP_GOOGLE_MAPS_MCP_API_KEY", "maps-key")
        assert credentials.platform_key_headers(get_connector("google_maps")) == {
            "X-Goog-Api-Key": "maps-key"
        }

    async def test_platform_key_unset_is_404_for_the_bot(
        self, client, test_user, test_token, monkeypatch
    ):
        monkeypatch.delenv("APP_GOOGLE_MAPS_MCP_API_KEY", raising=False)
        response = await client.get(
            self.URL.format(slug="google_maps"), headers=_bot(test_token)
        )
        assert response.status_code == 404

    async def test_carrier_integration_has_no_credentials(
        self, client, test_user, test_token
    ):
        response = await client.get(
            self.URL.format(slug="samsara"), headers=_bot(test_token)
        )
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "not_applicable"


# ── api key ──────────────────────────────────────────────────────────────────


class TestApiKey:
    URL = "/api/v1/users/me/connectors/zapier/api-key"

    async def test_wrong_auth_kind(self, client, test_user, test_token):
        response = await client.put(
            "/api/v1/users/me/connectors/notion/api-key",
            json={"api_key": "k"},
            headers=_auth(test_token),
        )
        assert response.status_code == 400

    async def test_coming_soon_connector_is_409(self, client, test_user, test_token):
        coming = next(
            (
                c
                for c in list_connectors()
                if c.auth_kind.value == "api_key" and c.coming_soon
            ),
            None,
        )
        if coming is None:
            pytest.skip("no coming_soon api_key connector in this catalog")
        response = await client.put(
            f"/api/v1/users/me/connectors/{coming.slug}/api-key",
            json={"api_key": "k"},
            headers=_auth(test_token),
        )
        assert response.status_code == 409

    @pytest.mark.parametrize(
        "bad", ["", "   ", "a" * 4097, "key\r\nX-Evil: 1", "key\x00"]
    )
    async def test_malformed_keys_are_422(self, client, test_user, test_token, bad):
        response = await client.put(
            self.URL, json={"api_key": bad}, headers=_auth(test_token)
        )
        assert response.status_code == 422

    async def test_rejected_key_is_422_and_not_stored(
        self, client, db, test_user, test_token, monkeypatch
    ):
        async def reject(url, headers):
            raise probe.ProbeAuthRejected("401")

        monkeypatch.setattr(probe, "list_tool_names", reject)
        response = await client.put(
            self.URL, json={"api_key": "bad"}, headers=_auth(test_token)
        )
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "invalid_api_key"
        assert (
            await user_connection_service.get_connection(db, test_user.id, "zapier")
            is None
        )

    async def test_unreachable_server_is_502(
        self, client, test_user, test_token, monkeypatch
    ):
        async def boom(url, headers):
            raise probe.ProbeFailed("timeout")

        monkeypatch.setattr(probe, "list_tool_names", boom)
        response = await client.put(
            self.URL, json={"api_key": "k"}, headers=_auth(test_token)
        )
        assert response.status_code == 502

    async def test_valid_key_is_stored_and_served_as_header(
        self, client, db, test_user, test_token, monkeypatch
    ):
        seen = {}

        async def ok(url, headers):
            seen["headers"] = headers
            return ["list_things"]

        monkeypatch.setattr(probe, "list_tool_names", ok)
        response = await client.put(
            self.URL, json={"api_key": "  zk-123  "}, headers=_auth(test_token)
        )
        assert response.status_code == 200
        card = response.json()
        assert card["slug"] == "zapier"
        assert card["connection"]["status"] == "active"
        assert "zk-123" not in response.text
        defn = get_connector("zapier")
        header = defn.api_key.header_name
        assert seen["headers"] == {header: f"{defn.api_key.value_prefix}zk-123"}

        creds = await client.get(
            "/api/v1/users/me/connectors/zapier/credentials",
            headers=_bot(test_token),
        )
        assert creds.json()["headers"] == seen["headers"]


class TestProbeClassification:
    def test_auth_markers(self):
        # No keyword words: only the status-code match can fire here.
        assert probe.is_auth_failure(RuntimeError("status 401"))
        assert probe.is_auth_failure(RuntimeError("HTTP error 403 from upstream"))
        assert probe.is_auth_failure(RuntimeError("Client error '401 Unauthorized'"))
        assert not probe.is_auth_failure(RuntimeError("connection reset"))
        assert not probe.is_auth_failure(RuntimeError("timeout after 4010 ms"))

    def test_json_rpc_invalid_token_message_is_an_auth_failure(self):
        # Zapier's real reply to a bad key once the HTTP status is lost (mcp 2.3).
        msg = "Invalid OAuth token - please re-authenticate"
        assert probe.is_auth_failure(RuntimeError(msg))
        assert not probe.is_auth_failure(RuntimeError("502 bad gateway"))

    def test_json_rpc_auth_error_status_is_read_from_data(self):
        class _Err:
            data = {"authError": {"status": 401}}

        class _McpError(Exception):
            error = _Err()

        assert probe.is_auth_failure(_McpError("opaque"))

    def test_exception_groups_are_searched(self):
        inner = RuntimeError("upstream replied 403")
        assert probe.is_auth_failure(ExceptionGroup("tg", [inner]))


# ── disconnect ───────────────────────────────────────────────────────────────


class TestDisconnect:
    async def test_delete_revokes_with_refresh_hint_and_removes_connection(
        self, client, db, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        await _store_oauth(
            db, test_user.id, extra_meta={"revocation_endpoint": f"{AS}/revoke"}
        )
        await token_cache.put(test_user.id, "notion", "cached", 60)

        response = await client.delete(
            "/api/v1/users/me/connectors/notion", headers=_auth(test_token)
        )
        assert response.status_code == 204
        [revoke] = [r for r in world.requests if str(r.url) == f"{AS}/revoke"]
        form = parse_qs(revoke.content.decode())
        assert form["token"] == ["rt-old"]
        assert form["token_type_hint"] == ["refresh_token"]
        assert (
            await user_connection_service.get_connection(db, test_user.id, "notion")
            is None
        )
        assert await token_cache.get(test_user.id, "notion") is None

    async def test_delete_not_connected_404(self, client, test_user, test_token):
        response = await client.delete(
            "/api/v1/users/me/connectors/notion", headers=_auth(test_token)
        )
        assert response.status_code == 404

    async def test_platform_key_cannot_be_disconnected(
        self, client, test_user, test_token
    ):
        response = await client.delete(
            "/api/v1/users/me/connectors/google_maps", headers=_auth(test_token)
        )
        assert response.status_code == 400

    async def test_legacy_connections_list_ignores_catalog_rows(
        self, client, db, test_user, test_token
    ):
        await _store_oauth(db, test_user.id)
        response = await client.get(
            "/api/v1/users/me/connections", headers=_auth(test_token)
        )
        assert response.status_code == 200
        assert response.json() == []


class TestGooglePolicyParity:
    def test_catalog_google_scopes_match_token_service(self):
        """Google scopes in the catalog and in PROVIDER_SCOPES must not drift."""
        from fleetmule_core.connectors.catalog import list_connectors
        from fleetmule_core.models.user_connection import ConnectorProvider

        from src.services import connector_token_service

        for defn in list_connectors():
            if defn.auth_kind.value != "google":
                continue
            expected = set(
                connector_token_service.provider_scopes(ConnectorProvider(defn.slug))
            )
            assert set(defn.oauth.scopes) == expected
