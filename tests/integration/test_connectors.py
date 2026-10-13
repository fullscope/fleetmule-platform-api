"""Integration tests for the Molly connectors directory endpoints.

Outbound HTTP (discovery, DCR, token endpoint) is mocked through
``src.services.connectors.http.make_client``; the live MCP handshake used to
validate API keys is mocked at ``probe.list_tool_names``.
"""

from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

pytest.importorskip("fleetmule_core.connectors")
pytest.importorskip("fleetmule_core.services.mcp_oauth_client_service")

from fleetmule_core.connectors.catalog import get_connector  # noqa: E402
from fleetmule_core.models.user_connection import ConnectionStatus  # noqa: E402
from fleetmule_core.services import user_connection_service  # noqa: E402

from src.services.connectors import http, probe, token_cache  # noqa: E402

AS = "https://auth.example.com"


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _no_redis(monkeypatch):
    token_cache.reset_for_tests()
    monkeypatch.setattr(token_cache, "_redis", lambda: None)


class FakeOAuthWorld:
    """A mock authorization server + MCP server for one connector."""

    def __init__(self, monkeypatch, *, token_status=200, token_body=None):
        self.requests: list[httpx.Request] = []
        self.token_status = token_status
        self.token_body = token_body or {
            "access_token": "at-1",
            "refresh_token": "rt-1",
            "expires_in": 3600,
            "scope": "read",
        }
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
                    "code_challenge_methods_supported": ["S256"],
                    "token_endpoint_auth_methods_supported": ["none"],
                },
            )
        if "oauth-protected-resource" in url:
            return httpx.Response(200, json={"authorization_servers": [AS]})
        if url == f"{AS}/register":
            return httpx.Response(201, json={"client_id": "dyn-client-1"})
        if url == f"{AS}/token":
            return httpx.Response(self.token_status, json=self.token_body)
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
        assert notion["read_only"] is True
        assert notion["molly_hint"]
        assert notion["connection"]["status"] == "not_connected"
        assert notion["carrier_integration"] is None
        assert by_slug["google_maps"]["connection"]["status"] == "built_in"
        assert by_slug["samsara"]["connection"]["status"] == "carrier_managed"
        assert by_slug["zapier"]["api_key_label"]
        # No secret material anywhere.
        assert "token" not in response.text.lower().replace("token_", "")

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
        assert "at" not in notion["connection"].values()


# ── authorize + callback ─────────────────────────────────────────────────────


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

    async def test_mcp_oauth_url_has_pkce_resource_and_state(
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

    async def test_registration_happens_once(
        self, client, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        await _authorize(client, test_token)
        await _authorize(client, test_token)
        registrations = [r for r in world.requests if str(r.url) == f"{AS}/register"]
        assert len(registrations) == 1
        import json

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
                        "issuer": AS,
                        "authorization_endpoint": f"{AS}/authorize",
                        "token_endpoint": f"{AS}/token",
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
        monkeypatch.delenv("APP_SLACK_OAUTH_CLIENT_ID", raising=False)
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


class TestCallback:
    async def _connect(
        self, client, token, world_kwargs, monkeypatch, return_to="settings"
    ):
        world = FakeOAuthWorld(monkeypatch, **world_kwargs)
        url = await _authorize(client, token, return_to=return_to)
        response = await client.get(
            "/api/v1/connectors/notion/callback",
            params={"code": "the-code", "state": _state_of(url)},
            follow_redirects=False,
        )
        return world, response

    async def test_happy_path_stores_connection_and_redirects(
        self, client, db, test_user, test_token, monkeypatch
    ):
        world, response = await self._connect(client, test_token, {}, monkeypatch)
        assert response.status_code == 302
        assert response.headers["location"].endswith(
            "/settings/connectors?connected=notion"
        )
        [token_call] = world.token_requests()
        assert token_call["grant_type"] == ["authorization_code"]
        assert token_call["code"] == ["the-code"]
        assert token_call["code_verifier"]  # PKCE verifier recovered from state
        assert token_call["resource"]
        connection = await user_connection_service.get_connection(
            db, test_user.id, "notion"
        )
        assert connection.status == ConnectionStatus.active
        assert connection.access_token_decrypted == "at-1"
        assert connection.refresh_token_decrypted == "rt-1"
        assert connection.access_token_expires_at is not None

    async def test_chat_and_onboarding_return_targets(
        self, client, test_user, test_token, monkeypatch
    ):
        _, response = await self._connect(
            client, test_token, {}, monkeypatch, return_to="chat"
        )
        assert "/chat?connected=notion" in response.headers["location"]

    async def test_provider_denied(self, client, test_user, test_token, monkeypatch):
        FakeOAuthWorld(monkeypatch)
        url = await _authorize(client, test_token)
        response = await client.get(
            "/api/v1/connectors/notion/callback",
            params={"error": "access_denied", "state": _state_of(url)},
            follow_redirects=False,
        )
        assert response.status_code == 302
        assert (
            "connect_error=consent_denied&connector=notion"
            in (response.headers["location"])
        )

    async def test_bad_state(self, client):
        response = await client.get(
            "/api/v1/connectors/notion/callback",
            params={"code": "x", "state": "garbage"},
            follow_redirects=False,
        )
        assert response.status_code == 302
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

    async def test_exchange_failure_redirects_and_stores_nothing(
        self, client, db, test_user, test_token, monkeypatch
    ):
        _, response = await self._connect(
            client,
            test_token,
            {"token_status": 400, "token_body": {"error": "invalid_grant"}},
            monkeypatch,
        )
        assert "connect_error=exchange_failed" in response.headers["location"]
        assert (
            await user_connection_service.get_connection(db, test_user.id, "notion")
            is None
        )

    async def test_state_does_not_carry_user_into_other_account(
        self, client, db, test_user, admin_user, test_token, monkeypatch
    ):
        _, response = await self._connect(client, test_token, {}, monkeypatch)
        assert response.status_code == 302
        assert (
            await user_connection_service.get_connection(db, admin_user.id, "notion")
            is None
        )


# ── credentials ──────────────────────────────────────────────────────────────


async def _store_oauth(
    db, user_id, *, expires_in=3600, refresh="rt-old", slug="notion"
):
    await user_connection_service.upsert_oauth_connection(
        db,
        user_id,
        slug,
        auth_kind="mcp_oauth",
        access_token="at-stored",
        refresh_token=refresh,
        access_token_expires_at=datetime.now(UTC) + timedelta(seconds=expires_in),
        credential_metadata={"client_id": "dyn-client-1"},
    )
    await db.commit()


class TestCredentials:
    URL = "/api/v1/users/me/connectors/{slug}/credentials"

    async def test_requires_auth(self, client):
        assert (await client.get(self.URL.format(slug="notion"))).status_code == 401

    async def test_unknown_slug(self, client, test_user, test_token):
        response = await client.get(
            self.URL.format(slug="nope"), headers=_auth(test_token)
        )
        assert response.status_code == 404

    async def test_not_connected_404(self, client, test_user, test_token):
        response = await client.get(
            self.URL.format(slug="notion"), headers=_auth(test_token)
        )
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "not_connected"

    async def test_valid_stored_token_is_returned_without_refresh(
        self, client, db, test_user, test_token, monkeypatch
    ):
        world = FakeOAuthWorld(monkeypatch)
        await _store_oauth(db, test_user.id)
        response = await client.get(
            self.URL.format(slug="notion"), headers=_auth(test_token)
        )
        assert response.status_code == 200
        body = response.json()
        assert body["slug"] == "notion"
        assert body["mcp_url"] == get_connector("notion").mcp_url
        assert body["transport"] in ("streamable_http", "sse")
        assert body["headers"] == {"Authorization": "Bearer at-stored"}
        assert world.token_requests() == []

    async def test_expiring_token_refreshes_and_rotates(
        self, client, db, test_user, test_token, monkeypatch
    ):
        from fleetmule_core.services import mcp_oauth_client_service

        world = FakeOAuthWorld(
            monkeypatch,
            token_body={
                "access_token": "at-new",
                "refresh_token": "rt-new",
                "expires_in": 3600,
            },
        )
        await mcp_oauth_client_service.save_registration(
            db,
            "notion",
            issuer=AS,
            authorization_endpoint=f"{AS}/authorize",
            token_endpoint=f"{AS}/token",
            client_id="dyn-client-1",
            redirect_uri="http://localhost:8000/api/v1/connectors/notion/callback",
            resource=get_connector("notion").mcp_url,
        )
        await _store_oauth(db, test_user.id, expires_in=30)  # inside the 60 s skew
        response = await client.get(
            self.URL.format(slug="notion"), headers=_auth(test_token)
        )
        assert response.status_code == 200
        assert response.json()["headers"] == {"Authorization": "Bearer at-new"}
        [call] = world.token_requests()
        assert call["grant_type"] == ["refresh_token"]
        assert call["refresh_token"] == ["rt-old"]
        connection = await user_connection_service.get_connection(
            db, test_user.id, "notion"
        )
        assert connection.refresh_token_decrypted == "rt-new"
        # Second call is served from the cache: no second token request.
        await client.get(self.URL.format(slug="notion"), headers=_auth(test_token))
        assert len(world.token_requests()) == 1

    async def test_invalid_grant_marks_error_and_409(
        self, client, db, test_user, test_token, monkeypatch
    ):
        from fleetmule_core.services import mcp_oauth_client_service

        FakeOAuthWorld(
            monkeypatch, token_status=400, token_body={"error": "invalid_grant"}
        )
        await mcp_oauth_client_service.save_registration(
            db,
            "notion",
            issuer=AS,
            authorization_endpoint=f"{AS}/authorize",
            token_endpoint=f"{AS}/token",
            client_id="dyn-client-1",
            redirect_uri="http://localhost:8000/api/v1/connectors/notion/callback",
        )
        await _store_oauth(db, test_user.id, expires_in=0)
        response = await client.get(
            self.URL.format(slug="notion"), headers=_auth(test_token)
        )
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "reconnect_required"
        connection = await user_connection_service.get_connection(
            db, test_user.id, "notion"
        )
        assert connection.status == ConnectionStatus.error
        # And it stays 409 until the user reconnects.
        again = await client.get(
            self.URL.format(slug="notion"), headers=_auth(test_token)
        )
        assert again.status_code == 409

    async def test_platform_key_headers(
        self, client, test_user, test_token, monkeypatch
    ):
        monkeypatch.setenv("APP_GOOGLE_MAPS_MCP_API_KEY", "maps-key")
        response = await client.get(
            self.URL.format(slug="google_maps"), headers=_auth(test_token)
        )
        assert response.status_code == 200
        assert response.json()["headers"] == {"X-Goog-Api-Key": "maps-key"}

    async def test_platform_key_unset_is_404(
        self, client, test_user, test_token, monkeypatch
    ):
        monkeypatch.delenv("APP_GOOGLE_MAPS_MCP_API_KEY", raising=False)
        response = await client.get(
            self.URL.format(slug="google_maps"), headers=_auth(test_token)
        )
        assert response.status_code == 404

    async def test_carrier_integration_has_no_credentials(
        self, client, test_user, test_token
    ):
        response = await client.get(
            self.URL.format(slug="samsara"), headers=_auth(test_token)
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
            headers=_auth(test_token),
        )
        assert creds.json()["headers"] == seen["headers"]


class TestProbeClassification:
    def test_auth_markers(self):
        assert probe.is_auth_failure(RuntimeError("Client error '401 Unauthorized'"))
        assert not probe.is_auth_failure(RuntimeError("connection reset"))

    def test_exception_groups_are_searched(self):
        inner = RuntimeError("HTTP 403 Forbidden")
        assert probe.is_auth_failure(ExceptionGroup("tg", [inner]))


# ── disconnect ───────────────────────────────────────────────────────────────


class TestDisconnect:
    async def test_delete_removes_connection_and_cache(
        self, client, db, test_user, test_token, monkeypatch
    ):
        FakeOAuthWorld(monkeypatch)
        await _store_oauth(db, test_user.id)
        await token_cache.put(test_user.id, "notion", "cached", 60)
        response = await client.delete(
            "/api/v1/users/me/connectors/notion", headers=_auth(test_token)
        )
        assert response.status_code == 204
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
