"""Unit tests for the generic connector engine (discovery, DCR, PKCE/state, cache).

HTTP is mocked at ``src.services.connectors.http.make_client``; nothing here
touches the network or Redis.
"""

import base64
import hashlib

import httpx
import jwt
import pytest

pytest.importorskip("fleetmule_core.connectors")
pytest.importorskip("fleetmule_core.services.mcp_oauth_client_service")

from src.services.connectors import (  # noqa: E402
    discovery,
    http,
    oauth_flow,
    token_cache,
)
from src.services.connectors.errors import DiscoveryError  # noqa: E402

MCP = "https://mcp.example.com/mcp"


def install_http(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        http,
        "make_client",
        lambda timeout=10.0: httpx.AsyncClient(
            transport=transport, follow_redirects=False
        ),
    )


def as_doc(base="https://auth.example.com", **extra):
    return {
        "issuer": base,
        "authorization_endpoint": f"{base}/authorize",
        "token_endpoint": f"{base}/token",
        "registration_endpoint": f"{base}/register",
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
        **extra,
    }


class TestParsing:
    def test_www_authenticate_resource_metadata_and_scope(self):
        header = (
            'Bearer realm="mcp", resource_metadata='
            '"https://mcp.example.com/.well-known/oauth-protected-resource/mcp", '
            'scope="read write"'
        )
        meta, scope = discovery.parse_www_authenticate(header)
        assert meta.endswith("/oauth-protected-resource/mcp")
        assert scope == "read write"

    def test_www_authenticate_absent(self):
        assert discovery.parse_www_authenticate(None) == (None, None)
        assert discovery.parse_www_authenticate("Bearer") == (None, None)

    def test_protected_resource_candidates_path_first(self):
        assert discovery.protected_resource_candidates(MCP) == [
            "https://mcp.example.com/.well-known/oauth-protected-resource/mcp",
            "https://mcp.example.com/.well-known/oauth-protected-resource",
        ]

    def test_auth_server_candidates_with_path(self):
        urls = discovery.auth_server_candidates("https://a.example.com/tenant1")
        assert urls[0] == (
            "https://a.example.com/.well-known/oauth-authorization-server/tenant1"
        )
        assert len(urls) == 3

    def test_canonical_resource(self):
        assert (
            discovery.canonical_resource("HTTPS://MCP.Example.com/mcp/")
            == "https://mcp.example.com/mcp"
        )


class TestDiscover:
    async def test_discovers_via_www_authenticate(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(
                    401,
                    headers={
                        "www-authenticate": (
                            'Bearer resource_metadata="https://mcp.example.com/prm"'
                        )
                    },
                )
            if str(request.url) == "https://mcp.example.com/prm":
                return httpx.Response(
                    200,
                    json={
                        "resource": MCP,
                        "authorization_servers": ["https://auth.example.com"],
                        "scopes_supported": ["read"],
                    },
                )
            if str(request.url).endswith("/oauth-authorization-server"):
                return httpx.Response(200, json=as_doc())
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        result = await discovery.discover(MCP)
        assert result.resource == MCP
        assert result.auth_server.token_endpoint == "https://auth.example.com/token"
        assert result.resource_scopes_supported == ("read",)

    async def test_falls_back_to_well_known_and_oidc(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if request.method == "POST":
                return httpx.Response(200)  # not a 401: no challenge
            if url.endswith("/oauth-protected-resource/mcp"):
                return httpx.Response(
                    200, json={"authorization_servers": ["https://auth.example.com"]}
                )
            if url.endswith("/openid-configuration"):
                return httpx.Response(200, json=as_doc())
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        result = await discovery.discover(MCP)
        assert result.auth_server.registration_endpoint.endswith("/register")

    async def test_no_prm_uses_server_origin_as_issuer(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url) == (
                "https://mcp.example.com/.well-known/oauth-authorization-server"
            ):
                return httpx.Response(200, json=as_doc("https://mcp.example.com"))
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        result = await discovery.discover(MCP)
        assert result.auth_server.issuer == "https://mcp.example.com"

    async def test_rejects_server_without_s256(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth-authorization-server" in str(request.url):
                return httpx.Response(
                    200,
                    json=as_doc(
                        "https://mcp.example.com",
                        code_challenge_methods_supported=["plain"],
                    ),
                )
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError):
            await discovery.discover(MCP)

    async def test_unsafe_endpoint_in_metadata_is_rejected(self, monkeypatch):
        from fleetmule_core.services.mcp_connector_service import (
            ConnectorValidationError,
        )

        async def fake_validate(url, *, allow_insecure=False):
            if "169.254" in url:
                raise ConnectorValidationError("private address")

        monkeypatch.setattr(http, "validate_connector_url", fake_validate)

        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth-authorization-server" in str(request.url):
                doc = as_doc("https://mcp.example.com")
                doc["token_endpoint"] = "https://169.254.169.254/token"
                return httpx.Response(200, json=doc)
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError, match="unsafe"):
            await discovery.discover(MCP)


class TestPkceAndState:
    def test_pkce_challenge_is_s256_of_verifier(self):
        verifier, challenge = oauth_flow.new_pkce()
        digest = hashlib.sha256(verifier.encode()).digest()
        assert challenge == base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        assert 43 <= len(verifier) <= 128

    def test_state_round_trip_hides_verifier(self):
        verifier, _ = oauth_flow.new_pkce()
        token = oauth_flow.create_state(7, "notion", "chat", verifier)
        claims = jwt.decode(token, options={"verify_signature": False})
        assert verifier not in str(claims)  # encrypted inside the JWT
        decoded = oauth_flow.decode_state(token)
        assert decoded.user_id == 7
        assert decoded.slug == "notion"
        assert decoded.return_to == "chat"
        assert decoded.code_verifier == verifier

    def test_state_rejects_other_token_types(self):
        from src.services import connector_token_service

        google_state = connector_token_service.create_state_token(1)
        with pytest.raises(jwt.InvalidTokenError):
            oauth_flow.decode_state(google_state)

    def test_state_rejects_garbage(self):
        with pytest.raises(jwt.InvalidTokenError):
            oauth_flow.decode_state("not-a-jwt")


class TestTokenCacheFallback:
    async def test_in_process_fallback_when_redis_missing(self, monkeypatch):
        token_cache.reset_for_tests()
        monkeypatch.setattr(token_cache, "_redis", lambda: None)
        await token_cache.put(1, "notion", "tok", 60)
        assert await token_cache.get(1, "notion") == "tok"
        await token_cache.drop(1, "notion")
        assert await token_cache.get(1, "notion") is None

    async def test_non_positive_ttl_is_not_cached(self, monkeypatch):
        token_cache.reset_for_tests()
        monkeypatch.setattr(token_cache, "_redis", lambda: None)
        await token_cache.put(1, "notion", "tok", 0)
        assert await token_cache.get(1, "notion") is None


class TestWebSurfaceHeaders:
    async def test_no_user_returns_none(self):
        from types import SimpleNamespace

        from src.services.chat.web_surface import WebSurface

        surface = WebSurface()
        assert (
            await surface.connector_headers_for_slug(SimpleNamespace(user=None), "x")
            is None
        )


class TestDiscoveryHardening:
    async def test_issuer_mismatch_is_rejected(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth-authorization-server" in str(request.url):
                return httpx.Response(200, json=as_doc("https://other.example.com"))
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError, match="issuer mismatch"):
            await discovery.discover(MCP)

    async def test_missing_pkce_advertisement_is_rejected(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth-authorization-server" in str(request.url):
                doc = as_doc("https://mcp.example.com")
                del doc["code_challenge_methods_supported"]
                return httpx.Response(200, json=doc)
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError, match="S256"):
            await discovery.discover(MCP)

    async def test_resource_mismatch_is_rejected(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if request.method == "POST":
                return httpx.Response(200)
            if "oauth-protected-resource" in url:
                return httpx.Response(
                    200,
                    json={
                        "resource": "https://evil.example.com/mcp",
                        "authorization_servers": ["https://auth.example.com"],
                    },
                )
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError, match="resource mismatch"):
            await discovery.discover(MCP)

    async def test_origin_level_resource_covers_a_path(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if request.method == "POST":
                return httpx.Response(200)
            if "oauth-protected-resource" in url:
                return httpx.Response(
                    200,
                    json={
                        "resource": "https://mcp.example.com",
                        "authorization_servers": ["https://auth.example.com"],
                    },
                )
            if url.endswith("/oauth-authorization-server"):
                return httpx.Response(200, json=as_doc())
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        result = await discovery.discover(MCP)
        assert result.auth_server.issuer == "https://auth.example.com"

    async def test_iss_parameter_support_is_recorded(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth-authorization-server" in str(request.url):
                doc = as_doc("https://mcp.example.com")
                doc["authorization_response_iss_parameter_supported"] = True
                return httpx.Response(200, json=doc)
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        assert (await discovery.discover(MCP)).auth_server.iss_parameter_supported


class TestHttpRedirectAndSizePolicy:
    async def test_post_never_follows_redirects(self, monkeypatch):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(302, headers={"location": "https://evil.example/x"})

        install_http(monkeypatch, handler)
        response = await http.request(
            "POST", "https://a.example.com/token", data={"x": "1"}
        )
        assert response.status_code == 302
        assert seen == ["https://a.example.com/token"]

    async def test_get_follows_same_origin_only(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/start":
                return httpx.Response(302, headers={"location": "/final"})
            if request.url.path == "/final":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        assert await http.get_json("https://a.example.com/start") == {"ok": True}

    async def test_cross_origin_get_redirect_is_refused(self, monkeypatch):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.host)
            return httpx.Response(302, headers={"location": "https://evil.example/x"})

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError):
            await http.get_json("https://a.example.com/start")
        assert seen == ["a.example.com"]

    async def test_userinfo_in_redirect_is_refused(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                302, headers={"location": "https://u:p@a.example.com/x"}
            )

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError):
            await http.get_json("https://a.example.com/start")

    async def test_oversized_body_is_refused(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"x" * (http.MAX_BODY_BYTES + 1))

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError, match="too large"):
            await http.get_json("https://a.example.com/big")


class TestTokenCacheHardening:
    async def test_ttl_is_capped(self, monkeypatch):
        import time

        token_cache.reset_for_tests()
        monkeypatch.setattr(token_cache, "_redis", lambda: None)
        await token_cache.put(1, "notion", "tok", 10_000)
        deadline, _ = token_cache._local[(1, "notion")]
        assert deadline - time.monotonic() <= token_cache.MAX_TTL_SECONDS

    async def test_claim_once(self, monkeypatch):
        token_cache.reset_for_tests()
        monkeypatch.setattr(token_cache, "_redis", lambda: None)
        assert await token_cache.claim_once("state:abc", 60) is True
        assert await token_cache.claim_once("state:abc", 60) is False
        assert await token_cache.claim_once("state:def", 60) is True

    async def test_refresh_lock_serialises_same_key(self, monkeypatch):
        import asyncio

        token_cache.reset_for_tests()
        monkeypatch.setattr(token_cache, "_redis", lambda: None)
        order = []

        async def worker(name):
            async with token_cache.refresh_lock(1, "notion"):
                order.append(f"{name}-in")
                await asyncio.sleep(0.02)
                order.append(f"{name}-out")

        await asyncio.gather(worker("a"), worker("b"))
        assert order in (
            ["a-in", "a-out", "b-in", "b-out"],
            ["b-in", "b-out", "a-in", "a-out"],
        )


class TestStateAudienceAndClientBinding:
    def test_state_carries_client_id(self):
        token = oauth_flow.create_state(1, "notion", "settings", "v", client_id="c9")
        assert oauth_flow.decode_state(token).client_id == "c9"

    def test_token_without_audience_is_rejected(self):
        from src.core.security import TokenPurpose, signing_key
        from src.settings import get_settings

        forged = jwt.encode(
            {"type": oauth_flow.STATE_TOKEN_TYPE, "sub": "1", "slug": "notion"},
            signing_key(TokenPurpose.CONNECTOR_GENERIC_OAUTH_STATE),
            algorithm=get_settings().ALGORITHM,
        )
        with pytest.raises(jwt.InvalidTokenError):
            oauth_flow.decode_state(forged)


class TestPkceAssumed:
    @staticmethod
    def _unadvertised(monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth-authorization-server" in str(request.url):
                doc = as_doc("https://mcp.example.com")
                del doc["code_challenge_methods_supported"]
                return httpx.Response(200, json=doc)
            return httpx.Response(404)

        install_http(monkeypatch, handler)

    async def test_unadvertised_pkce_is_refused_by_default(self, monkeypatch):
        self._unadvertised(monkeypatch)
        with pytest.raises(DiscoveryError, match="S256"):
            await discovery.discover(MCP)

    async def test_unadvertised_pkce_proceeds_when_assumed(self, monkeypatch):
        self._unadvertised(monkeypatch)
        result = await discovery.discover(MCP, pkce_assumed=True)
        assert result.auth_server.code_challenge_methods_supported == ()

    async def test_advertised_without_s256_is_refused_even_when_assumed(
        self, monkeypatch
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth-authorization-server" in str(request.url):
                return httpx.Response(
                    200,
                    json=as_doc(
                        "https://mcp.example.com",
                        code_challenge_methods_supported=["plain"],
                    ),
                )
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError, match="S256"):
            await discovery.discover(MCP, pkce_assumed=True)


class TestUnavailableConnectors:
    def test_slugs_come_from_settings_backed_env(self, monkeypatch):
        from fleetmule_core.connectors.catalog import get_connector

        from src.services.chat.web_surface import unavailable_connector_slugs

        monkeypatch.delenv("APP_GOOGLE_MAPS_MCP_API_KEY", raising=False)
        assert "google_maps" in unavailable_connector_slugs()

        monkeypatch.setenv("APP_GOOGLE_MAPS_MCP_API_KEY", "k")
        assert "google_maps" not in unavailable_connector_slugs()

        # A preregistered vendor with its credentials set is available.
        slack = get_connector("slack")
        if not slack.coming_soon:
            monkeypatch.setenv(slack.oauth.client_id_env, "id")
            monkeypatch.setenv(slack.oauth.client_secret_env, "secret")
            assert "slack" not in unavailable_connector_slugs()
            monkeypatch.delenv(slack.oauth.client_id_env)
            assert "slack" in unavailable_connector_slugs()

    def test_coming_soon_is_unavailable(self):
        from fleetmule_core.connectors.catalog import list_connectors

        from src.services.chat.web_surface import unavailable_connector_slugs

        unavailable = unavailable_connector_slugs()
        for defn in list_connectors():
            if defn.coming_soon:
                assert defn.slug in unavailable

    def test_attach_sets_a_frozenset_when_the_field_exists(self):
        from types import SimpleNamespace

        from src.services.chat.web_surface import attach_unavailable_connectors

        deps = SimpleNamespace(unavailable_connectors=None)
        assert attach_unavailable_connectors(deps) is True
        assert isinstance(deps.unavailable_connectors, frozenset)

    def test_attach_is_a_noop_on_an_older_agents_pin(self):
        from types import SimpleNamespace

        from src.services.chat.web_surface import attach_unavailable_connectors

        deps = SimpleNamespace()
        assert attach_unavailable_connectors(deps) is False
        assert not hasattr(deps, "unavailable_connectors")
