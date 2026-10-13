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
                    200, json=as_doc(code_challenge_methods_supported=["plain"])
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
                doc = as_doc()
                doc["token_endpoint"] = "https://169.254.169.254/token"
                return httpx.Response(200, json=doc)
            return httpx.Response(404)

        install_http(monkeypatch, handler)
        with pytest.raises(DiscoveryError):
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


class TestWebSurfaceGuard:
    def test_attach_is_noop_when_deps_lack_the_field(self):
        from types import SimpleNamespace

        from src.services.chat.web_surface import attach_connector_headers

        deps = SimpleNamespace(user=SimpleNamespace(id=1))
        assert attach_connector_headers(deps) is False

    def test_attach_sets_provider_when_field_exists(self):
        from types import SimpleNamespace

        from src.services.chat.web_surface import attach_connector_headers

        deps = SimpleNamespace(
            user=SimpleNamespace(id=1), connector_headers_for_slug=None
        )
        assert attach_connector_headers(deps) is True
        assert callable(deps.connector_headers_for_slug)
