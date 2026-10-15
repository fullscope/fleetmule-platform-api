"""OAuth metadata discovery for MCP servers (MCP authorization spec).

Order, per the spec:

1. Probe the MCP url unauthenticated; a 401 carries
   ``WWW-Authenticate: Bearer resource_metadata="<url>"`` (RFC 9728 section 5.1).
2. Otherwise fetch ``/.well-known/oauth-protected-resource[/<path>]``.
3. The protected-resource metadata names the authorization server(s); fetch
   its RFC 8414 document, falling back to OIDC discovery.
4. A server publishing no protected-resource metadata is treated as its own
   authorization server (the 2025-03-26 spec behaviour).

Every URL, including each endpoint named inside the fetched documents, is
validated with the core SSRF guard.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import structlog

from src.services.connectors import http
from src.services.connectors.errors import DiscoveryError

logger = structlog.get_logger(__name__)

DISCOVERY_DEADLINE_SECONDS = 30.0

_RESOURCE_METADATA_RE = re.compile(r'resource_metadata\s*=\s*"([^"]+)"', re.IGNORECASE)
_CHALLENGE_SCOPE_RE = re.compile(r'\bscope\s*=\s*"([^"]+)"', re.IGNORECASE)

_INIT_BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "Fleetmule", "version": "1.0"},
    },
}


@dataclass(frozen=True, slots=True)
class AuthServerMetadata:
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str | None = None
    revocation_endpoint: str | None = None
    scopes_supported: tuple[str, ...] = ()
    code_challenge_methods_supported: tuple[str, ...] = ()
    token_endpoint_auth_methods_supported: tuple[str, ...] = ()
    #: RFC 9207: the server adds ``iss`` to authorization responses.
    iss_parameter_supported: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    #: Canonical resource identifier (RFC 8707 ``resource`` parameter).
    resource: str
    auth_server: AuthServerMetadata
    #: ``scopes_supported`` from the protected-resource metadata (informational).
    resource_scopes_supported: tuple[str, ...] = ()
    #: ``scope`` named in the 401 challenge, if any.
    challenge_scope: str | None = None


def canonical_resource(mcp_url: str) -> str:
    """RFC 8707 canonical URI: lower-case scheme/host, no fragment, no trailing slash."""
    parts = urlsplit(mcp_url.strip())
    path = parts.path.rstrip("/")
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), path, parts.query, "")
    )


def parse_www_authenticate(header: str | None) -> tuple[str | None, str | None]:
    """``(resource_metadata_url, scope)`` from a ``WWW-Authenticate`` value."""
    if not header:
        return None, None
    meta = _RESOURCE_METADATA_RE.search(header)
    scope = _CHALLENGE_SCOPE_RE.search(header)
    return (meta.group(1) if meta else None, scope.group(1) if scope else None)


def protected_resource_candidates(mcp_url: str) -> list[str]:
    """Well-known RFC 9728 locations: path-suffixed first, then the origin root."""
    parts = urlsplit(mcp_url.strip())
    origin = f"{parts.scheme}://{parts.netloc}"
    path = parts.path.rstrip("/")
    well_known = f"{origin}/.well-known/oauth-protected-resource"
    candidates = [f"{well_known}{path}"] if path else []
    candidates.append(well_known)
    return candidates


def auth_server_candidates(issuer: str) -> list[str]:
    """RFC 8414 then OIDC locations for *issuer* (path-aware insertion)."""
    parts = urlsplit(issuer.strip())
    origin = f"{parts.scheme}://{parts.netloc}"
    path = parts.path.rstrip("/")
    if path:
        return [
            f"{origin}/.well-known/oauth-authorization-server{path}",
            f"{origin}/.well-known/openid-configuration{path}",
            f"{origin}{path}/.well-known/openid-configuration",
        ]
    return [
        f"{origin}/.well-known/oauth-authorization-server",
        f"{origin}/.well-known/openid-configuration",
    ]


async def _probe(mcp_url: str) -> tuple[str | None, str | None]:
    """Unauthenticated request to the MCP url; returns (metadata_url, scope)."""
    try:
        response = await http.request(
            "POST",
            mcp_url,
            json=_INIT_BODY,
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
        )
    except DiscoveryError:
        # Probe is best-effort; well-known discovery still gets its turn.
        logger.info("connector_probe_failed", url=mcp_url)
        return None, None
    if response.status_code != 401:
        return None, None
    return parse_www_authenticate(response.headers.get("www-authenticate"))


def _tuple_of_str(value: Any) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(v for v in value if isinstance(v, str))
    return ()


async def _endpoint(doc: dict[str, Any], key: str, *, required: bool) -> str | None:
    value = doc.get(key)
    if not value or not isinstance(value, str):
        if required:
            raise DiscoveryError(f"authorization server metadata lacks {key}")
        return None
    await http.guard_url(value)
    return value


async def fetch_auth_server(
    issuer: str, *, pkce_assumed: bool = False
) -> AuthServerMetadata:
    """RFC 8414 / OIDC metadata for *issuer*, every endpoint SSRF-validated."""
    doc: dict[str, Any] | None = None
    for candidate in auth_server_candidates(issuer):
        doc = await http.get_json(candidate)
        if doc:
            break
    if not doc:
        raise DiscoveryError(f"no authorization server metadata for {issuer}")

    claimed_issuer = str(doc.get("issuer") or "")
    if claimed_issuer.rstrip("/") != issuer.strip().rstrip("/"):
        # RFC 8414 section 3.3: metadata whose issuer differs from the issuer
        # it was fetched for MUST NOT be used.
        raise DiscoveryError(
            f"issuer mismatch: asked for {issuer!r}, document says {claimed_issuer!r}"
        )
    methods = _tuple_of_str(doc.get("code_challenge_methods_supported"))
    if "S256" not in methods:
        # MCP authorization spec: refuse when PKCE S256 is not advertised,
        # unless the catalog says this server is known to accept it without
        # advertising (``pkce_assumed``). A server that lists methods and omits
        # S256 is refused either way.
        if methods or not pkce_assumed:
            raise DiscoveryError("authorization server does not advertise PKCE S256")
        logger.info("connector_pkce_assumed", issuer=issuer)
    authorization_endpoint = await _endpoint(
        doc, "authorization_endpoint", required=True
    )
    token_endpoint = await _endpoint(doc, "token_endpoint", required=True)
    assert authorization_endpoint and token_endpoint
    return AuthServerMetadata(
        issuer=claimed_issuer,
        authorization_endpoint=authorization_endpoint,
        token_endpoint=token_endpoint,
        registration_endpoint=await _endpoint(
            doc, "registration_endpoint", required=False
        ),
        revocation_endpoint=await _endpoint(doc, "revocation_endpoint", required=False),
        scopes_supported=_tuple_of_str(doc.get("scopes_supported")),
        code_challenge_methods_supported=methods,
        token_endpoint_auth_methods_supported=_tuple_of_str(
            doc.get("token_endpoint_auth_methods_supported")
        ),
        iss_parameter_supported=bool(
            doc.get("authorization_response_iss_parameter_supported")
        ),
        raw=doc,
    )


async def discover(mcp_url: str, *, pkce_assumed: bool = False) -> DiscoveryResult:
    """Full discovery for one MCP server url. Raises ``DiscoveryError``."""
    try:
        async with asyncio.timeout(DISCOVERY_DEADLINE_SECONDS):
            return await _discover(mcp_url, pkce_assumed=pkce_assumed)
    except TimeoutError as e:
        raise DiscoveryError("discovery timed out") from e


async def _discover(mcp_url: str, *, pkce_assumed: bool) -> DiscoveryResult:
    await http.guard_url(mcp_url)
    resource = canonical_resource(mcp_url)

    metadata_url, challenge_scope = await _probe(mcp_url)
    candidates = ([metadata_url] if metadata_url else []) + (
        protected_resource_candidates(mcp_url)
    )
    prm: dict[str, Any] | None = None
    for candidate in candidates:
        prm = await http.get_json(candidate)
        if prm:
            break

    issuer: str | None = None
    resource_scopes: tuple[str, ...] = ()
    if prm:
        servers = _tuple_of_str(prm.get("authorization_servers"))
        issuer = servers[0] if servers else None
        declared = prm.get("resource")
        if declared:
            declared_c = canonical_resource(str(declared))
            # RFC 9728 section 3.3: must identify this protected resource (an
            # origin-level declaration covers a path beneath it).
            if resource != declared_c and not resource.startswith(declared_c + "/"):
                raise DiscoveryError(
                    f"resource mismatch: server declares {declared!r} for {mcp_url!r}"
                )
            resource = declared_c if resource == declared_c else resource
        resource_scopes = _tuple_of_str(prm.get("scopes_supported"))
    if issuer is None:
        # Legacy behaviour: the MCP server's origin is its own AS.
        parts = urlsplit(mcp_url)
        issuer = f"{parts.scheme}://{parts.netloc}"

    auth_server = await fetch_auth_server(issuer, pkce_assumed=pkce_assumed)
    return DiscoveryResult(
        resource=resource,
        auth_server=auth_server,
        resource_scopes_supported=resource_scopes,
        challenge_scope=challenge_scope,
    )
