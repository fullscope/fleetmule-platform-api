"""Coverage gap tests for bot_auth_middleware, overlay_ai_service, and settings.

Targets:
- src/mcp/bot_auth_middleware.py: _get_leeway, _get_strict_jti, _get_jti_cache,
  verify_token surface claim validation, __call__ surface/header guards,
  _send_forbidden shim.
- src/services/overlay_ai_service.py: field_hints with non-empty output,
  _extract_field_hints fallback paths.
- src/settings/third_party.py: EmailInboxes.get and EmailInboxes.all_inboxes.
"""

from __future__ import annotations

import time
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest

from src.mcp.bot_auth_middleware import (
    _MCP_JWT_AUDIENCE,
    ALLOWED_SURFACES,
    BotApiKeyAuthMiddleware,
    BotTokenVerifier,
    _send_forbidden,
    mint_mcp_jwt,
)

# ---------------------------------------------------------------------------
# Shared test constants
# ---------------------------------------------------------------------------

_SIGNING_KEY = "a" * 32
_USER_ID = "99887766"


# ===========================================================================
# BotTokenVerifier — _get_leeway exception fallback (lines 359-360)
# ===========================================================================


class TestBotTokenVerifierGetLeeway:
    """_get_leeway returns 30 when get_settings raises."""

    def test_get_leeway_returns_cached_value_when_set(self):
        """When leeway_seconds is provided at construction, it is returned directly."""
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, leeway_seconds=15)
        assert verifier._get_leeway() == 15

    def test_get_leeway_falls_back_to_30_when_settings_raises(self):
        """When leeway_seconds is None and get_settings raises, return 30."""
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, leeway_seconds=None)
        with patch("src.settings.get_settings", side_effect=RuntimeError("boom")):
            result = verifier._get_leeway()
        assert result == 30

    def test_get_leeway_uses_settings_when_available(self):
        """When leeway_seconds is None and settings is reachable, use it."""
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, leeway_seconds=None)
        mock_settings = MagicMock()
        mock_settings.MCP_JWT_LEEWAY_SECONDS = 45
        with patch("src.settings.get_settings", return_value=mock_settings):
            result = verifier._get_leeway()
        assert result == 45


# ===========================================================================
# BotTokenVerifier — _get_strict_jti exception fallback (lines 365-370)
# ===========================================================================


class TestBotTokenVerifierGetStrictJti:
    """_get_strict_jti returns True when get_settings raises (fail-closed)."""

    def test_get_strict_jti_returns_cached_value_when_set_true(self):
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, strict_jti=True)
        assert verifier._get_strict_jti() is True

    def test_get_strict_jti_returns_cached_value_when_set_false(self):
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, strict_jti=False)
        assert verifier._get_strict_jti() is False

    def test_get_strict_jti_falls_back_to_true_when_settings_raises(self):
        """When strict_jti is None and get_settings raises, return True (fail-closed)."""
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, strict_jti=None)
        with patch("src.settings.get_settings", side_effect=Exception("unavailable")):
            result = verifier._get_strict_jti()
        assert result is True

    def test_get_strict_jti_uses_settings_when_available(self):
        """When strict_jti is None and settings is reachable, use the setting."""
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, strict_jti=None)
        mock_settings = MagicMock()
        mock_settings.MCP_STRICT_JTI = False
        with patch("src.settings.get_settings", return_value=mock_settings):
            result = verifier._get_strict_jti()
        assert result is False


# ===========================================================================
# BotTokenVerifier — _get_jti_cache lazy init (lines 375-379)
# ===========================================================================


class TestBotTokenVerifierGetJtiCache:
    """_get_jti_cache lazy-initialises via make_default_jti_cache when None."""

    def test_injected_cache_is_returned_directly(self):
        """When a cache is injected at construction, no factory is called."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, jti_cache=cache)
        assert verifier._get_jti_cache() is cache

    def test_lazy_init_calls_make_default_jti_cache(self):
        """When _jti_cache is None, _get_jti_cache calls make_default_jti_cache."""
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, jti_cache=None)

        fake_cache = MagicMock()
        with patch(
            "src.mcp.jti_cache.make_default_jti_cache", return_value=fake_cache
        ) as mock_factory:
            result = verifier._get_jti_cache()

        mock_factory.assert_called_once()
        assert result is fake_cache

    def test_lazy_init_stores_cache_for_reuse(self):
        """After the first call, the cache is stored and the factory is not called again."""
        verifier = BotTokenVerifier(bot_api_key=_SIGNING_KEY, jti_cache=None)

        fake_cache = MagicMock()
        with patch(
            "src.mcp.jti_cache.make_default_jti_cache", return_value=fake_cache
        ) as mock_factory:
            first = verifier._get_jti_cache()
            second = verifier._get_jti_cache()

        # Factory only called once
        assert mock_factory.call_count == 1
        assert first is fake_cache
        assert second is fake_cache


# ===========================================================================
# BotTokenVerifier.verify_token — surface claim missing (lines 401-405)
# ===========================================================================


class TestBotTokenVerifierSurfaceClaimMissing:
    """verify_token returns None when the JWT has no 'surface' claim."""

    def _make_verifier(self) -> BotTokenVerifier:
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=_SIGNING_KEY,
            legacy_accepted=False,
            jti_cache=InMemoryJtiCache(),
            leeway_seconds=0,
        )

    def _mint_without_surface(self) -> str:
        now = int(time.time())
        payload = {
            "sub": _USER_ID,
            # 'surface' key deliberately omitted
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "fleetmule-tgbot",
        }
        return jwt.encode(payload, _SIGNING_KEY, algorithm="HS256")

    async def test_missing_surface_returns_none(self):
        verifier = self._make_verifier()
        token = self._mint_without_surface()
        result = await verifier.verify_token(token)
        assert result is None

    def _mint_with_empty_surface(self) -> str:
        now = int(time.time())
        payload = {
            "sub": _USER_ID,
            "surface": "",  # empty string — falsy
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "fleetmule-tgbot",
        }
        return jwt.encode(payload, _SIGNING_KEY, algorithm="HS256")

    async def test_empty_surface_returns_none(self):
        verifier = self._make_verifier()
        token = self._mint_with_empty_surface()
        result = await verifier.verify_token(token)
        assert result is None


# ===========================================================================
# BotTokenVerifier.verify_token — surface claim invalid (lines 407-412)
# ===========================================================================


class TestBotTokenVerifierSurfaceClaimInvalid:
    """verify_token returns None when the 'surface' claim is not in ALLOWED_SURFACES."""

    def _make_verifier(self) -> BotTokenVerifier:
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=_SIGNING_KEY,
            legacy_accepted=False,
            jti_cache=InMemoryJtiCache(),
            leeway_seconds=0,
        )

    def _mint_with_bad_surface(self, surface: str) -> str:
        now = int(time.time())
        payload = {
            "sub": _USER_ID,
            "surface": surface,
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "fleetmule-tgbot",
        }
        return jwt.encode(payload, _SIGNING_KEY, algorithm="HS256")

    async def test_disallowed_surface_returns_none(self):
        verifier = self._make_verifier()
        token = self._mint_with_bad_surface("evil_surface")
        result = await verifier.verify_token(token)
        assert result is None

    async def test_attacker_controlled_surface_returns_none(self):
        verifier = self._make_verifier()
        token = self._mint_with_bad_surface("../../etc/passwd")
        result = await verifier.verify_token(token)
        assert result is None

    async def test_allowed_surface_passes(self):
        """Sanity check: a token with a valid surface value is accepted."""
        from src.mcp.jti_cache import InMemoryJtiCache

        verifier = BotTokenVerifier(
            bot_api_key=_SIGNING_KEY,
            legacy_accepted=False,
            jti_cache=InMemoryJtiCache(),
            leeway_seconds=0,
        )
        # Pick a guaranteed allowed surface
        valid_surface = next(iter(ALLOWED_SURFACES))
        token = mint_mcp_jwt(
            sub=_USER_ID,
            surface=valid_surface,
            signing_key=_SIGNING_KEY,
        )
        result = await verifier.verify_token(token)
        assert result is not None
        assert result.claims["surface"] == valid_surface


# ===========================================================================
# BotApiKeyAuthMiddleware.__call__ — bot token present but NO surface header,
# legacy_accepted=False → 400 (lines 596-606)
# ===========================================================================


class TestBotApiKeyAuthMiddlewareMissingSurface:
    """Middleware sends 400 when bot key + user-id present but surface absent
    and the surface-resolution check sees _legacy_accepted=False.

    The outer gate at line 546 (`if api_key and not self._legacy_accepted`)
    fires when legacy_accepted=False and X-Bot-Api-Key is present, returning
    401 before reaching the surface check.  Lines 596-606 are reachable only
    when _legacy_accepted is True for the outer gate but False for the inner
    surface check.

    We exercise lines 596-606 by using a two-state mock that returns True on
    the outer gate read and False on the inner surface read, matching the
    structural branching in the real code.
    """

    def _make_scope(self, headers: list[tuple[bytes, bytes]]) -> dict:
        return {
            "type": "http",
            "method": "POST",
            "path": "/mcp/",
            "headers": headers,
        }

    async def _run_with_two_state_legacy(
        self, headers: list[tuple[bytes, bytes]]
    ) -> tuple[dict, list]:
        """Run the real BotApiKeyAuthMiddleware.__call__ with _legacy_accepted
        mocked to return True (outer gate bypassed) then False (inner surface
        guard sends 400)."""
        captured_scope: dict = {}
        response_events: list = []

        async def inner_app(scope, receive, send):
            captured_scope.update(scope)

        async def mock_send(event):
            response_events.append(event)

        middleware = BotApiKeyAuthMiddleware(
            inner_app,
            bot_api_key=_SIGNING_KEY,
            legacy_accepted=True,  # start as True so outer gate doesn't fire
        )

        # Replace _legacy_accepted with a two-state iterator mock:
        #   - 1st read at line 546: `not True` == False → gate does NOT fire
        #   - 2nd read at line 587: `if False:` → else branch fires (400)
        values = iter([True, False])

        class _TwoStateLegacy:
            def __bool__(self_inner):
                return next(values)

        middleware._legacy_accepted = _TwoStateLegacy()
        scope = self._make_scope(headers)
        await middleware(scope, AsyncMock(), mock_send)
        return captured_scope, response_events

    async def test_missing_surface_with_legacy_off_sends_400(self):
        """Lines 596-606: when _legacy_accepted is False at surface check, 400."""
        headers = [
            (b"x-bot-api-key", _SIGNING_KEY.encode()),
            (b"x-fleetmule-user-id", _USER_ID.encode()),
            # No X-Fleetmule-Surface
        ]
        scope, events = await self._run_with_two_state_legacy(headers)

        # Inner app must NOT have been called
        assert scope == {}
        start_events = [e for e in events if e.get("type") == "http.response.start"]
        assert len(start_events) == 1
        assert start_events[0]["status"] == 400

    async def test_missing_surface_400_body_contains_surface_required(self):
        """400 body mentions the missing X-Fleetmule-Surface header."""
        headers = [
            (b"x-bot-api-key", _SIGNING_KEY.encode()),
            (b"x-fleetmule-user-id", _USER_ID.encode()),
        ]
        _, events = await self._run_with_two_state_legacy(headers)

        body_events = [e for e in events if e.get("type") == "http.response.body"]
        assert len(body_events) == 1
        body = body_events[0]["body"]
        assert b"Surface" in body or b"surface" in body

    async def test_missing_surface_400_has_bad_request_error_code(self):
        """400 body error code is 'bad_request'."""
        import json

        headers = [
            (b"x-bot-api-key", _SIGNING_KEY.encode()),
            (b"x-fleetmule-user-id", _USER_ID.encode()),
        ]
        _, events = await self._run_with_two_state_legacy(headers)
        body_events = [e for e in events if e.get("type") == "http.response.body"]
        body = json.loads(body_events[0]["body"])
        assert body["error"] == "bad_request"


# ===========================================================================
# BotApiKeyAuthMiddleware.__call__ — surface present but NOT in ALLOWED_SURFACES
# → 400 (lines 615-627)
# ===========================================================================


class TestBotApiKeyAuthMiddlewareInvalidSurface:
    """Middleware sends 400 when surface header value is not in ALLOWED_SURFACES."""

    def _make_scope(self, headers: list[tuple[bytes, bytes]]) -> dict:
        return {
            "type": "http",
            "method": "POST",
            "path": "/mcp/",
            "headers": headers,
        }

    async def _run_middleware(
        self,
        headers: list[tuple[bytes, bytes]],
        legacy_accepted: bool = True,
    ) -> tuple[dict, list]:
        captured_scope: dict = {}
        response_events: list = []

        async def inner_app(scope, receive, send):
            captured_scope.update(scope)

        async def mock_send(event):
            response_events.append(event)

        middleware = BotApiKeyAuthMiddleware(
            inner_app,
            bot_api_key=_SIGNING_KEY,
            legacy_accepted=legacy_accepted,
        )
        scope = self._make_scope(headers)
        await middleware(scope, AsyncMock(), mock_send)
        return captured_scope, response_events

    async def test_invalid_surface_sends_400(self):
        """An unrecognised surface header value results in a 400 response."""
        headers = [
            (b"x-bot-api-key", _SIGNING_KEY.encode()),
            (b"x-fleetmule-user-id", _USER_ID.encode()),
            (b"x-fleetmule-surface", b"hacker_surface"),
        ]
        scope, events = await self._run_middleware(headers, legacy_accepted=True)

        # Inner app must NOT have been called
        assert scope == {}
        start_events = [e for e in events if e.get("type") == "http.response.start"]
        assert len(start_events) == 1
        assert start_events[0]["status"] == 400

    async def test_invalid_surface_400_body_contains_error(self):
        """400 response body explains the surface is not allowed."""
        import json

        headers = [
            (b"x-bot-api-key", _SIGNING_KEY.encode()),
            (b"x-fleetmule-user-id", _USER_ID.encode()),
            (b"x-fleetmule-surface", b"unknown_channel"),
        ]
        _, events = await self._run_middleware(headers, legacy_accepted=True)

        body_events = [e for e in events if e.get("type") == "http.response.body"]
        assert len(body_events) == 1
        body = json.loads(body_events[0]["body"])
        assert body["error"] == "bad_request"

    async def test_invalid_surface_400_body_mentions_surface_value(self):
        """400 response body mentions the offending surface value."""
        headers = [
            (b"x-bot-api-key", _SIGNING_KEY.encode()),
            (b"x-fleetmule-user-id", _USER_ID.encode()),
            (b"x-fleetmule-surface", b"bad_surface"),
        ]
        _, events = await self._run_middleware(headers, legacy_accepted=True)

        body_events = [e for e in events if e.get("type") == "http.response.body"]
        combined = body_events[0]["body"]
        assert b"bad_surface" in combined

    async def test_valid_surface_passes_through(self):
        """Sanity check: a request with a valid surface is forwarded to the inner app."""
        valid_surface = next(iter(ALLOWED_SURFACES)).encode()
        headers = [
            (b"x-bot-api-key", _SIGNING_KEY.encode()),
            (b"x-fleetmule-user-id", _USER_ID.encode()),
            (b"x-fleetmule-surface", valid_surface),
        ]
        scope, events = await self._run_middleware(headers, legacy_accepted=True)

        # No error response — inner app was called
        start_events = [e for e in events if e.get("type") == "http.response.start"]
        assert start_events == []
        # Authorization header was injected
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert len(auth_headers) == 1


# ===========================================================================
# _send_forbidden backward-compat shim (line 738)
# ===========================================================================


class TestSendForbiddenShim:
    """_send_forbidden is a backward-compat shim that sends a 403 response."""

    async def test_send_forbidden_sends_403(self):
        response_events: list = []

        async def mock_send(event):
            response_events.append(event)

        await _send_forbidden(mock_send)

        start_events = [
            e for e in response_events if e.get("type") == "http.response.start"
        ]
        assert len(start_events) == 1
        assert start_events[0]["status"] == 403

    async def test_send_forbidden_body_contains_forbidden(self):
        response_events: list = []

        async def mock_send(event):
            response_events.append(event)

        await _send_forbidden(mock_send)

        body_events = [
            e for e in response_events if e.get("type") == "http.response.body"
        ]
        assert len(body_events) == 1
        assert b"forbidden" in body_events[0]["body"].lower()

    async def test_send_forbidden_content_type_is_json(self):
        response_events: list = []

        async def mock_send(event):
            response_events.append(event)

        await _send_forbidden(mock_send)

        start_events = [
            e for e in response_events if e.get("type") == "http.response.start"
        ]
        header_dict = dict(start_events[0]["headers"])
        assert header_dict[b"content-type"] == b"application/json"


# ===========================================================================
# overlay_ai_service — field_hints path (lines 131-133)
# ===========================================================================


class TestDetectOverlayFieldsWithFieldHints:
    """detect_overlay_fields appends field hints to the prompt when _extract_field_hints
    returns a non-empty string."""

    async def test_prompt_includes_field_hints_when_fields_definition_provided(self):
        """When fields_definition yields non-empty hints, they are appended to the prompt."""
        import src.services.overlay_ai_service as svc_module

        # Reset agent cache
        svc_module._cached_agent = None
        svc_module._cached_agent_api_keys = None
        svc_module._cached_prompt_version = None
        svc_module._cached_max_output_tokens = None

        fields_definition = {
            "sections": [
                {
                    "fields": [
                        {"id": "driver_name", "label": "Driver Name", "type": "text"},
                        {"id": "date_hired", "label": "Date Hired", "type": "date"},
                    ]
                }
            ]
        }

        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "fake-api-key"
        mock_settings.ANTHROPIC_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None
        mock_settings.MAX_AI_DETECT_PAGES = 15
        mock_settings.AI_DETECT_PAGES_PER_BATCH = 10
        mock_settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384

        captured_call_args: list = []

        mock_result = MagicMock()
        mock_result.output = MagicMock(
            page_count=1,
            fields={
                "driver_name": {
                    "page": 0,
                    "x": 100,
                    "y": 200,
                    "width": 180,
                    "height": 24,
                }
            },
            checkboxes={},
            signatures={},
        )
        mock_result.usage = MagicMock(
            return_value=MagicMock(input_tokens=1, output_tokens=1)
        )
        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(
            side_effect=lambda parts: (captured_call_args.append(parts), mock_result)[1]
        )

        from src.services.overlay_ai_service import OVERLAY_AI_RENDER_DPI, PageRender

        mock_render = PageRender(
            page_index=0,
            image_png=b"\x89PNG",
            width_px=1275,
            height_px=1650,
            width_pt=612.0,
            height_pt=792.0,
            dpi=OVERLAY_AI_RENDER_DPI,
        )

        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent",
                return_value=mock_agent,
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=[mock_render],
            ),
        ):
            from src.services.overlay_ai_service import detect_overlay_fields

            result = await detect_overlay_fields(
                pdf_bytes=b"%PDF-1.4 fake",
                fields_definition=fields_definition,
            )

        # detect_overlay_fields returns (overlay_dict, input_tokens, output_tokens, meta)
        overlay_dict, _input_tokens, _output_tokens, _meta = result
        assert overlay_dict["page_count"] == 1
        assert len(captured_call_args) == 1
        # The second element in user_parts should be the prompt text string
        parts_passed = captured_call_args[0]
        prompt_text = parts_passed[-1]  # last element is the assembled prompt
        assert isinstance(prompt_text, str)
        # Field hints must have been appended
        assert "driver_name" in prompt_text
        assert "pixel bounding boxes" in prompt_text.lower()


# ===========================================================================
# overlay_ai_service — _extract_field_hints (lines 195-200)
# ===========================================================================


class TestExtractFieldHints:
    """_extract_field_hints returns structured hints or falls back to JSON."""

    def test_returns_non_empty_for_section_fields(self):
        from src.services.overlay_ai_service import _extract_field_hints

        fd = {
            "sections": [
                {
                    "fields": [
                        {"id": "full_name", "label": "Full Name", "type": "text"},
                    ]
                }
            ]
        }
        result = _extract_field_hints(fd)
        assert "full_name" in result
        assert "Full Name" in result

    def test_returns_non_empty_for_flat_fields(self):
        from src.services.overlay_ai_service import _extract_field_hints

        fd = {
            "fields": [
                {"id": "address", "label": "Home Address", "type": "text"},
            ]
        }
        result = _extract_field_hints(fd)
        assert "address" in result

    def test_returns_non_empty_for_signer_roles(self):
        from src.services.overlay_ai_service import _extract_field_hints

        fd = {
            "signer_roles": [
                {"role": "driver", "label": "Driver"},
            ]
        }
        result = _extract_field_hints(fd)
        assert "driver_signature" in result

    def test_fallback_to_json_when_no_structured_fields(self):
        """When no sections/fields/signer_roles, falls back to json.dumps."""
        from src.services.overlay_ai_service import _extract_field_hints

        fd = {"custom_key": "some_value", "other": 42}
        result = _extract_field_hints(fd)
        # JSON dump fallback should contain the dict contents
        assert "custom_key" in result
        assert "some_value" in result

    def test_fallback_returns_empty_string_when_json_raises(self):
        """When json.dumps raises (non-serialisable input), returns empty string."""
        # Pass a dict with a non-JSON-serialisable value and no structured keys.
        # We must patch json.dumps to raise so the except branch is exercised.
        import json as json_mod

        from src.services.overlay_ai_service import _extract_field_hints

        fd = {"not_sections": "value"}

        with patch.object(json_mod, "dumps", side_effect=TypeError("unserializable")):
            result = _extract_field_hints(fd)

        assert result == ""


# ===========================================================================
# settings/third_party.py — EmailInboxes.get (lines 30-33)
# ===========================================================================


class TestEmailInboxesGet:
    """EmailInboxes.get resolves inbox names from defined fields and model_extra."""

    def test_get_returns_defined_field_value(self):
        from src.settings.third_party import EmailInboxes

        inboxes = EmailInboxes(default="noreply@example.com")
        assert inboxes.get("default") == "noreply@example.com"

    def test_get_returns_none_for_empty_defined_field(self):
        """An empty string in a defined field is treated as absent → returns None."""
        from src.settings.third_party import EmailInboxes

        inboxes = EmailInboxes(default="")
        assert inboxes.get("default") is None

    def test_get_returns_none_for_unknown_field(self):
        """A field that doesn't exist and has no model_extra entry → None."""
        from src.settings.third_party import EmailInboxes

        inboxes = EmailInboxes()
        assert inboxes.get("nonexistent_inbox") is None

    def test_get_resolves_extra_field_via_model_extra(self):
        """Fields added via extra='allow' are resolved through model_extra."""
        from src.settings.third_party import EmailInboxes

        # EmailInboxes has extra="allow" so extra kwargs go into model_extra
        inboxes = EmailInboxes(custom_inbox="custom@example.com")
        assert inboxes.get("custom_inbox") == "custom@example.com"

    def test_get_returns_none_when_model_extra_is_empty_and_field_absent(self):
        """No model_extra and the getattr returns None → returns None."""
        from src.settings.third_party import EmailInboxes

        inboxes = EmailInboxes()
        result = inboxes.get("totally_absent")
        assert result is None

    def test_get_falls_back_to_model_extra_when_defined_field_empty(self):
        """If a defined field is empty but there's an extra key of the same name,
        the extra value is returned (edge case: the field would need to be an
        extra because standard fields override extra)."""
        from src.settings.third_party import EmailInboxes

        # 'careers' is not a defined field, so it lands in model_extra
        inboxes = EmailInboxes(careers="careers@example.com")
        assert inboxes.get("careers") == "careers@example.com"

    def test_get_checks_model_extra_when_getattr_returns_empty_string(self):
        """When an extra field value is '' (falsy via getattr) but model_extra
        is non-empty, line 32 executes (model_extra.get is called).
        The result is still '' → returns None per line 33."""
        from src.settings.third_party import EmailInboxes

        # 'custom_empty' is an extra field set to empty string
        # getattr returns '' (falsy), model_extra = {'custom_empty': ''} (truthy)
        # so the `if not val and self.model_extra:` branch is entered (line 31-32)
        inboxes = EmailInboxes(custom_empty="")
        result = inboxes.get("custom_empty")
        # model_extra.get returns '' which is falsy, so `val or None` is None
        assert result is None


# ===========================================================================
# settings/third_party.py — EmailInboxes.all_inboxes (line 37)
# ===========================================================================


class TestEmailInboxesAllInboxes:
    """EmailInboxes.all_inboxes returns only non-empty inbox mappings."""

    def test_all_inboxes_returns_only_non_empty(self):
        from src.settings.third_party import EmailInboxes

        inboxes = EmailInboxes(
            default="noreply@example.com",
            info="info@example.com",
            notifications="",  # empty — should be excluded
        )
        result = inboxes.all_inboxes()
        assert "default" in result
        assert "info" in result
        assert "notifications" not in result

    def test_all_inboxes_returns_empty_dict_when_all_empty(self):
        from src.settings.third_party import EmailInboxes

        inboxes = EmailInboxes()  # all fields default to ""
        result = inboxes.all_inboxes()
        assert result == {}

    def test_all_inboxes_includes_extra_fields(self):
        from src.settings.third_party import EmailInboxes

        inboxes = EmailInboxes(
            default="noreply@example.com",
            careers="careers@example.com",
        )
        result = inboxes.all_inboxes()
        assert result.get("default") == "noreply@example.com"
        assert result.get("careers") == "careers@example.com"

    def test_all_inboxes_excludes_extra_empty_fields(self):
        from src.settings.third_party import EmailInboxes

        inboxes = EmailInboxes(
            custom_inbox="",
        )
        result = inboxes.all_inboxes()
        assert "custom_inbox" not in result
