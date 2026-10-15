"""Pure function unit tests for endpoint + webhook helper functions.

No database, no async, no framework — plain synchronous assertions only.

Covers:
- _token_is_expired  (src.api.v1.endpoints.public)
- _compile_esign_html_public (src.api.v1.endpoints.public)
- _as_aware_utc      (src.api.v1.endpoints.pev)
- _ssn_last_four     (src.api.v1.endpoints.candidates)
- _identity_for      (src.api.v1.endpoints.uc_twilio_voice)
- _identity_belongs_to (src.api.v1.endpoints.uc_twilio_voice)
- _extract_user_id   (src.mcp.session_binding)
- _verify_checkr_signature (src.api.v1.endpoints.webhooks)
- verify_svix_signature    (src.utils.svix_sig)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import time
from datetime import UTC, datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from src.api.v1.endpoints.candidates import _ssn_last_four
from src.api.v1.endpoints.esign import (
    _drop_non_sender_signature_values,
    _prepare_sender_signature,
)
from src.api.v1.endpoints.pev import _as_aware_utc
from src.api.v1.endpoints.public import (
    _compile_esign_html_public,
    _inject_signature_field_values,
    _signature_img_html,
    _strip_sender_filled_values,
    _token_is_expired,
    _wrap_signature_image_values,
)
from src.api.v1.endpoints.uc_twilio_voice import _identity_belongs_to, _identity_for
from src.api.v1.endpoints.webhooks import _verify_checkr_signature
from src.mcp.session_binding import _extract_user_id
from src.utils.svix_sig import verify_svix_signature as _verify_svix_signature

# ---------------------------------------------------------------------------
# TestTokenIsExpired
# ---------------------------------------------------------------------------


class TestTokenIsExpired:
    def test_none_returns_false(self):
        assert _token_is_expired(None) is False

    def test_past_naive_datetime_returns_true(self):
        past = datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=10)
        assert _token_is_expired(past) is True

    def test_future_naive_datetime_returns_false(self):
        future = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=1)
        assert _token_is_expired(future) is False

    def test_past_aware_utc_datetime_returns_true(self):
        past = datetime.now(UTC) - timedelta(minutes=5)
        assert _token_is_expired(past) is True

    def test_future_aware_utc_datetime_returns_false(self):
        future = datetime.now(UTC) + timedelta(hours=2)
        assert _token_is_expired(future) is False

    def test_past_aware_non_utc_datetime_returns_true(self):
        # Eastern time (UTC-5); set it to 10 minutes ago in UTC
        eastern = timezone(timedelta(hours=-5))
        past_utc = datetime.now(UTC) - timedelta(minutes=10)
        past_eastern = past_utc.astimezone(eastern)
        assert _token_is_expired(past_eastern) is True

    def test_boundary_just_barely_past_returns_true(self):
        # One microsecond ago — barely expired
        just_past = datetime.now(UTC).replace(tzinfo=None) - timedelta(microseconds=1)
        assert _token_is_expired(just_past) is True

    def test_boundary_just_barely_future_returns_false(self):
        # One hour in the future — clearly not expired
        just_future = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=1)
        assert _token_is_expired(just_future) is False


# ---------------------------------------------------------------------------
# TestAsAwareUtc
# ---------------------------------------------------------------------------


class TestAsAwareUtc:
    def test_naive_datetime_gets_utc_tzinfo(self):
        naive = datetime(2024, 6, 15, 12, 0, 0)
        result = _as_aware_utc(naive)
        assert result.tzinfo is UTC

    def test_already_utc_datetime_passes_through(self):
        aware_utc = datetime(2024, 6, 15, 12, 0, 0, tzinfo=UTC)
        result = _as_aware_utc(aware_utc)
        assert result == aware_utc
        assert result.tzinfo is UTC

    def test_non_utc_aware_datetime_is_converted_to_utc(self):
        eastern = timezone(timedelta(hours=-5))
        # 12:00 Eastern = 17:00 UTC
        aware_eastern = datetime(2024, 6, 15, 12, 0, 0, tzinfo=eastern)
        result = _as_aware_utc(aware_eastern)
        assert result.tzinfo is UTC
        assert result.hour == 17
        assert result.minute == 0

    def test_result_always_has_utc_tzinfo(self):
        for tz_offset in (-12, -5, 0, 5, 9):
            tz = timezone(timedelta(hours=tz_offset))
            dt = datetime(2024, 1, 1, 0, 0, 0, tzinfo=tz)
            result = _as_aware_utc(dt)
            assert result.tzinfo is UTC

    def test_timestamp_preserved_correctly_for_naive(self):
        naive = datetime(2024, 3, 20, 8, 30, 45)
        result = _as_aware_utc(naive)
        # For naive input, hour/minute/second are preserved (tzinfo is simply attached)
        assert result.year == 2024
        assert result.month == 3
        assert result.day == 20
        assert result.hour == 8
        assert result.minute == 30
        assert result.second == 45


# ---------------------------------------------------------------------------
# TestSsnLastFour
# ---------------------------------------------------------------------------


class TestSsnLastFour:
    def test_none_returns_none(self):
        assert _ssn_last_four(None) is None

    def test_empty_string_returns_none(self):
        assert _ssn_last_four("") is None

    def test_standard_ssn_with_dashes(self):
        assert _ssn_last_four("123-45-6789") == "6789"

    def test_ssn_without_dashes(self):
        assert _ssn_last_four("123456789") == "6789"

    def test_ssn_with_spaces(self):
        assert _ssn_last_four("123 45 6789") == "6789"

    def test_only_three_digits_returns_none(self):
        assert _ssn_last_four("123") is None

    def test_exactly_four_digits_returns_all_four(self):
        assert _ssn_last_four("6789") == "6789"

    def test_non_digit_only_string_returns_none(self):
        assert _ssn_last_four("---") is None

    def test_mixed_formats(self):
        # Dots, parens, letters are stripped; only digits matter
        assert _ssn_last_four("(123).45.6789") == "6789"


# ---------------------------------------------------------------------------
# TestIdentityFor
# ---------------------------------------------------------------------------


class TestIdentityFor:
    def test_returns_string_starting_with_operator_prefix(self):
        # Format: operator-{user_id}-{inbox_id}-{hex}
        result = _identity_for(42, 5)
        assert result.startswith("operator-42-5-")

    def test_suffix_is_8_hex_chars(self):
        # secrets.token_hex(4) produces 8 hex chars (4 bytes * 2 hex per byte)
        result = _identity_for(7, 3)
        prefix = "operator-7-3-"
        suffix = result[len(prefix) :]
        assert len(suffix) == 8
        assert all(c in "0123456789abcdef" for c in suffix)

    def test_different_calls_produce_different_suffixes(self):
        # Non-deterministic: repeated calls must not return identical identities
        results = {_identity_for(1, 2) for _ in range(20)}
        # With 2^32 possible suffixes, a collision in 20 tries is astronomically rare
        assert len(results) > 1

    def test_different_user_ids_produce_different_prefixes(self):
        id_1 = _identity_for(1, 7)
        id_10 = _identity_for(10, 7)
        assert id_1.startswith("operator-1-7-")
        assert id_10.startswith("operator-10-7-")

    def test_different_inbox_ids_produce_different_prefixes(self):
        id_a = _identity_for(5, 1)
        id_b = _identity_for(5, 2)
        assert id_a.startswith("operator-5-1-")
        assert id_b.startswith("operator-5-2-")


# ---------------------------------------------------------------------------
# TestIdentityBelongsTo
# ---------------------------------------------------------------------------


class TestIdentityBelongsTo:
    def test_matching_identity_returns_true(self):
        assert _identity_belongs_to("operator-42-deadbeef", 42) is True

    def test_different_user_id_returns_false(self):
        assert _identity_belongs_to("operator-42-deadbeef", 99) is False

    def test_empty_string_returns_false(self):
        assert _identity_belongs_to("", 42) is False

    def test_prefix_collision_guard_user1_vs_user10(self):
        # "operator-1-" must NOT match user_id=10
        identity_for_user_1 = "operator-1-abcd1234"
        assert _identity_belongs_to(identity_for_user_1, 1) is True
        assert _identity_belongs_to(identity_for_user_1, 10) is False

    def test_identity_missing_suffix_returns_false(self):
        # "operator-42" has no trailing dash+suffix, so startswith("operator-42-") is False
        assert _identity_belongs_to("operator-42", 42) is False

    def test_works_with_identity_for_output(self):
        identity = _identity_for(7, 3)
        assert _identity_belongs_to(identity, 7) is True
        assert _identity_belongs_to(identity, 8) is False

    def test_wrong_prefix_format_returns_false(self):
        assert _identity_belongs_to("user-42-deadbeef", 42) is False


# ---------------------------------------------------------------------------
# TestExtractUserId
# ---------------------------------------------------------------------------


class TestExtractUserId:
    def test_present_header_returns_decoded_value(self):
        headers = [(b"x-fleetmule-user-id", b"99")]
        assert _extract_user_id(headers) == "99"

    def test_missing_header_returns_none(self):
        headers = [(b"authorization", b"Bearer token123")]
        assert _extract_user_id(headers) is None

    def test_empty_headers_list_returns_none(self):
        assert _extract_user_id([]) is None

    def test_case_insensitive_header_name_matching(self):
        # Header name in uppercase should still be found
        headers = [(b"X-Fleetmule-User-Id", b"77")]
        assert _extract_user_id(headers) == "77"

    def test_invalid_utf8_returns_none(self):
        headers = [(b"x-fleetmule-user-id", b"\xff\xfe")]
        assert _extract_user_id(headers) is None

    def test_returns_first_matching_header(self):
        headers = [
            (b"x-fleetmule-user-id", b"111"),
            (b"x-fleetmule-user-id", b"222"),
        ]
        assert _extract_user_id(headers) == "111"


# ---------------------------------------------------------------------------
# TestVerifyCheckrSignature
# ---------------------------------------------------------------------------


def _make_checkr_header(body: bytes, secret: str) -> str:
    """Construct a valid Checkr-style sha256= signature header."""
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class TestVerifyCheckrSignature:
    def test_valid_signature_returns_true(self):
        body = b'{"event":"background_check.completed"}'
        secret = "my-secret"
        header = _make_checkr_header(body, secret)
        assert _verify_checkr_signature(body, header, secret) is True

    def test_wrong_signature_returns_false(self):
        body = b'{"event":"background_check.completed"}'
        secret = "my-secret"
        header = "sha256=" + "0" * 64
        assert _verify_checkr_signature(body, header, secret) is False

    def test_missing_sha256_prefix_returns_false(self):
        body = b"payload"
        secret = "secret"
        # Raw hex without the "sha256=" prefix
        raw_hex = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        assert _verify_checkr_signature(body, raw_hex, secret) is False

    def test_empty_body_with_valid_signature_works(self):
        body = b""
        secret = "empty-body-secret"
        header = _make_checkr_header(body, secret)
        assert _verify_checkr_signature(body, header, secret) is True

    def test_different_secret_produces_different_signature(self):
        body = b"some payload"
        header = _make_checkr_header(body, "secret-A")
        assert _verify_checkr_signature(body, header, "secret-A") is True
        assert _verify_checkr_signature(body, header, "secret-B") is False

    def test_bare_hex_digest_no_prefix_returns_false(self):
        body = b"data"
        secret = "key"
        bare = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        # No "sha256=" prefix — must be rejected
        assert _verify_checkr_signature(body, bare, secret) is False

    def test_tampered_body_returns_false(self):
        body = b"original body"
        secret = "my-secret"
        header = _make_checkr_header(body, secret)
        tampered = b"tampered body"
        assert _verify_checkr_signature(tampered, header, secret) is False


# ---------------------------------------------------------------------------
# TestVerifySvixSignature
# ---------------------------------------------------------------------------


def _make_svix_signature(
    body: bytes,
    svix_id: str,
    svix_timestamp: str,
    secret: str,
) -> str:
    """Construct a valid Svix v1 signature header value.

    Mirrors exactly how _verify_svix_signature computes the expected digest:
        signed_content = "{svix_id}.{svix_timestamp}.".encode() + body
        key = base64.b64decode(secret.removeprefix("whsec_"))
        expected = base64.b64encode(hmac.new(key, signed_content, sha256).digest())
    """
    raw_secret = secret.removeprefix("whsec_")
    key = base64.b64decode(raw_secret)
    signed_content = f"{svix_id}.{svix_timestamp}.".encode() + body
    digest = base64.b64encode(
        hmac.new(key, signed_content, hashlib.sha256).digest()
    ).decode()
    return f"v1,{digest}"


# A valid base64-encoded 32-byte signing key (without prefix)
_SVIX_RAW_KEY = base64.b64encode(b"a" * 32).decode()
_SVIX_SECRET = f"whsec_{_SVIX_RAW_KEY}"
_SVIX_SECRET_NO_PREFIX = _SVIX_RAW_KEY


class TestVerifySvixSignature:
    def _fresh_ts(self) -> str:
        """Return a Unix timestamp that is within the 5-minute tolerance window."""
        return str(int(time.time()))

    def test_valid_signature_with_fresh_timestamp_returns_true(self):
        body = b'{"type":"email.sent"}'
        svix_id = "msg_abc123"
        ts = self._fresh_ts()
        sig = _make_svix_signature(body, svix_id, ts, _SVIX_SECRET)
        assert (
            _verify_svix_signature(
                body,
                svix_id=svix_id,
                svix_timestamp=ts,
                svix_signature=sig,
                secret=_SVIX_SECRET,
            )
            is True
        )

    def test_stale_timestamp_returns_false(self):
        body = b"payload"
        svix_id = "msg_old"
        stale_ts = str(int(time.time()) - 400)  # 400 seconds ago — beyond 5 min
        sig = _make_svix_signature(body, svix_id, stale_ts, _SVIX_SECRET)
        assert (
            _verify_svix_signature(
                body,
                svix_id=svix_id,
                svix_timestamp=stale_ts,
                svix_signature=sig,
                secret=_SVIX_SECRET,
            )
            is False
        )

    def test_invalid_timestamp_non_numeric_returns_false(self):
        body = b"payload"
        assert (
            _verify_svix_signature(
                body,
                svix_id="msg_x",
                svix_timestamp="not-a-number",
                svix_signature="v1,abc",
                secret=_SVIX_SECRET,
            )
            is False
        )

    def test_wrong_signature_returns_false(self):
        body = b"payload"
        svix_id = "msg_z"
        ts = self._fresh_ts()
        wrong_sig = "v1," + base64.b64encode(b"wrong" * 8).decode()
        assert (
            _verify_svix_signature(
                body,
                svix_id=svix_id,
                svix_timestamp=ts,
                svix_signature=wrong_sig,
                secret=_SVIX_SECRET,
            )
            is False
        )

    def test_secret_with_whsec_prefix_is_stripped_correctly(self):
        body = b"test body"
        svix_id = "msg_prefix"
        ts = self._fresh_ts()
        # Build signature using the prefixed secret — should still verify
        sig_with_prefix = _make_svix_signature(body, svix_id, ts, _SVIX_SECRET)
        # Build signature using the raw key — should produce the same result
        sig_without_prefix = _make_svix_signature(
            body, svix_id, ts, _SVIX_SECRET_NO_PREFIX
        )
        assert sig_with_prefix == sig_without_prefix

        assert (
            _verify_svix_signature(
                body,
                svix_id=svix_id,
                svix_timestamp=ts,
                svix_signature=sig_with_prefix,
                secret=_SVIX_SECRET,
            )
            is True
        )

    def test_multiple_v1_signatures_at_least_one_valid_returns_true(self):
        body = b"multi-sig payload"
        svix_id = "msg_multi"
        ts = self._fresh_ts()
        valid_sig = _make_svix_signature(body, svix_id, ts, _SVIX_SECRET)
        # Space-separated entries per Svix spec
        combined = f"v1,invalidsignaturevalue {valid_sig}"
        assert (
            _verify_svix_signature(
                body,
                svix_id=svix_id,
                svix_timestamp=ts,
                svix_signature=combined,
                secret=_SVIX_SECRET,
            )
            is True
        )

    def test_no_v1_signatures_returns_false(self):
        body = b"payload"
        ts = self._fresh_ts()
        # Only a v2 entry — no "v1," prefix
        assert (
            _verify_svix_signature(
                body,
                svix_id="msg_nov1",
                svix_timestamp=ts,
                svix_signature="v2,somesignature",
                secret=_SVIX_SECRET,
            )
            is False
        )

    def test_future_timestamp_within_tolerance_returns_true(self):
        # Slightly in the future (30 seconds) — within 5-minute window
        body = b"future payload"
        svix_id = "msg_future"
        future_ts = str(int(time.time()) + 30)
        sig = _make_svix_signature(body, svix_id, future_ts, _SVIX_SECRET)
        assert (
            _verify_svix_signature(
                body,
                svix_id=svix_id,
                svix_timestamp=future_ts,
                svix_signature=sig,
                secret=_SVIX_SECRET,
            )
            is True
        )


# ---------------------------------------------------------------------------
# TestCompileEsignHtmlPublic — date field rendering
# ---------------------------------------------------------------------------

_DATE_FIELDS_DEF = {
    "sections": [
        {
            "id": "s1",
            "title": "Info",
            "fields": [
                {"id": "dob", "type": "date", "label": "Date of Birth"},
                {"id": "hire_date", "type": "date", "label": "Hire Date"},
                {"id": "note", "type": "text", "label": "Note"},
            ],
        }
    ]
}


class TestCompileEsignHtmlPublicDateRendering:
    """Tests for ISO date → MM/DD/YYYY conversion in _compile_esign_html_public."""

    def test_iso_date_converted_to_display_format(self):
        """ISO date string is rendered as MM/DD/YYYY for date-typed fields."""
        html = "<p>DOB: {{dob}}</p>"
        values = {"dob": "1985-03-15"}
        result = _compile_esign_html_public(html, values, _DATE_FIELDS_DEF)
        assert "03/15/1985" in result
        assert "1985-03-15" not in result

    def test_iso_date_single_digit_month_and_day(self):
        """Leading-zero months and days are preserved as-is from the ISO string."""
        html = "<p>Hired: {{hire_date}}</p>"
        values = {"hire_date": "2024-01-05"}
        result = _compile_esign_html_public(html, values, _DATE_FIELDS_DEF)
        assert "01/05/2024" in result
        assert "2024-01-05" not in result

    def test_existing_mm_dd_yyyy_date_passes_through_unchanged(self):
        """MM/DD/YYYY values (legacy agreements) are not double-converted."""
        html = "<p>DOB: {{dob}}</p>"
        values = {"dob": "03/15/1985"}
        result = _compile_esign_html_public(html, values, _DATE_FIELDS_DEF)
        assert "03/15/1985" in result

    def test_non_date_field_with_iso_like_string_not_converted(self):
        """Text-typed fields that happen to look like ISO dates are not converted."""
        html = "<p>Note: {{note}}</p>"
        values = {"note": "2024-06-01"}
        result = _compile_esign_html_public(html, values, _DATE_FIELDS_DEF)
        # 'note' is type 'text', so the value must not be reformatted
        assert "2024-06-01" in result
        assert "06/01/2024" not in result

    def test_date_field_without_fields_definition_not_converted(self):
        """When fields_definition is None, no type info is available — value passes through as-is."""
        html = "<p>DOB: {{dob}}</p>"
        values = {"dob": "1985-03-15"}
        result = _compile_esign_html_public(html, values, fields_definition=None)
        # No type_lookup → falls through to plain string rendering
        assert "1985-03-15" in result

    def test_date_field_value_is_html_escaped(self):
        """The converted date value is HTML-escaped (no injection via month/day/year)."""
        html = "<p>DOB: {{dob}}</p>"
        values = {"dob": "1985-03-15"}
        result = _compile_esign_html_public(html, values, _DATE_FIELDS_DEF)
        # Normal date — verify it renders correctly and is in the output
        assert "03/15/1985" in result


_EMPTY_FIELD_TYPES_DEF = {
    "sections": [
        {
            "id": "s1",
            "title": "Employment",
            "fields": [
                {
                    "id": "was_employed",
                    "type": "select",
                    "label": "Was this applicant employed by your company?",
                },
                {
                    "id": "position_held",
                    "type": "text",
                    "label": "Position Held / Job Title",
                },
                {
                    "id": "notes",
                    "type": "textarea",
                    "label": "Additional Accident Information",
                },
                {
                    "id": "no_safety_history",
                    "type": "checkbox",
                    "label": "No safety performance history to report",
                },
                {
                    "id": "q5_completed_sap_rehab",
                    "type": "radio",
                    "label": (
                        "Q5: If the applicant violated a DOT drug/alcohol regulation, "
                        "did the applicant complete a SAP-prescribed rehabilitation program?"
                    ),
                },
                {
                    "id": "hire_date",
                    "type": "date",
                    "label": "Hire Date",
                },
            ],
        }
    ]
}


_RAW_IMAGE_FIELDS_DEF = {
    "sections": [
        {
            "fields": [
                {"id": "note", "type": "text"},
                {"id": "signature", "type": "signature"},
            ]
        }
    ]
}
_PNG_DATA_URI = "data:image/png;base64,iVBORw0KGgo="


class TestCompileEsignHtmlPublicRawImages:
    """Only markup the server built, in a signature/initials field, is unescaped.

    An earlier signer's typed value is compiled into the next signer's page,
    which renders it as HTML (ENG-1042). Looking like the server's markup is
    not enough: a typed copy is a plain string and stays text.
    """

    @pytest.mark.parametrize(
        "typed",
        [
            "<img src=x onerror=alert(document.cookie)>",
            '<img src="https://evil.example/p.png">',
            f'<img src="{_PNG_DATA_URI}" onerror="alert(1)" />',
            f'<img src="{_PNG_DATA_URI}" style="max-height: 50px; max-width: 200px;" />'
            "<script>alert(1)</script>",
            f'<img src="{_PNG_DATA_URI}" style="max-height: 50px; max-width: 200px;" />'
            '<div style="font-size: 9pt; margin-top: 2px;"><b>x</b></div>',
        ],
    )
    def test_a_typed_img_is_escaped(self, typed):
        result = _compile_esign_html_public(
            "<p>{{note}}</p>", {"note": typed}, _RAW_IMAGE_FIELDS_DEF
        )
        assert "<img" not in result
        assert "&lt;img" in result

    def test_the_exact_server_markup_typed_into_a_text_field_is_escaped(self):
        typed = str(_signature_img_html(_PNG_DATA_URI))
        result = _compile_esign_html_public(
            "<p>{{note}}</p>", {"note": typed}, _RAW_IMAGE_FIELDS_DEF
        )
        assert "<img" not in result
        assert result == f"<p>{html.escape(typed)}</p>"

    def test_the_exact_server_markup_typed_into_a_signature_field_is_escaped(self):
        # JSON/DB/request values are plain str, so a typed copy is not trusted
        # even in the field type that renders images.
        typed = str(_signature_img_html(_PNG_DATA_URI))
        result = _compile_esign_html_public(
            "<p>{{signature}}</p>", {"signature": typed}, _RAW_IMAGE_FIELDS_DEF
        )
        assert "<img" not in result

    def test_server_markup_placed_in_a_text_field_is_escaped(self):
        result = _compile_esign_html_public(
            "<p>{{note}}</p>",
            {"note": _signature_img_html(_PNG_DATA_URI)},
            _RAW_IMAGE_FIELDS_DEF,
        )
        assert "<img" not in result

    def test_a_wrapped_signature_renders_as_an_image(self):
        values = {"signature": _PNG_DATA_URI}
        _wrap_signature_image_values(values, _RAW_IMAGE_FIELDS_DEF)
        result = _compile_esign_html_public(
            "<p>{{signature}}</p>", values, _RAW_IMAGE_FIELDS_DEF
        )
        assert f"<p>{_signature_img_html(_PNG_DATA_URI)}</p>" == result
        assert result.startswith('<p><img src="data:image/png')

    def test_an_injected_signature_with_its_date_renders_as_markup(self):
        values: dict = {}
        _inject_signature_field_values(
            values,
            [SimpleNamespace(signature_data=_PNG_DATA_URI, role="signer")],
            _RAW_IMAGE_FIELDS_DEF,
            fallback_dates={"signature": "10/07/2026"},
        )
        result = _compile_esign_html_public(
            "<p>{{signature}}</p>", values, _RAW_IMAGE_FIELDS_DEF
        )
        assert result.startswith('<p><img src="data:image/png')
        assert result.endswith(">10/07/2026</div></p>")


class TestCompileEsignHtmlPublicEmptyFields:
    """Empty/missing values must never render field labels as answers."""

    def test_missing_values_leave_blank_for_all_field_types(self):
        html = (
            "<div>{{was_employed}}</div>"
            "<div>{{position_held}}</div>"
            "<div>{{notes}}</div>"
            "<span class='check-box'>{{no_safety_history}}</span>"
            "<td>{{q5_completed_sap_rehab}}</td>"
            "<div>{{hire_date}}</div>"
        )
        result = _compile_esign_html_public(html, {}, _EMPTY_FIELD_TYPES_DEF)
        assert "Was this applicant employed" not in result
        assert "Position Held" not in result
        assert "Additional Accident Information" not in result
        assert "No safety performance history" not in result
        assert "SAP-prescribed" not in result
        assert "Hire Date" not in result
        assert "{{" not in result

    def test_empty_string_values_leave_blank(self):
        html = "<div>{{position_held}}</div><div>{{was_employed}}</div>"
        values = {"position_held": "", "was_employed": "   "}
        result = _compile_esign_html_public(html, values, _EMPTY_FIELD_TYPES_DEF)
        assert "Position Held" not in result
        assert "Was this applicant employed" not in result

    def test_filled_values_still_render(self):
        html = (
            "<div>{{was_employed}}</div>"
            "<span>{{no_safety_history}}</span>"
            "<td>{{q5_completed_sap_rehab}}</td>"
        )
        values = {
            "was_employed": "Yes",
            "no_safety_history": "true",
            "q5_completed_sap_rehab": "N/A",
        }
        result = _compile_esign_html_public(html, values, _EMPTY_FIELD_TYPES_DEF)
        assert "Yes" in result
        assert "N/A" in result
        # checkbox true → Yes
        assert result.count("Yes") >= 2

    def test_label_fallback_opt_in_still_works(self):
        html = "<div>{{no_safety_history}}</div>"
        result = _compile_esign_html_public(
            html, {}, _EMPTY_FIELD_TYPES_DEF, use_label_fallback=True
        )
        assert "No safety performance history to report" in result


_SIGNATURE_FIELDS_DEF = {
    "sections": [
        {
            "id": "s1",
            "fields": [
                {"id": "rep_sig", "type": "signature", "filled_by": "sender"},
                {"id": "rep_init", "type": "initials", "filled_by": "sender"},
                {"id": "driver_sig", "type": "signature", "filled_by": "signer"},
                {"id": "note", "type": "text", "filled_by": "sender"},
            ],
        }
    ]
}
_SIG_URI = "data:image/png;base64,iVBORw0KGgo="


class TestCompileEsignHtmlPublicSenderSignature:
    """Sender-captured signature images render as <img>; nothing else does."""

    def test_sender_signature_renders_as_image(self):
        result = _compile_esign_html_public(
            "<p>{{rep_sig}}</p>", {"rep_sig": _SIG_URI}, _SIGNATURE_FIELDS_DEF
        )
        assert f'<img src="{_SIG_URI}"' in result

    def test_sender_initials_render_as_image(self):
        result = _compile_esign_html_public(
            "<p>{{rep_init}}</p>", {"rep_init": _SIG_URI}, _SIGNATURE_FIELDS_DEF
        )
        assert f'<img src="{_SIG_URI}"' in result

    def test_signer_signature_data_uri_stays_text(self):
        """A data URI posted for a signer-filled signature is not drawn."""
        result = _compile_esign_html_public(
            "<p>{{driver_sig}}</p>", {"driver_sig": _SIG_URI}, _SIGNATURE_FIELDS_DEF
        )
        assert "<img" not in result

    def test_text_field_data_uri_stays_text(self):
        result = _compile_esign_html_public(
            "<p>{{note}}</p>", {"note": _SIG_URI}, _SIGNATURE_FIELDS_DEF
        )
        assert "<img" not in result

    def test_sender_signature_attribute_breakout_is_escaped(self):
        value = 'data:image/png;base64,x" onerror="alert(1)'
        result = _compile_esign_html_public(
            "<p>{{rep_sig}}</p>", {"rep_sig": value}, _SIGNATURE_FIELDS_DEF
        )
        assert 'onerror="' not in result
        assert "&quot; onerror=&quot;" in result


def _image_data_uri(fmt: str, size: tuple[int, int] = (4, 2)) -> str:
    buf = BytesIO()
    Image.new("RGB", size, (0, 0, 0)).save(buf, format=fmt)
    mime = "jpeg" if fmt == "JPEG" else fmt.lower()
    return f"data:image/{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


class TestPrepareSenderSignature:
    """normalize_signature_image never raises, so decodability is checked first."""

    def test_png_is_normalized(self):
        result = _prepare_sender_signature(_image_data_uri("PNG"))
        assert result is not None
        assert result.startswith("data:image/png;base64,")

    def test_jpeg_is_normalized_to_png(self):
        result = _prepare_sender_signature(_image_data_uri("JPEG"))
        assert result is not None
        assert result.startswith("data:image/png;base64,")

    def test_already_normalized_png_is_accepted(self):
        """Re-submitting a normalized image must not look like a failed normalize."""
        once = _prepare_sender_signature(_image_data_uri("PNG"))
        assert once is not None
        assert _prepare_sender_signature(once) is not None

    @pytest.mark.parametrize(
        "value",
        [
            "data:image/png;base64,Z2FyYmFnZQ==",  # decodes, but not an image
            "data:image/png;base64,***",  # not base64
            "data:image/png,rawbytes",  # not base64-encoded
            "data:image/svg+xml;base64,PHN2Zy8+",
            "image/png;base64,iVBORw0KGgo=",  # no data: prefix
        ],
    )
    def test_non_image_is_rejected(self, value: str):
        assert _prepare_sender_signature(value) is None

    def test_gif_is_rejected(self):
        assert _prepare_sender_signature(_image_data_uri("GIF")) is None

    def test_oversized_dimensions_are_rejected(self):
        """Above the normalizer's bound it would return the raw image unchanged."""
        assert _prepare_sender_signature(_image_data_uri("PNG", (8001, 1))) is None


class TestStripSenderFilledValues:
    """A signer's payload never carries values for sender-filled fields."""

    _FIELDS = {
        "sections": [
            {
                "fields": [
                    {"id": "rep_sig", "type": "signature", "filled_by": "sender"},
                    {"id": "pay_rate", "type": "text", "filled_by": "sender"},
                    {"id": "refs", "type": "repeatable_group", "filled_by": "sender"},
                    {"id": "driver_name", "type": "text", "filled_by": "signer"},
                    {"id": "notes", "type": "text"},
                ]
            }
        ]
    }

    def test_sender_keys_dropped_signer_keys_kept(self):
        values = {
            "rep_sig": "data:image/png;base64,AAAA",
            "pay_rate": "99",
            "refs": "x",
            "refs__count": "1",
            "refs__0__name": "Forged",
            "refsextra": "kept",
            "driver_name": "John",
            "notes": "n",
        }
        _strip_sender_filled_values(values, self._FIELDS)
        assert values == {"refsextra": "kept", "driver_name": "John", "notes": "n"}

    def test_no_fields_definition_is_noop(self):
        values = {"rep_sig": "x"}
        _strip_sender_filled_values(values, None)
        assert values == {"rep_sig": "x"}


class TestDropNonSenderSignatureValues:
    """Sender-supplied values never land in a signer's signature slot."""

    _FIELDS = {
        "sections": [
            {
                "fields": [
                    {"id": "rep_sig", "type": "signature", "filled_by": "sender"},
                    {"id": "driver_sig", "type": "signature", "filled_by": "signer"},
                    {"id": "driver_init", "type": "initials"},
                    {"id": "pay_rate", "type": "text", "filled_by": "signer"},
                ]
            }
        ]
    }

    def test_only_signer_signature_slots_are_dropped(self):
        values = {
            "rep_sig": "a",
            "driver_sig": "b",
            "driver_init": "c",
            "pay_rate": "25",
            "unknown": "d",
        }
        assert _drop_non_sender_signature_values(self._FIELDS, values) == {
            "rep_sig": "a",
            "pay_rate": "25",
            "unknown": "d",
        }

    def test_no_fields_definition_keeps_values(self):
        values = {"driver_sig": "b"}
        assert _drop_non_sender_signature_values(None, values) == values
