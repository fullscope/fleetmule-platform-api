"""Unit tests for the outbound sender-name/role signature helpers.

Covers the two pure functions in ``sender_signature.py``:
- ``build_signed_content`` — telegram (Markdown-escaped header) + sms (plain).
- ``build_email_signature_html`` — html-escaped signature block for email.

No database, no async — pure function assertions only.
"""

from fleetmule_core.models.uc_message import ChannelType

from src.services.unifiedchat_service.sender_signature import (
    MAX_SIGNATURE_FIELD_LEN,
    build_email_signature_html,
    build_signed_content,
)


class TestBuildSignedContentTelegram:
    """Telegram signs with a 'Name (Role) wrote:' header, Markdown-escaped."""

    def test_name_and_role_header(self):
        result = build_signed_content(
            "Hi there", ChannelType.telegram, "Alice", "Recruiter"
        )
        assert result == "Alice (Recruiter) wrote:\n\nHi there"

    def test_name_only_header(self):
        result = build_signed_content("Hi there", ChannelType.telegram, "Alice", None)
        assert result == "Alice wrote:\n\nHi there"

    def test_markdown_chars_in_name_are_escaped(self):
        """Underscores/asterisks must be escaped so Telegram doesn't 400."""
        result = build_signed_content("body", ChannelType.telegram, "A_B*C", "lead`dev")
        # Each control char is backslash-prefixed.
        assert "A\\_B\\*C" in result
        assert "lead\\`dev" in result
        # The escaped name/role sit in the header, body untouched.
        assert result == "A\\_B\\*C (lead\\`dev) wrote:\n\nbody"

    def test_bracket_and_backslash_escaped(self):
        result = build_signed_content("b", ChannelType.telegram, "a[x]\\y", None)
        assert result == "a\\[x]\\\\y wrote:\n\nb"

    def test_body_markdown_left_intact(self):
        """The message body keeps its intentional Markdown formatting."""
        result = build_signed_content(
            "*bold* _italic_", ChannelType.telegram, "Alice", None
        )
        assert result.endswith("*bold* _italic_")


class TestBuildSignedContentSms:
    """SMS is plain text — signature appended below with real newlines."""

    def test_name_and_role(self):
        result = build_signed_content("Hello", ChannelType.sms, "Bob", "Dispatcher")
        assert result == "Hello\n\nBob\nDispatcher"

    def test_name_only(self):
        result = build_signed_content("Hello", ChannelType.sms, "Bob", None)
        assert result == "Hello\n\nBob"

    def test_no_markdown_escaping_on_sms(self):
        """Plain-text channel must not mangle special characters."""
        result = build_signed_content("Hello", ChannelType.sms, "A_B*C", None)
        assert result == "Hello\n\nA_B*C"


class TestBuildSignedContentEdgeCases:
    """Guards that return the body unchanged."""

    def test_empty_name_returns_body(self):
        assert build_signed_content("body", ChannelType.sms, "", "Role") == "body"

    def test_none_name_returns_body(self):
        assert build_signed_content("body", ChannelType.telegram, None, None) == "body"

    def test_blank_body_returns_body_unchanged(self):
        assert build_signed_content("   ", ChannelType.sms, "Bob", None) == "   "

    def test_none_content_returns_empty(self):
        assert build_signed_content(None, ChannelType.sms, "Bob", None) == ""

    def test_whitespace_only_name_treated_as_empty(self):
        assert build_signed_content("body", ChannelType.sms, "   ", None) == "body"

    def test_name_is_length_capped(self):
        long_name = "x" * (MAX_SIGNATURE_FIELD_LEN + 50)
        result = build_signed_content("body", ChannelType.sms, long_name, None)
        signed_name = result.split("\n\n")[1]
        assert len(signed_name) == MAX_SIGNATURE_FIELD_LEN


class TestBuildEmailSignatureHtml:
    """Email signature is an html-escaped block appended to the HTML body."""

    def test_name_and_role(self):
        result = build_email_signature_html("Alice", "Recruiter")
        assert result == "<br><br>Alice<br>Recruiter"

    def test_name_only(self):
        result = build_email_signature_html("Alice", None)
        assert result == "<br><br>Alice"

    def test_html_in_name_is_escaped(self):
        """A name/role can't inject markup into the outgoing email."""
        result = build_email_signature_html("<b>x</b>", "a&b<script>")
        assert "<b>" not in result
        assert "&lt;b&gt;x&lt;/b&gt;" in result
        assert "a&amp;b&lt;script&gt;" in result

    def test_empty_name_returns_empty_string(self):
        assert build_email_signature_html("", "Role") == ""
        assert build_email_signature_html(None, None) == ""

    def test_whitespace_name_returns_empty_string(self):
        assert build_email_signature_html("   ", "Role") == ""

    def test_fields_are_length_capped(self):
        long_role = "y" * (MAX_SIGNATURE_FIELD_LEN + 50)
        result = build_email_signature_html("Alice", long_role)
        # "<br><br>Alice<br>" + capped role
        assert result.endswith("y" * MAX_SIGNATURE_FIELD_LEN)
        assert ("y" * (MAX_SIGNATURE_FIELD_LEN + 1)) not in result
