"""Unit tests for flattening the inbox composer's markup to plain text.

The inputs are what a browser's ``innerHTML`` holds for a ``contentEditable``:
one block per pasted line, ``<br>`` for a typed break, and ``&``, ``<``, ``>``
and the non-breaking space escaped in the text between.

No database, no async — pure function assertions only.
"""

from src.services.unifiedchat_service.plain_text import to_plain_text


class TestComposerLines:
    """Each block the editor writes is a line of the message."""

    def test_pasted_block_becomes_one_line_per_block(self):
        # ENG-1095: a pasted schedule reached the driver's phone as markup.
        markup = (
            "Hi Terry, here's your DT sched:"
            "<div>Name: TERRY WEBB</div>"
            "<div>Test Site: 24/7 DRUG &amp; ALCOHOL TESTING CENTER</div>"
            "<div>Phone: (404) 963-5767</div>"
        )
        assert to_plain_text(markup) == (
            "Hi Terry, here's your DT sched:\n"
            "Name: TERRY WEBB\n"
            "Test Site: 24/7 DRUG & ALCOHOL TESTING CENTER\n"
            "Phone: (404) 963-5767"
        )

    def test_empty_block_is_a_blank_line(self):
        markup = "First<div>Second</div><div><br></div><div>Fourth</div>"
        assert to_plain_text(markup) == "First\nSecond\n\nFourth"

    def test_line_break_tags(self):
        assert to_plain_text("a<br>b<br/><br />c") == "a\nb\n\nc"

    def test_break_closing_a_block_adds_no_blank_line(self):
        assert to_plain_text("<div>a<br></div><div>b</div>") == "a\nb"

    def test_typed_newlines_are_kept(self):
        # The editor is ``white-space: pre-wrap``: Shift+Enter is a newline
        # character in the text, not an element.
        assert to_plain_text("one\ntwo &amp; three") == "one\ntwo & three"

    def test_only_an_empty_block_is_no_message(self):
        assert to_plain_text("<div><br></div>") == ""


class TestComposerFormatting:
    def test_inline_formatting_is_dropped(self):
        markup = "<b>bold</b> <i>italic</i> <strike>struck</strike>"
        assert to_plain_text(markup) == "bold italic struck"

    def test_code_loses_its_caret_padding(self):
        # An empty <code> is padded with a zero-width space to hold the caret.
        markup = '<code class="rounded bg-muted">​ABC123</code>&nbsp;is your code'
        assert to_plain_text(markup) == "ABC123 is your code"

    def test_bullet_list(self):
        markup = "Bring:<ul><li>CDL</li><li>Medical card</li></ul>Thanks"
        assert to_plain_text(markup) == "Bring:\n- CDL\n- Medical card\nThanks"

    def test_numbered_list(self):
        markup = "<ol><li>Sign in</li><li><b>Upload</b> the form</li></ol>"
        assert to_plain_text(markup) == "1. Sign in\n2. Upload the form"

    def test_link_keeps_its_url_after_the_label(self):
        markup = (
            'Fill in <a href="https://app.example.com/f/1" class="text-primary '
            'underline" contenteditable="false">the form</a> today'
        )
        assert to_plain_text(markup) == (
            "Fill in the form (https://app.example.com/f/1) today"
        )

    def test_link_labelled_with_its_own_url_is_not_repeated(self):
        markup = '<a href="https://example.com/a">https://example.com/a</a>'
        assert to_plain_text(markup) == "https://example.com/a"


class TestEscapedCharacters:
    """What was typed comes back as typed, including what looks like markup."""

    def test_ampersand(self):
        assert to_plain_text("Tom &amp; Jerry") == "Tom & Jerry"

    def test_typed_angle_brackets_are_text(self):
        assert to_plain_text("5 &lt; 6, &lt;div&gt; stays") == "5 < 6, <div> stays"

    def test_non_breaking_spaces_become_spaces(self):
        assert to_plain_text("a&nbsp;&nbsp;b") == "a  b"


class TestTextWithoutMarkup:
    """The agent and server-built messages arrive as plain text already."""

    def test_plain_text_is_returned_untouched(self):
        text = "  Load 42 & 43: weight < 80,000 lbs > 70,000\n\nThanks  "
        assert to_plain_text(text) == text

    def test_bare_ampersand_word_is_not_decoded(self):
        # An HTML parser reads ``&reg`` here as the registered-trademark sign.
        assert to_plain_text("license&registration") == "license&registration"

    def test_angle_bracket_token_is_not_a_tag(self):
        assert to_plain_text("Use <PROMO> at checkout") == "Use <PROMO> at checkout"

    def test_unknown_tag_survives_beside_real_markup(self):
        assert to_plain_text("Use <PROMO><br>today") == "Use <PROMO>\ntoday"

    def test_none_and_empty(self):
        assert to_plain_text(None) == ""
        assert to_plain_text("") == ""
