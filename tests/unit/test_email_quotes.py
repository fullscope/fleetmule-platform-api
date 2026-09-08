"""Quoted-reply stripping for model-facing email bodies."""

from __future__ import annotations

from src.utils.email_quotes import strip_quoted_reply

# The real body of UC message 2603: a new accident report for unit U-100 /
# driver John Max, replying over a claims discussion which itself quotes an
# older accident report for unit 554427 / driver Sherman Gamble. Read whole,
# the classifier labelled it a status update on the *older* claim.
_REPLY_OVER_THREAD = (
    "ACCIDENT/INCIDENT REPORT:\r\n"
    "\r\n"
    "Unit: U-100\r\n"
    "Driver: john Max\r\n"
    "Date of Loss: 07/31/2026\r\n"
    "\r\n"
    "On Fri, Aug 14, 2026 at 12:38 AM High Tech <danevhome01@gmail.com> wrote:\r\n"
    "\r\n"
    "> Any repairs would be handled with the vehicle owner. However since there\r\n"
    "> is already an action claim with National General Insurance for Daniel\r\n"
    "> Sharpe they would be handling the repairs\r\n"
    ">\r\n"
    ">> ACCIDENT/INCIDENT REPORT:\r\n"
    ">> Unit: 554427 (RL)\r\n"
    ">> Driver: SHERMAN GAMBLE\r\n"
)


def test_keeps_only_the_new_part_of_a_reply():
    result = strip_quoted_reply(_REPLY_OVER_THREAD)

    assert "U-100" in result
    assert "john Max" in result
    assert "Sherman Gamble" not in result
    assert "National General" not in result
    assert "wrote:" not in result


def test_plain_message_is_unchanged():
    body = "ACCIDENT/INCIDENT REPORT:\n\nUnit: U-100\nDriver: john Max"

    assert strip_quoted_reply(body) == body


def test_bottom_posted_reply_keeps_everything():
    """Cutting at the marker would leave nothing — keep the whole body."""
    body = (
        "On Fri, Aug 14, 2026 at 12:38 AM Someone <a@b.com> wrote:\n"
        "> what is the status?\n"
        "\n"
        "The report was filed this morning.\n"
    )

    result = strip_quoted_reply(body)

    assert "The report was filed this morning." in result


def test_outlook_original_message_divider():
    body = (
        "Please see attached.\n"
        "\n"
        "-----Original Message-----\n"
        "From: adjuster@example.com\n"
        "Sent: Monday, August 10, 2026\n"
        "Subject: claim 12345\n"
        "\n"
        "We need the police report.\n"
    )

    assert strip_quoted_reply(body) == "Please see attached."


def test_outlook_header_block_without_divider():
    body = (
        "Confirmed, unit U-100 is back in service.\n"
        "\n"
        "From: dispatch@example.com\n"
        "Sent: Monday, August 10, 2026 9:14 AM\n"
        "To: safety@example.com\n"
        "\n"
        "Is the unit repaired?\n"
    )

    assert strip_quoted_reply(body) == "Confirmed, unit U-100 is back in service."


def test_from_in_prose_is_not_a_boundary():
    """A bare 'From:' with no header block under it is just text."""
    body = "From: the yard, not the shop.\nThe truck left at noon."

    assert strip_quoted_reply(body) == body


def test_wrapped_attribution_line():
    body = (
        "New report attached.\n"
        "\n"
        "On Fri, Aug 14, 2026 at 12:38 AM High Tech\n"
        "<danevhome01@gmail.com> wrote:\n"
        "\n"
        "> the original note\n"
    )

    assert strip_quoted_reply(body) == "New report attached."


def test_empty_body():
    assert strip_quoted_reply("") == ""
    assert strip_quoted_reply("   \n  ") == ""
