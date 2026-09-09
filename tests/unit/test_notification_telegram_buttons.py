"""Inline-keyboard building for Telegram notification delivery.

Telegram rejects the whole ``sendMessage`` call on a malformed ``reply_markup``,
so a button we cannot build must cost the message its keyboard and never its
delivery. That is the property most of these pin.
"""

from __future__ import annotations

import pytest

from src.workers.tasks.notification_dispatch import _inline_keyboard

BASE = "https://app.example.com"


def test_none_and_empty_produce_no_keyboard():
    assert _inline_keyboard(None, BASE) is None
    assert _inline_keyboard([], BASE) is None


def test_site_relative_url_is_resolved_against_the_frontend_base():
    markup = _inline_keyboard(
        [[{"text": "Enroll", "url": "/carriers/1/settings"}]], BASE
    )
    assert markup == {
        "inline_keyboard": [
            [{"text": "Enroll", "url": "https://app.example.com/carriers/1/settings"}]
        ]
    }


def test_absolute_url_is_left_alone():
    markup = _inline_keyboard([[{"text": "Docs", "url": "https://x.test/a"}]], BASE)
    assert markup["inline_keyboard"][0][0]["url"] == "https://x.test/a"


def test_rows_are_preserved():
    markup = _inline_keyboard(
        [[{"text": "A", "url": "/a"}], [{"text": "B", "url": "/b"}]], BASE
    )
    assert len(markup["inline_keyboard"]) == 2


@pytest.mark.parametrize(
    "button",
    [
        {"text": "No url"},
        {"url": "/no-text"},
        {"text": "", "url": "/a"},
        {"text": "Scheme", "url": "javascript:alert(1)"},
        {"text": "Relative", "url": "carriers/1"},
        # The payload arrives as JSON off a queue, so a non-string url is
        # reachable: it must drop the button, not raise out of the dispatch
        # and lose the whole alert.
        {"text": "Numeric url", "url": 123},
        {"text": "List url", "url": ["/a"]},
        {"text": "Dict url", "url": {"href": "/a"}},
        "not a dict",
    ],
)
def test_an_unusable_button_is_dropped(button):
    assert _inline_keyboard([[button]], BASE) is None


def test_an_unusable_button_does_not_take_its_row_down():
    markup = _inline_keyboard([[{"text": "Good", "url": "/ok"}, {"text": "Bad"}]], BASE)
    assert markup == {
        "inline_keyboard": [[{"text": "Good", "url": "https://app.example.com/ok"}]]
    }


@pytest.mark.parametrize("buttons", ["/a", 7, {"text": "x"}, [{"text": "x"}]])
def test_a_malformed_payload_yields_no_keyboard_rather_than_raising(buttons):
    assert _inline_keyboard(buttons, BASE) is None
