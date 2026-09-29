"""Unit tests for flattening a Telegram rich message into inbox text."""

from __future__ import annotations

from src.services.unifiedchat_service.telegram.rich_message import (
    rich_message_to_text,
)


def _para(*text) -> dict:
    return {"type": "paragraph", "text": list(text)}


def _item(label: str, *blocks: dict, **extra) -> dict:
    return {"label": label, "blocks": list(blocks), **extra}


class TestRichMessageToText:
    def test_compliance_scan_reads_as_heading_paragraphs_and_bullets(self):
        """The shape core's compliance scan arrives in: a heading, two
        paragraphs, then a bulleted list whose items carry bold text and a
        custom emoji."""
        rich = {
            "blocks": [
                {
                    "type": "heading",
                    "size": 3,
                    "text": {"type": "bold", "text": "Compliance Scan — Forward"},
                },
                _para("⚠️ 597 active alerts (+1 since last run)"),
                _para("🔴 11 critical · 🟡 586 warning"),
                {"type": "heading", "size": 4, "text": "Top alerts"},
                {
                    "type": "list",
                    "items": [
                        _item(
                            "•",
                            _para(
                                {
                                    "type": "custom_emoji",
                                    "custom_emoji_id": "1",
                                    "alternative_text": "🔴",
                                },
                                " IRP cab card — ",
                                {"type": "bold", "text": "8497"},
                            ),
                        ),
                        _item("•", _para("🔴 IRP cab card — 955")),
                    ],
                },
            ]
        }

        assert rich_message_to_text(rich) == (
            "Compliance Scan — Forward\n\n"
            "⚠️ 597 active alerts (+1 since last run)\n\n"
            "🔴 11 critical · 🟡 586 warning\n\n"
            "Top alerts\n\n"
            "• 🔴 IRP cab card — 8497\n"
            "• 🔴 IRP cab card — 955"
        )

    def test_web_link_keeps_its_url_after_the_label(self):
        rich = {
            "blocks": [
                _para(
                    "Here's the page: ",
                    {
                        "type": "url",
                        "text": "Settings — Integrations",
                        "url": "https://app.fleetmule.com/settings/integrations",
                    },
                )
            ]
        }

        assert rich_message_to_text(rich) == (
            "Here's the page: Settings — Integrations "
            "(https://app.fleetmule.com/settings/integrations)"
        )

    def test_bare_url_is_not_repeated(self):
        url = "https://info.accusourcehr.com/fleetmule-exclusive-pricing"
        rich = {"blocks": [_para({"type": "url", "text": url, "url": url})]}

        assert rich_message_to_text(rich) == url

    def test_mentions_show_the_name_not_the_user_id(self):
        rich = {
            "blocks": [
                _para(
                    {"type": "url", "text": "Jaimiah", "url": "tg://user?id=42"},
                    " and ",
                    {
                        "type": "text_mention",
                        "text": "Arnold",
                        "user": {"id": 7, "is_bot": False, "first_name": "Arnold"},
                    },
                )
            ]
        }

        assert rich_message_to_text(rich) == "Jaimiah and Arnold"

    def test_nested_formatting_is_flattened(self):
        rich = {
            "blocks": [
                _para(
                    {
                        "type": "italic",
                        "text": ["a ", {"type": "bold", "text": ["b", " c"]}],
                    }
                )
            ]
        }

        assert rich_message_to_text(rich) == "a b c"

    def test_ordered_list_with_nested_sub_list_and_checkboxes(self):
        rich = {
            "blocks": [
                {
                    "type": "list",
                    "items": [
                        _item(
                            "1.",
                            _para("Renew permits"),
                            {
                                "type": "list",
                                "items": [_item("•", _para("NM"))],
                            },
                        ),
                        _item("2.", _para("File IFTA"), has_checkbox=True),
                        _item(
                            "3.",
                            _para("Pay HVUT"),
                            has_checkbox=True,
                            is_checked=True,
                        ),
                    ],
                }
            ]
        }

        assert rich_message_to_text(rich) == (
            "1. Renew permits\n  • NM\n2. [ ] File IFTA\n3. [x] Pay HVUT"
        )

    def test_table_renders_one_row_per_line(self):
        cell = {"align": "left", "valign": "top"}
        rich = {
            "blocks": [
                {
                    "type": "table",
                    "cells": [
                        [
                            {**cell, "text": "Truck", "is_header": True},
                            {**cell, "text": "Expires", "is_header": True},
                        ],
                        [{**cell, "text": "8497"}, {**cell, "text": "Aug 27"}],
                    ],
                }
            ]
        }

        assert rich_message_to_text(rich) == "Truck | Expires\n8497 | Aug 27"

    def test_blockquote_prefixes_each_line_and_adds_the_credit(self):
        rich = {
            "blocks": [
                {
                    "type": "blockquote",
                    "blocks": [_para("line one"), _para("line two")],
                    "credit": "Jireh",
                }
            ]
        }

        assert rich_message_to_text(rich) == "> line one\n>\n> line two\n\n— Jireh"

    def test_media_block_uses_its_caption_or_a_label(self):
        rich = {
            "blocks": [
                {
                    "type": "photo",
                    "photo": [{"file_id": "p", "file_unique_id": "u"}],
                    "caption": {"text": "cab card"},
                },
                {"type": "video", "video": {"file_id": "v"}},
            ]
        }

        assert rich_message_to_text(rich) == "cab card\n\n[Video]"

    def test_divider_pre_and_unknown_block_types(self):
        rich = {
            "blocks": [
                {"type": "pre", "text": "x = 1", "language": "python"},
                {"type": "divider"},
                {"type": "anchor", "name": "top"},
                {"type": "some_future_block", "text": "still readable"},
            ]
        }

        assert rich_message_to_text(rich) == "x = 1\n\n---\n\nstill readable"

    def test_returns_none_when_there_is_nothing_to_show(self):
        assert rich_message_to_text(None) is None
        assert rich_message_to_text("not a rich message") is None
        assert rich_message_to_text({"blocks": []}) is None
        assert (
            rich_message_to_text({"blocks": [{"type": "anchor", "name": "a"}]}) is None
        )
        assert rich_message_to_text({"blocks": [_para("  ")]}) is None

    def test_malformed_shapes_never_raise(self):
        """Ingest runs in a retrying Celery task: an exception here would drop
        the whole message after three attempts, which is worse than a blank."""
        malformed = [
            {"blocks": "text"},
            {"blocks": [None, 5, "x", []]},
            {"blocks": [{"type": "table", "cells": 3.5}]},
            {"blocks": [{"type": "table", "cells": [None, [None, 1]]}]},
            {"blocks": [{"type": "list", "items": {"label": "•"}}]},
            {"blocks": [{"type": "list", "items": [None, {"blocks": 7}]}]},
            {"blocks": [{"type": "paragraph", "text": {"type": "bold"}}]},
            {"blocks": [{"type": "photo", "caption": "not a caption object"}]},
        ]
        for rich in malformed:
            rich_message_to_text(rich)

        assert (
            rich_message_to_text(
                {"blocks": [{"type": "table", "cells": 3.5}, _para("still here")]}
            )
            == "still here"
        )
