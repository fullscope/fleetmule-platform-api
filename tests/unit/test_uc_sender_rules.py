"""Unit tests for the inbox sender-rule parsing and matching (ENG-945)."""

from __future__ import annotations

import pytest
from fleetmule_core.models.uc_inbox_sender_rule import UcInboxSenderRule

from src.services.unifiedchat_service.sender_rules import (
    InvalidSenderPattern,
    match_sender,
    normalize_pattern,
    split_entries,
)


class TestNormalizePattern:
    @pytest.mark.parametrize(
        ("raw", "stored"),
        [
            ("Dispatch@Acme.com", "dispatch@acme.com"),
            ("*@acme.com", "*@acme.com"),
            ("@acme.com", "*@acme.com"),
            ("acme.com", "*@acme.com"),
            ("ACME.COM", "*@acme.com"),
            ("<ops@acme.com>", "ops@acme.com"),
            ('"ops@acme.com"', "ops@acme.com"),
            ("  ops+loads@mail.acme.co.uk ", "ops+loads@mail.acme.co.uk"),
        ],
    )
    def test_accepts_an_address_or_a_domain_in_any_spelling(self, raw, stored):
        assert normalize_pattern(raw) == stored

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "localhost",
            "*@localhost",
            "ops@",
            "not an email",
            "a..b@acme.com",
            "ops@-acme.com",
            "ops@acme..com",
            "ops@@acme.com",
            "x" * 300 + "@acme.com",
            ("y" * 65) + "@acme.com",
        ],
    )
    def test_refuses_what_cannot_match_anything(self, raw):
        with pytest.raises(InvalidSenderPattern):
            normalize_pattern(raw)


class TestSplitEntries:
    def test_splits_on_commas_semicolons_spaces_and_lines(self):
        text = "a@x.com, b@x.com;c@x.com\nd@x.com\r\n  e.com\t*@f.com"
        assert split_entries(text) == [
            "a@x.com",
            "b@x.com",
            "c@x.com",
            "d@x.com",
            "e.com",
            "*@f.com",
        ]

    def test_drops_exact_repeats_and_keeps_first_seen_order(self):
        assert split_entries("b@x.com a@x.com b@x.com") == ["b@x.com", "a@x.com"]

    def test_blank_text_has_no_entries(self):
        assert split_entries(" \n , ; ") == []


def _rule(pattern: str, action: str) -> UcInboxSenderRule:
    return UcInboxSenderRule(carrier_id=1, pattern=pattern, action=action)


class TestMatchSender:
    def test_a_domain_rule_covers_every_address_at_that_domain(self):
        rules = [_rule("*@acme.com", "block")]
        assert match_sender(rules, "anyone@acme.com") is rules[0]
        assert match_sender(rules, "ANYONE@ACME.COM") is rules[0]

    def test_a_domain_rule_does_not_reach_a_subdomain_or_a_lookalike(self):
        rules = [_rule("*@acme.com", "block")]
        assert match_sender(rules, "a@mail.acme.com") is None
        assert match_sender(rules, "a@notacme.com") is None
        assert match_sender(rules, "a@acme.com.evil.io") is None

    def test_an_exact_address_beats_its_domain(self):
        block, allow = _rule("*@acme.com", "block"), _rule("ops@acme.com", "allow")
        assert match_sender([block, allow], "ops@acme.com") is allow
        assert match_sender([block, allow], "other@acme.com") is block

    def test_an_exact_block_beats_a_domain_allow(self):
        allow, block = _rule("*@acme.com", "allow"), _rule("spam@acme.com", "block")
        assert match_sender([allow, block], "spam@acme.com") is block

    def test_reads_the_address_out_of_a_display_name(self):
        rules = [_rule("ops@acme.com", "block")]
        assert match_sender(rules, "Ops Team <Ops@Acme.com>") is rules[0]

    def test_a_value_with_no_address_matches_nothing(self):
        assert match_sender([_rule("*@acme.com", "block")], "undisclosed") is None
