"""Tests for src/utils/search_terms.py."""

import pytest

from src.utils.search_terms import MAX_SEARCH_TERMS, match_all_terms, search_terms


class TestSearchTerms:
    @pytest.mark.parametrize(
        ("search", "expected"),
        [
            ("test[", ["test"]),
            ("[test]", ["test"]),
            ("test, form", ["test", "form"]),
            ("  Donald   Harris ", ["Donald", "Harris"]),
            ("donald.harris.ssc.24@example.com", ["donald.harris.ssc.24@example.com"]),
            ("Taxpayer W-9", ["Taxpayer", "W-9"]),
            ("O'Brien", ["O'Brien"]),
            ("AT&T", ["AT&T"]),
            ("unit_1", ["unit_1"]),
            ("trailing.", ["trailing"]),
            ("José", ["José"]),
        ],
    )
    def test_search_terms_splits_on_stray_punctuation(self, search, expected):
        assert search_terms(search) == expected

    @pytest.mark.parametrize("search", [None, "", "   ", "[", "[ ] ( )", "%"])
    def test_search_terms_without_words_is_empty(self, search):
        assert search_terms(search) == []

    def test_search_terms_drops_case_insensitive_repeats(self):
        assert search_terms("Test test TEST form") == ["Test", "form"]

    def test_search_terms_caps_the_count(self):
        query = " ".join(f"t{i}" for i in range(MAX_SEARCH_TERMS + 5))
        assert len(search_terms(query)) == MAX_SEARCH_TERMS


class TestMatchAllTerms:
    def test_match_all_terms_without_terms_is_none(self):
        from fleetmule_core.models.esign import EsignPackage

        assert match_all_terms("[", [EsignPackage.name]) is None

    def test_match_all_terms_escapes_like_wildcards(self):
        from fleetmule_core.models.esign import EsignPackage

        clause = match_all_terms("unit_1", [EsignPackage.name])
        params = clause.compile().params
        assert r"%unit\_1%" in params.values()
