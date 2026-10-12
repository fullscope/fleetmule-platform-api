"""The pure parts of ``scripts/pai_b1_compare_models.py`` (the part a human runs
against staging): seeded sampling, redacted diffing, summary arithmetic."""

from __future__ import annotations

import json

import pytest

from scripts import pai_b1_compare_models as compare


def _rows(n: int) -> list[dict[str, str]]:
    return [{"id": f"c{i}", "prompt": f"p{i}"} for i in range(n)]


class TestSample:
    def test_same_seed_gives_the_same_inputs_in_the_same_order(self):
        assert compare.sample(_rows(50), 20, 17) == compare.sample(_rows(50), 20, 17)

    def test_different_seeds_differ(self):
        assert compare.sample(_rows(50), 20, 1) != compare.sample(_rows(50), 20, 2)

    def test_asking_for_more_than_exists_returns_what_exists(self):
        assert len(compare.sample(_rows(5), 20, 17)) == 5

    def test_the_input_list_is_not_mutated(self):
        rows = _rows(10)
        compare.sample(rows, 5, 3)
        assert rows == _rows(10)


class TestLoadInputs:
    def test_reads_jsonl_and_defaults_the_id(self, tmp_path):
        path = tmp_path / "in.jsonl"
        path.write_text(
            json.dumps({"id": "a", "prompt": "x"})
            + "\n\n"
            + json.dumps({"prompt": "y"})
        )
        rows = compare.load_inputs(path)
        assert [r["id"] for r in rows] == ["a", "line-3"]

    def test_a_line_without_a_prompt_is_refused(self, tmp_path):
        path = tmp_path / "in.jsonl"
        path.write_text(json.dumps({"id": "a"}))
        with pytest.raises(SystemExit):
            compare.load_inputs(path)


class TestDiff:
    def test_identical_outputs_have_no_diff(self):
        assert compare.diff_fields({"a": 1, "b": [1]}, {"a": 1, "b": [1]}) == {}

    def test_differing_fields_are_hashed_never_shown(self):
        diff = compare.diff_fields(
            {"decision": "pass", "summary": "John Doe is fine"},
            {"decision": "flag", "summary": "John Doe is fine"},
        )
        assert list(diff) == ["decision"]
        assert "pass" not in json.dumps(diff) and "flag" not in json.dumps(diff)
        assert diff["decision"][0] != diff["decision"][1]

    def test_a_field_present_on_one_side_only_is_a_difference(self):
        assert "score" in compare.diff_fields({"a": 1}, {"a": 1, "score": 3})


def test_summary_counts_identical_differing_and_errored_inputs():
    summary = compare.summarise(
        [
            {"id": "1", "diff": {}, "answered_by": "google-gla:gemini-2.5-flash"},
            {
                "id": "2",
                "diff": {"summary": ["a", "b"]},
                "answered_by": "google-gla:gemini-2.5-flash",
            },
            {"id": "3", "error": "ModelHTTPError"},
        ]
    )
    assert summary["inputs"] == 3
    assert summary["compared"] == 2
    assert summary["identical"] == 1
    assert summary["differing"] == 1
    assert summary["errors"] == 1
    assert summary["differing_fields"] == {"summary": 1}
    assert summary["new_path_answered_by"] == {"google-gla:gemini-2.5-flash": 2}
