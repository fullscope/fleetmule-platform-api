"""Unit tests for the deterministic prompt-evolution signal analysis."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

from src.services.prompt_evolution.signals import (
    BUG_MIN_COUNT,
    BUG_MIN_USERS,
    MAX_TURN_ROWS,
    NOMINEE_MIN_COUNT,
    NOMINEE_MIN_USERS,
    SignalReport,
    SuggestionCluster,
    TurnRow,
    TurnWindow,
    analyze_turns,
    redact,
    render_nominees_report,
    select_nominees,
)

WINDOW = 7
NOW = datetime(2026, 7, 31, tzinfo=UTC)


def turn(
    user_id: int = 1,
    carrier_id: int = 10,
    tools: list[str] | None = None,
    errors: dict[str, int] | None = None,
    trace: str | None = "abc123",
    created_at: datetime | None = None,
) -> TurnRow:
    note: dict = {}
    if tools is not None:
        note["tools"] = tools
    if errors is not None:
        note["errors"] = errors
    if trace is not None:
        note["trace"] = trace
    return TurnRow(
        user_id=user_id,
        carrier_id=carrier_id,
        note=note,
        created_at=created_at or NOW,
    )


class TestAnalyzeTurns:
    def test_counts_turns_and_error_turns(self):
        rows = [
            turn(tools=["delegate_to_fleet"]),
            turn(errors={"INTERNAL:list_vehicles": 1}),
            turn(trace=None),  # bare turn note — no tools, no errors
        ]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert report.turn_count == 3
        assert report.error_turn_count == 1

    def test_error_signatures_tally_users_and_carriers(self):
        rows = [
            turn(user_id=1, carrier_id=10, errors={"INTERNAL:get_driver": 2}),
            turn(user_id=2, carrier_id=11, errors={"INTERNAL:get_driver": 1}),
        ]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        tally = report.tallies["INTERNAL:get_driver"]
        assert tally.count == 3
        assert tally.users == {1, 2}
        assert tally.carriers == {10, 11}
        assert tally.traces == ["abc123", "abc123"]

    def test_retry_loop_detected_for_non_retryable_code(self):
        rows = [
            turn(
                tools=["get_driver", "get_driver"],
                errors={"NOT_FOUND:get_driver": 2},
            )
        ]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert "RETRY_LOOP:get_driver" in report.tallies

    def test_no_retry_loop_for_retryable_codes(self):
        rows = [
            turn(
                tools=["get_driver", "get_driver"],
                errors={"VALIDATION:get_driver": 1, "RETRY:get_driver": 1},
            )
        ]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert "RETRY_LOOP:get_driver" not in report.tallies

    def test_delegation_cap_violation(self):
        rows = [
            turn(
                tools=[
                    "delegate_to_fleet",
                    "delegate_to_fleet",
                    "delegate_to_fleet",
                ]
            )
        ]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert "DELEGATION_CAP:fleet" in report.tallies

    def test_two_delegations_is_not_a_cap_violation(self):
        rows = [turn(tools=["delegate_to_fleet", "delegate_to_fleet"])]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert "DELEGATION_CAP:fleet" not in report.tallies

    def test_linear_recipe_is_not_a_bounce(self):
        """A→B is the shape of the prompt's own cross-domain recipes."""
        rows = [turn(tools=["delegate_to_driver_ops", "delegate_to_docs_esign"])]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert not any(k.startswith("BOUNCE:") for k in report.tallies)

    def test_return_trip_is_a_bounce(self):
        rows = [
            turn(
                tools=[
                    "delegate_to_driver_ops",
                    "delegate_to_hiring",
                    "delegate_to_driver_ops",
                ]
            )
        ]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert "BOUNCE:driver_ops->hiring" in report.tallies

    def test_malformed_metadata_is_ignored(self):
        rows = [
            TurnRow(
                user_id=1,
                carrier_id=10,
                note={"tools": "not-a-list", "errors": ["not-a-dict"]},
                created_at=NOW,
            ),
            TurnRow(
                user_id=2,
                carrier_id=10,
                note={"errors": {"INTERNAL:x": "not-an-int"}, "tools": [None, 7]},
                created_at=NOW,
            ),
        ]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert report.tallies == {}

    def test_daily_rates(self):
        rows = [turn(errors={"INTERNAL:x": 14})]
        report = analyze_turns(
            TurnWindow(rows=rows, truncated=False), window_days=WINDOW
        )
        assert report.daily_rates()["INTERNAL:x"] == 2.0
        assert report.truncated is False
        assert report.requested_window_days == WINDOW


class TestTruncatedWindow:
    """A capped fetch must be rated against the span it actually covers."""

    def _capped_window(
        self, span_days: float, *, row_count: int = MAX_TURN_ROWS
    ) -> TurnWindow:
        # Newest first, as load_turn_rows returns them.
        rows = [turn(errors={"INTERNAL:x": 1}) for _ in range(row_count)]
        rows[-1] = turn(
            errors={"INTERNAL:x": 1},
            created_at=NOW - timedelta(days=span_days),
        )
        return TurnWindow(rows=rows, truncated=True)

    def test_full_fetch_uses_requested_window(self):
        report = analyze_turns(
            TurnWindow(rows=[turn(errors={"INTERNAL:x": 7})], truncated=False),
            window_days=WINDOW,
        )
        assert report.window_days == float(WINDOW)
        assert report.daily_rates()["INTERNAL:x"] == 1.0

    def test_capped_fetch_rates_against_observed_span(self):
        report = analyze_turns(self._capped_window(2.0), window_days=WINDOW)
        assert report.truncated is True
        assert report.window_days == 2.0
        # Dividing by the requested 7 days would have halved this rate.
        assert report.daily_rates()["INTERNAL:x"] == round(MAX_TURN_ROWS / 2.0, 3)

    def test_degenerate_span_is_floored(self):
        """All rows in the same instant must not divide by zero."""
        report = analyze_turns(self._capped_window(0.0), window_days=WINDOW)
        assert report.window_days == 0.25

    def test_truncation_is_disclosed_in_the_report(self):
        report = analyze_turns(self._capped_window(2.0), window_days=WINDOW)
        text = render_nominees_report(report, select_nominees(report))
        assert "Row cap reached" in text

    def test_truncation_survives_rows_dropped_after_the_cap(self):
        """Rows with a NULL note are filtered *after* the SQL LIMIT applies.

        The fetch is then shorter than the cap while still covering less
        time than requested, so truncation cannot be inferred from row
        count — it has to be carried from the fetch, or every rate computed
        from this window is silently deflated.
        """
        window = self._capped_window(2.0, row_count=MAX_TURN_ROWS - 1)
        assert len(window.rows) < MAX_TURN_ROWS  # would have looked complete
        report = analyze_turns(window, window_days=WINDOW)
        assert report.truncated is True
        assert report.window_days == 2.0

    def test_empty_truncated_window_does_not_explode(self):
        """Every row dropped: no span to measure, so fall back cleanly."""
        report = analyze_turns(TurnWindow(rows=[], truncated=True), window_days=WINDOW)
        assert report.window_days == float(WINDOW)
        assert report.daily_rates() == {}


class TestSelectNominees:
    def _report_with(self, key: str, count: int, users: int) -> SignalReport:
        report = SignalReport(window_days=WINDOW, requested_window_days=WINDOW)
        tally = report.tally(key)
        for i in range(users):
            tally.hit(n=1, user_id=i, carrier_id=1, trace=None)
        tally.count = count
        return report

    def test_internal_over_threshold_is_bug_candidate(self):
        report = self._report_with("INTERNAL:get_x", BUG_MIN_COUNT, BUG_MIN_USERS)
        nominees = select_nominees(report)
        assert [t.key for t in nominees.bug_candidates] == ["INTERNAL:get_x"]
        assert nominees.prompt_nominees == []

    def test_internal_under_user_threshold_is_dropped(self):
        report = self._report_with(
            "INTERNAL:get_x", BUG_MIN_COUNT * 2, BUG_MIN_USERS - 1
        )
        assert select_nominees(report).bug_candidates == []

    def test_behaviour_signature_is_prompt_nominee(self):
        report = self._report_with(
            "RETRY_LOOP:get_x", NOMINEE_MIN_COUNT, NOMINEE_MIN_USERS
        )
        nominees = select_nominees(report)
        assert [t.key for t in nominees.prompt_nominees] == ["RETRY_LOOP:get_x"]

    def test_ops_codes_never_become_prompt_nominees(self):
        report = self._report_with("RATE_LIMITED:send_x", 100, 20)
        nominees = select_nominees(report)
        assert nominees.prompt_nominees == []
        assert [t.key for t in nominees.ops_notes] == ["RATE_LIMITED:send_x"]

    def test_suggestions_need_multiple_users(self):
        report = SignalReport(window_days=WINDOW, requested_window_days=WINDOW)
        solo = SuggestionCluster(key="SUGGESTION:a", representative="a", count=9)
        solo.users = {1}
        duo = SuggestionCluster(key="SUGGESTION:b", representative="b", count=2)
        duo.users = {1, 2}
        report.suggestions = [solo, duo]
        nominees = select_nominees(report)
        assert [c.key for c in nominees.suggestions] == ["SUGGESTION:b"]


class TestEvidenceVocabulary:
    """The report and the rate map must name the same signals.

    ``daily_rates`` is the entire vocabulary a bullet may cite: a key absent
    from it yields a null baseline, and a bullet with no baseline can never
    be graded or nominated for review. The report is the only place a key
    can be copied from, so a signal shown there without its key can only be
    cited by inventing one — which is the same thing as not citing at all.
    """

    def _report(self) -> SignalReport:
        report = SignalReport(window_days=WINDOW, requested_window_days=WINDOW)
        for user_id in (1, 2, 3):
            report.tally("RETRY_LOOP:get_x").hit(
                n=4, user_id=user_id, carrier_id=1, trace=None
            )
        cluster = SuggestionCluster(
            key="SUGGESTION:carrier-confirm",
            representative="Confirm the carrier before writing.",
            count=14,
        )
        cluster.users = {1, 2}
        report.suggestions = [cluster]
        return report

    def test_suggestion_clusters_are_gradeable(self):
        """Without a rate, every suggestion-backed bullet is unmeasurable."""
        assert self._report().daily_rates()["SUGGESTION:carrier-confirm"] == 2.0

    def test_suggestions_are_rated_against_the_requested_window(self):
        """Their query carries no row cap, so truncation cannot shorten it."""
        report = self._report()
        report.window_days = 2.0
        report.truncated = True
        assert report.daily_rates()["SUGGESTION:carrier-confirm"] == 2.0

    def test_every_key_the_report_shows_has_a_rate(self):
        report = self._report()
        text = render_nominees_report(report, select_nominees(report))
        shown = set(re.findall(r"^- (\S+): \d+x", text, flags=re.MULTILINE))

        assert "SUGGESTION:carrier-confirm" in shown, "suggestions must show a key"
        assert shown <= set(report.daily_rates())


class TestRedact:
    def test_emails_phones_and_ids_are_stripped(self):
        text = "call John at +1 (555) 123-4567 or john@x.com re driver 123456"
        cleaned = redact(text)
        assert "555" not in cleaned
        assert "john@x.com" not in cleaned
        assert "123456" not in cleaned

    def test_short_numbers_survive(self):
        assert redact("retry limit is 2 of 3") == "retry limit is 2 of 3"


class TestRenderReport:
    def test_report_carries_only_redacted_material(self):
        report = SignalReport(window_days=WINDOW, requested_window_days=WINDOW)
        for user_id in (1, 2, 3):
            report.tally("RETRY_LOOP:get_x").hit(
                n=4, user_id=user_id, carrier_id=1, trace="t1"
            )
        cluster = SuggestionCluster(
            key="SUGGESTION:k", representative="prefer [email] lookups", count=3
        )
        cluster.users = {1, 2}
        report.suggestions = [cluster]
        report.correction_turns = 4
        report.memory_clusters = ["(3 users, 5x) trucks are called units"]

        text = render_nominees_report(report, select_nominees(report))
        assert "RETRY_LOOP:get_x" in text
        assert "prefer [email] lookups" in text
        assert "4 turns" in text
        assert "trucks are called units" in text
