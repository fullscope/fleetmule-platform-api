"""Contract test across the repo boundary: fm-agents writes, fm-api reads.

``build_turn_note`` (fleetmule-agents) produces the JSON blob that lands on
every ``usage_records`` row; ``analyze_turns`` (here) is the only thing that
reads it. Nothing else couples them — not a shared schema, not a type — so
a rename on the writing side would leave this pass silently analysing
nothing, every day, with no error anywhere.

So rather than hand-writing note dicts, these tests generate them with the
real builder from real pydantic-ai messages and assert the analysis finds
the signatures. If the note shape changes, this fails at the version-pin
bump, which is the moment someone can still act on it.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

pytest.importorskip("fleetmule_agents.core.turn_note")

from fleetmule_agents.core.turn_note import build_turn_note  # noqa: E402
from pydantic_ai.messages import (  # noqa: E402
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)

from src.services.prompt_evolution.signals import (  # noqa: E402
    ANALYSIS_WINDOW_DAYS,
    TurnRow,
    TurnWindow,
    analyze_turns,
)

NOW = datetime(2026, 7, 31, tzinfo=UTC)


def call(tool: str, call_id: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name=tool, tool_call_id=call_id)])


def returns(tool: str, call_id: str, content: str) -> ModelRequest:
    return ModelRequest(
        parts=[ToolReturnPart(tool_name=tool, content=content, tool_call_id=call_id)]
    )


def analyse(*notes: dict):
    rows = [
        TurnRow(user_id=i, carrier_id=1, note=note, created_at=NOW)
        for i, note in enumerate(notes)
    ]
    return analyze_turns(
        TurnWindow(rows=rows, truncated=False), window_days=ANALYSIS_WINDOW_DAYS
    )


class TestTurnNoteContract:
    def test_tool_errors_written_by_the_builder_are_read_as_signatures(self):
        note = build_turn_note(
            [
                call("get_driver", "1"),
                returns("get_driver", "1", "[ERROR:NOT_FOUND] no such driver"),
            ]
        )
        assert "errors" in note, "builder no longer emits an 'errors' key"
        assert "NOT_FOUND:get_driver" in analyse(note).tallies

    def test_call_order_survives_into_the_retry_loop_signature(self):
        """The derived signatures depend on `tools` keeping order and repeats."""
        note = build_turn_note(
            [
                call("get_driver", "1"),
                returns("get_driver", "1", "[ERROR:NOT_FOUND] no such driver"),
                call("get_driver", "2"),
                returns("get_driver", "2", "[ERROR:NOT_FOUND] no such driver"),
            ]
        )
        assert note["tools"] == ["get_driver", "get_driver"]
        assert "RETRY_LOOP:get_driver" in analyse(note).tallies

    def test_delegation_names_survive_into_the_cap_signature(self):
        messages = []
        for i in range(3):
            messages += [
                call("delegate_to_fleet", str(i)),
                returns("delegate_to_fleet", str(i), "ok"),
            ]
        note = build_turn_note(messages)
        assert "DELEGATION_CAP:fleet" in analyse(note).tallies

    def test_sub_agent_sentinels_are_read_as_signatures(self):
        note = build_turn_note(
            [
                call("delegate_to_hiring", "1"),
                returns("delegate_to_hiring", "1", "[SUB_AGENT_UNAVAILABLE:hiring]"),
            ]
        )
        assert "SUB_AGENT_UNAVAILABLE:hiring" in analyse(note).tallies

    def test_provider_outages_never_become_prompt_proposals(self):
        """An outage is a page, not a guidance gap.

        These spike across every user at once, so in the behaviour lane a
        bad afternoon at a provider would clear every threshold and hand
        the reflector the loudest signal in the window to write a rule
        about — one no prompt change can fix.
        """
        from src.services.prompt_evolution.signals import select_nominees

        notes = []
        for agent, sentinel in (
            ("hiring", "SUB_AGENT_UNAVAILABLE"),
            ("fleet", "SUB_AGENT_QUOTA"),
        ):
            for _ in range(20):
                notes.append(
                    build_turn_note(
                        [
                            call(f"delegate_to_{agent}", "1"),
                            returns(
                                f"delegate_to_{agent}", "1", f"[{sentinel}:{agent}]"
                            ),
                        ]
                    )
                )
        nominees = select_nominees(analyse(*notes))

        assert nominees.prompt_nominees == []
        assert {t.key for t in nominees.ops_notes} == {
            "SUB_AGENT_UNAVAILABLE:hiring",
            "SUB_AGENT_QUOTA:fleet",
        }

    def test_a_clean_turn_produces_no_error_signatures(self):
        note = build_turn_note(
            [call("list_vehicles", "1"), returns("list_vehicles", "1", "12 vehicles")]
        )
        report = analyse(note)
        assert report.error_turn_count == 0
        assert report.tallies == {}

    def test_the_web_error_tombstone_counts_as_a_failed_turn(self):
        """fleetmule-core writes this shape when a web chat run dies."""
        report = analyse({"conversation_id": "abc", "error": "run_failed"})
        assert report.error_turn_count == 1

    def test_surface_keys_are_ignored_rather_than_misread(self):
        note = build_turn_note(
            [
                call("get_driver", "1"),
                returns("get_driver", "1", "[ERROR:NOT_FOUND] nope"),
            ]
        )
        # Surfaces merge their own keys alongside the note.
        note |= {"telegram_chat_id": 123, "conversation_id": "abc"}
        assert "NOT_FOUND:get_driver" in analyse(note).tallies
