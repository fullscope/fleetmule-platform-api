"""Every paid screening order tells the agent about the licence refusal.

ENG-952: the MVR and PSP order routes refuse with 409 ``license_mismatch``
when the record's licence number contradicts the CDL on file, and take
``confirm_license_number`` to order anyway. A model only learns either from
the committed agent tool manifest, which keeps the docstring's first paragraph
cut at 400 characters — so this reads the shipped entries back rather than
the source.
"""

from __future__ import annotations

import json
from pathlib import Path

_MANIFEST = (
    Path(__file__).resolve().parents[2] / "artifacts" / "agent_tool_manifest.json"
)

#: The governed action types of a paid, licence-keyed screening order. Read
#: off each entry rather than listing routes, so an order route added later
#: is held to the same rule.
_ORDER_ACTIONS = {"order_mvr", "order_psp"}


def _entries() -> dict[str, dict]:
    tools = json.loads(_MANIFEST.read_text(encoding="utf-8"))["tools"]
    entries = {
        t["operation_id"]: t for t in tools if t.get("action_type") in _ORDER_ACTIONS
    }
    assert entries, "no paid screening order route found in the manifest"
    return entries


def test_the_known_order_routes_are_among_them() -> None:
    assert {
        "run_mvr",
        "order_tazworks_mvr",
        "order_starpoint_mvr",
        "order_accusource_mvr",
        "run_psp",
    } <= set(_entries())


def test_every_order_route_offers_the_confirmation_flag() -> None:
    for op, entry in _entries().items():
        param = entry["parameters_json_schema"]["properties"].get(
            "confirm_license_number"
        )
        assert param is not None, op
        assert param["type"] == "boolean" and param["default"] is False, op
        assert param["x-param-in"] == "query", op


def test_the_refusal_and_the_rule_survive_the_summary_cut() -> None:
    for op, entry in _entries().items():
        summary = entry["summary"]
        assert "409" in summary and "license_mismatch" in summary, op
        # The instruction, not just the code: ask before confirming.
        assert "confirm_license_number=true" in summary, op
        assert summary.endswith("confirm that number is right."), op
