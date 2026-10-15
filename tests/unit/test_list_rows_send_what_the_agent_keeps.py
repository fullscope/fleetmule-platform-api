"""Every field the assistant keeps from a list row is a field the row sends.

fleetmule-agents projects each list response down to the fields its roster
keeps, then drops nulls, so the model cannot tell a field the row never sends
from one that is empty — and it acts on the difference. Asked to keep every
driver's middle name, it set each one to null from a driver list that sent
none (ENG-895). Enumerated from the running app's paged routes against the
pinned package's ``PROJECTIONS``, so a release that starts keeping a field
fails here until the route sends it.
"""

from __future__ import annotations

from typing import get_args

import pytest
from fastapi.routing import APIRoute
from fleetmule_agents.rest.shaping import PROJECTIONS

# Fields a row sends once the fleetmule-core release carrying them is pinned.
# The schema is core's, so nothing in this repo can add them sooner.
_AWAITING_CORE_RELEASE: dict[str, frozenset[str]] = {
    "list_candidates": frozenset({"middle_name"}),
}


@pytest.fixture(scope="module")
def paged_rows() -> dict[str, type]:
    """The row model of every paged route the assistant projects."""
    from src.main import app

    rows: dict[str, type] = {}
    for route in app.routes:
        if not isinstance(route, APIRoute) or route.operation_id not in PROJECTIONS:
            continue
        items = getattr(route.response_model, "model_fields", {}).get("items")
        if items is None:
            continue
        (row,) = get_args(items.annotation)
        rows[route.operation_id] = row
    return rows


def _sent(row: type) -> set[str]:
    return set(row.model_fields) | set(row.model_computed_fields)


class TestListRowsSendWhatTheAgentKeeps:
    def test_paged_routes_include_the_people_lists(self, paged_rows):
        assert {"list_drivers", "list_candidates"} <= set(paged_rows)

    def test_every_projected_field_is_sent(self, paged_rows):
        gaps = {
            operation_id: sorted(
                PROJECTIONS[operation_id]
                - _sent(row)
                - _AWAITING_CORE_RELEASE.get(operation_id, frozenset())
            )
            for operation_id, row in paged_rows.items()
        }

        assert {op: fields for op, fields in gaps.items() if fields} == {}, (
            "the assistant keeps these fields but the route never sends them, "
            "so it reads every row as having none; add them to the row schema"
        )

    def test_awaiting_core_entries_are_still_missing(self, paged_rows):
        for operation_id, fields in _AWAITING_CORE_RELEASE.items():
            shipped = sorted(fields & _sent(paged_rows[operation_id]))

            assert shipped == [], (
                f"{operation_id} now sends {shipped}; remove them from "
                "_AWAITING_CORE_RELEASE"
            )
