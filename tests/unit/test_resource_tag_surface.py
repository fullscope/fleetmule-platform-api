"""Where tags appear on the API, at whichever fleetmule-core is installed (ENG-818).

Runs at both sides of the pin bump. With the core release the lists take
``tag`` and the eight tag routes are mounted; without it neither exists, so the
committed agent tool manifest offers nothing the service cannot run. Either
way no tag route carries an ``agent:*`` tag: tags are the carrier's, and
nothing tells a model what they mean.
"""

from __future__ import annotations

import pytest

from src.api.v1.resource_tag_params import TAG_FILTER_DESCRIPTION, TAGS_IN_CORE

TAG_ROUTES: dict[str, tuple[str, str]] = {
    "set_driver_tags": (
        "post",
        "/api/v1/carriers/{client_id}/drivers/{driver_id}/tags",
    ),
    "remove_driver_tags": (
        "delete",
        "/api/v1/carriers/{client_id}/drivers/{driver_id}/tags",
    ),
    "set_candidate_tags": (
        "post",
        "/api/v1/carriers/{client_id}/candidates/{candidate_id}/tags",
    ),
    "remove_candidate_tags": (
        "delete",
        "/api/v1/carriers/{client_id}/candidates/{candidate_id}/tags",
    ),
    "set_vehicle_tags": (
        "post",
        "/api/v1/carriers/{client_id}/vehicles/{vehicle_id}/tags",
    ),
    "remove_vehicle_tags": (
        "delete",
        "/api/v1/carriers/{client_id}/vehicles/{vehicle_id}/tags",
    ),
    "list_driver_tag_keys": ("get", "/api/v1/carriers/{client_id}/tags/drivers"),
    "list_vehicle_tag_keys": ("get", "/api/v1/carriers/{client_id}/tags/vehicles"),
}
FILTERED_LISTS = ("list_drivers", "list_candidates", "list_vehicles")


@pytest.fixture(scope="module")
def operations(test_settings):  # noqa: ARG001 — ensures test env is set
    from src.main import app  # noqa: PLC0415

    found: dict[str, dict] = {}
    for path, methods in app.openapi()["paths"].items():
        for method, op in methods.items():
            if isinstance(op, dict) and "operationId" in op:
                found[op["operationId"]] = {**op, "_method": method, "_path": path}
    return found


def test_the_tag_routes_exist_exactly_when_core_has_tags(operations):
    present = {op_id for op_id in TAG_ROUTES if op_id in operations}
    assert present == (set(TAG_ROUTES) if TAGS_IN_CORE else set())
    for op_id in present:
        op = operations[op_id]
        assert (op["_method"], op["_path"]) == TAG_ROUTES[op_id]


def test_no_tag_route_is_on_the_agent_surface(operations):
    for op_id in TAG_ROUTES:
        if op_id in operations:
            tags = operations[op_id].get("tags", [])
            assert not [t for t in tags if t.startswith("agent:")], op_id


@pytest.mark.parametrize("op_id", FILTERED_LISTS)
def test_the_lists_take_tag_exactly_when_core_has_tags(operations, op_id):
    op = operations[op_id]
    params = {p["name"]: p for p in op.get("parameters", [])}
    assert ("tag" in params) == TAGS_IN_CORE
    if TAGS_IN_CORE:
        assert params["tag"]["in"] == "query"
        assert params["tag"]["schema"]["anyOf"][0]["type"] == "array"
        # No brief overrides it, so this is what the model reads.
        assert "tag" not in op.get("x-agent-params", {})
        assert params["tag"]["description"] == TAG_FILTER_DESCRIPTION
