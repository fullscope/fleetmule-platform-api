"""Every write an agent can reach says which governed action it is.

The declaration is what the policy middleware decides a bot-authenticated
request by, so a missing one is a write the policy never sees and a wrong one
is a write governed as something else. Enumerated from the running app rather
than read off the source, because an ``agent:*`` tag can arrive at a route's
decorator or at the router it is mounted on.
"""

from __future__ import annotations

import pytest
from fastapi.routing import APIRoute

from src.api.agent_action import AGENT_ACTION_KEY, NO_SIDE_EFFECT, declared_action

_MUTATING = frozenset({"POST", "PUT", "PATCH", "DELETE"})


@pytest.fixture(scope="module")
def routes() -> list[APIRoute]:
    from src.main import app

    return [route for route in app.routes if isinstance(route, APIRoute)]


def _is_agent_write(route: APIRoute) -> bool:
    tagged = any(str(tag).startswith("agent:") for tag in route.tags or [])
    return tagged and bool(route.methods & _MUTATING)


def _declarations(routes: list[APIRoute]) -> dict[str, str | None]:
    return {
        route.operation_id: declared_action(route.openapi_extra)
        for route in routes
        if _is_agent_write(route)
    }


def test_every_agent_tagged_write_declares_an_action(routes) -> None:
    declarations = _declarations(routes)
    assert declarations, "no agent-tagged write routes found; this proves nothing"

    missing = sorted(op for op, action in declarations.items() if action is None)

    assert missing == [], (
        f"{missing} can be called by an agent and say nothing about what they do; "
        "add openapi_extra=agent_action(...) to each."
    )


def test_nothing_else_declares_one(routes) -> None:
    """A declaration on a read or an untagged route governs nothing and misleads."""
    stray = sorted(
        route.operation_id
        for route in routes
        if declared_action(route.openapi_extra) is not None
        and not _is_agent_write(route)
    )

    assert stray == []


def test_every_declared_action_is_one_core_knows(routes) -> None:
    agent_action = pytest.importorskip(
        "fleetmule_core.models.agent_action",
        reason="fleetmule-core pin predates the action vocabulary",
    )
    known = {member.value for member in agent_action.AgentActionType} | {NO_SIDE_EFFECT}

    unknown = {
        op: action
        for op, action in _declarations(routes).items()
        if action is not None and action not in known
    }

    assert unknown == {}, "a misspelled action is governed as `other`, silently"


def test_no_side_effect_is_not_an_action_core_could_mean() -> None:
    agent_action = pytest.importorskip(
        "fleetmule_core.models.agent_action",
        reason="fleetmule-core pin predates the action vocabulary",
    )

    assert NO_SIDE_EFFECT not in {m.value for m in agent_action.AgentActionType}


def test_the_declaration_reaches_the_openapi_schema() -> None:
    """What the manifest generator reads is the schema, not the route object."""
    from src.main import app

    operation = app.openapi()["paths"][
        "/api/v1/carriers/{client_id}/candidates/{candidate_id}/run-mvr"
    ]["post"]

    assert operation[AGENT_ACTION_KEY] == "order_mvr"


@pytest.mark.parametrize(
    ("operation_id", "action"),
    [
        ("run_mvr", "order_mvr"),
        ("order_tazworks_mvr", "order_mvr"),
        ("order_starpoint_mvr", "order_mvr"),
        ("run_psp", "order_psp"),
        ("query_clearinghouse_check", "run_clearinghouse"),
        ("order_quest_drug_test", "order_drug_test"),
        ("send_sms", "send_external_message"),
        ("pay_past_due_fee", "commit_payment"),
        ("terminate_driver", "terminate_driver"),
    ],
)
def test_what_bills_or_cannot_be_taken_back_is_declared_as_such(
    routes, operation_id: str, action: str
) -> None:
    """The routes the approval exists for. A slip here lets one run unattended."""
    assert _declarations(routes)[operation_id] == action


def test_scheduled_task_writes_are_automation_authoring(routes) -> None:
    """Still reachable by an agent, and always held for a person when governed."""
    declarations = {
        route.operation_id: declared_action(route.openapi_extra)
        for route in routes
        if _is_agent_write(route) and "/scheduled-tasks" in route.path
    }
    assert declarations, "no scheduled-task write routes found; this proves nothing"

    assert set(declarations.values()) == {"create_automation"}
