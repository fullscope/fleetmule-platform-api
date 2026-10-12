"""An agent may not send the fields a route says are server-owned (CA-02).

The manifest stops *offering* those fields; ``AgentInputMiddleware`` is the half
that holds when a model sends one anyway, because it holds an old schema, made
the field up, or was told to. Only a call carrying the bot key is refused: the
web app, which authenticates with a person's bearer token, sends what it always
did.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, SecretStr

from src.api.agent_action import agent_action, declared_server_owned
from src.middleware import agent_input
from src.middleware.agent_input import AgentInputMiddleware, refused_fields

BOT_KEY = "test-bot-api-key-32-bytes-minimum-x"
BOT = {"X-Bot-Api-Key": BOT_KEY, "X-Fleetmule-User-Id": "1"}

OWNED = {
    "contract_status": {"reason": "Follows the e-sign contract."},
    "status": {"values": ["terminated", "archived"], "reason": "Use terminate_driver."},
}


# ---------------------------------------------------------------------------
# The check itself
# ---------------------------------------------------------------------------


class TestRefusedFields:
    def test_a_forbidden_field_is_refused_with_its_reason(self):
        (error,) = refused_fields({"contract_status": "signed"}, OWNED)

        assert error["type"] == "agent_input_not_allowed"
        assert error["loc"] == ["body", "contract_status"]
        assert error["input"] == "signed"
        assert error["msg"] == (
            "contract_status cannot be set by an agent: Follows the e-sign contract."
        )

    def test_a_null_is_a_write_too(self):
        """``null`` on a PATCH clears the column, so presence is what counts."""
        assert refused_fields({"contract_status": None}, OWNED)

    def test_an_allowed_value_of_a_restricted_field_passes(self):
        assert refused_fields({"status": "active"}, OWNED) == []

    @pytest.mark.parametrize("value", ["terminated", "TERMINATED", "Archived"])
    def test_a_forbidden_value_is_refused_in_any_case(self, value):
        (error,) = refused_fields({"status": value}, OWNED)

        assert error["loc"] == ["body", "status"]
        assert f"cannot be set to {value!r}" in error["msg"]
        assert "Use terminate_driver." in error["msg"]

    def test_a_restricted_field_holding_a_non_string_is_left_to_validation(self):
        assert refused_fields({"status": 3}, OWNED) == []

    def test_every_forbidden_field_present_is_reported(self):
        errors = refused_fields({"contract_status": "x", "status": "archived"}, OWNED)

        assert {e["loc"][1] for e in errors} == {"contract_status", "status"}

    def test_fields_the_route_does_not_forbid_are_ignored(self):
        assert refused_fields({"first_name": "Ana", "notes": "x"}, OWNED) == []

    @pytest.mark.parametrize("body", [None, [], "text", 3, [{"status": "archived"}]])
    def test_a_body_that_is_not_an_object_is_left_to_validation(self, body):
        assert refused_fields(body, OWNED) == []


# ---------------------------------------------------------------------------
# The middleware, on a small app
# ---------------------------------------------------------------------------


class _Person(BaseModel):
    first_name: str | None = None
    contract_status: str | None = None
    status: str | None = None


@pytest.fixture
def bot_key(monkeypatch):
    monkeypatch.setattr(
        agent_input,
        "get_settings",
        lambda: SimpleNamespace(BOT_API_KEY=SecretStr(BOT_KEY)),
    )


@pytest.fixture
def seen() -> list[Any]:
    return []


@pytest.fixture
def mini(seen, bot_key) -> FastAPI:
    app = FastAPI()
    app.add_middleware(AgentInputMiddleware)

    @app.patch(
        "/people/{person_id}",
        openapi_extra=agent_action("update_driver", server_owned=OWNED),
    )
    async def update_person(person_id: int, body: _Person) -> dict[str, Any]:
        seen.append(body.model_dump(exclude_unset=True))
        return {"ok": True, "got": body.model_dump(exclude_unset=True)}

    @app.patch("/other/{other_id}", openapi_extra=agent_action("update_driver"))
    async def update_other(other_id: int, body: _Person) -> dict[str, Any]:
        seen.append(body.model_dump(exclude_unset=True))
        return {"ok": True}

    @app.get("/people/{person_id}")
    async def get_person(person_id: int) -> dict[str, Any]:
        return {"id": person_id}

    return app


@pytest.fixture
async def http(mini):
    async with AsyncClient(transport=ASGITransport(app=mini), base_url="http://t") as c:
        yield c


class TestAnAgentCall:
    async def test_a_forbidden_field_is_a_422_that_names_it(self, http, seen):
        response = await http.patch(
            "/people/1", json={"contract_status": "signed"}, headers=BOT
        )

        assert response.status_code == 422
        (error,) = response.json()["detail"]
        assert error["loc"] == ["body", "contract_status"]
        assert "cannot be set by an agent" in error["msg"]
        assert seen == [], "the route must not have run"

    async def test_a_forbidden_value_is_a_422(self, http, seen):
        response = await http.patch(
            "/people/1", json={"status": "terminated"}, headers=BOT
        )

        assert response.status_code == 422
        assert "Use terminate_driver." in response.json()["detail"][0]["msg"]
        assert seen == []

    async def test_an_allowed_call_reaches_the_route_with_its_body_intact(
        self, http, seen
    ):
        body = {"first_name": "Ana", "status": "active"}

        response = await http.patch("/people/1", json=body, headers=BOT)

        assert response.status_code == 200
        assert seen == [body]

    async def test_a_route_that_forbids_nothing_is_untouched(self, http, seen):
        response = await http.patch(
            "/other/1", json={"contract_status": "signed"}, headers=BOT
        )

        assert response.status_code == 200
        assert seen == [{"contract_status": "signed"}]

    async def test_a_read_is_untouched(self, http):
        assert (await http.get("/people/4", headers=BOT)).json() == {"id": 4}

    async def test_a_malformed_body_is_left_to_the_routes_own_validation(
        self, http, seen
    ):
        response = await http.patch(
            "/people/1",
            content=b'{"contract_status": ',
            headers={**BOT, "content-type": "application/json"},
        )

        assert response.status_code == 422
        assert response.json()["detail"][0]["type"] != "agent_input_not_allowed"
        assert seen == []

    async def test_a_body_that_is_not_json_is_not_read(self, http, seen):
        response = await http.patch(
            "/people/1",
            content=b"contract_status=signed",
            headers={**BOT, "content-type": "application/x-www-form-urlencoded"},
        )

        assert response.status_code == 422
        assert response.json()["detail"][0]["type"] != "agent_input_not_allowed"


class TestAPersonUsingTheWebApp:
    async def test_the_same_body_goes_through_without_the_bot_key(self, http, seen):
        response = await http.patch(
            "/people/1",
            json={"contract_status": "signed", "status": "terminated"},
            headers={"Authorization": "Bearer whatever"},
        )

        assert response.status_code == 200
        assert seen == [{"contract_status": "signed", "status": "terminated"}]

    async def test_a_wrong_bot_key_is_not_this_middlewares_to_judge(self, http, seen):
        """The authentication that refuses it today still does; this adds nothing."""
        response = await http.patch(
            "/people/1",
            json={"contract_status": "signed"},
            headers={**BOT, "X-Bot-Api-Key": "not-the-key"},
        )

        assert response.status_code == 200
        assert seen == [{"contract_status": "signed"}]


# ---------------------------------------------------------------------------
# The real app: every declaration is enforced, and the sweep proves it
# ---------------------------------------------------------------------------

#: The routes CA-02 declared fields for. A route dropping out of this set is a
#: field an agent can send again, so the sweep below asserts it by name too.
EXPECTED_DECLARATIONS = {
    "create_candidate",
    "update_candidate",
    "create_driver",
    "update_driver",
    "update_candidate_application",
    "send_application",
    "send_consents",
    "update_document",
}


def _declaring_routes() -> dict[str, APIRoute]:
    from src.main import app

    return {
        r.operation_id: r
        for r in app.routes
        if isinstance(r, APIRoute) and declared_server_owned(r.openapi_extra)
    }


def _concrete(route: APIRoute) -> str:
    path = route.path
    for name in route.param_convertors:
        path = path.replace("{" + name + "}", "1")
    return path


class TestEveryDeclarationOnTheRealAppIsEnforced:
    def test_the_declared_routes_are_the_ones_we_expect(self):
        assert set(_declaring_routes()) >= EXPECTED_DECLARATIONS

    @pytest.fixture
    def real_app_key(self, monkeypatch):
        monkeypatch.setattr(
            agent_input,
            "get_settings",
            lambda: SimpleNamespace(BOT_API_KEY=SecretStr(BOT_KEY)),
        )

    @pytest.mark.parametrize("operation_id", sorted(EXPECTED_DECLARATIONS))
    async def test_each_forbidden_field_is_refused_before_the_route_runs(
        self, operation_id, real_app_key
    ):
        from src.main import app

        route = _declaring_routes()[operation_id]
        owned = declared_server_owned(route.openapi_extra)
        method = sorted(route.methods)[0]

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://t"
        ) as http:
            for field, spec in owned.items():
                value = spec["values"][0] if spec.get("values") else True
                response = await http.request(
                    method,
                    _concrete(route),
                    content=json.dumps({field: value}),
                    headers={**BOT, "content-type": "application/json"},
                )

                assert response.status_code == 422, (operation_id, field)
                (error,) = response.json()["detail"]
                assert error["type"] == "agent_input_not_allowed", (operation_id, field)
                assert error["loc"] == ["body", field]
                assert spec["reason"] in error["msg"]

    def test_the_middleware_is_installed_on_the_app(self):
        from src.main import app

        assert AgentInputMiddleware in {m.cls for m in app.user_middleware}
