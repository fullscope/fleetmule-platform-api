"""What the API answers when a request cannot be served (ENG-1045).

Runs against the real ``app`` so the middleware stack and handler wiring are the
ones production has; the routes that raise are added for the test and removed
after.
"""

from __future__ import annotations

import asyncpg
import asyncpg.exceptions as pg
import pytest
from asyncpg.exceptions._base import DataError as AsyncpgArgumentError
from fastapi import Depends
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient
from sqlalchemy.dialects.postgresql.asyncpg import AsyncAdapt_asyncpg_dbapi
from sqlalchemy.exc import DBAPIError
from structlog.testing import capture_logs

from src.api.errors import (
    MAX_RECORD_ID,
    _int_path_params,
    database_error_handler,
    unhandled_exception_handler,
)
from src.main import app

SECRET = "pw=hunter2 SELECT * FROM drivers"


async def _owner_scope(owner_id: int) -> int:
    return owner_id


async def _item(item_id: int, owner_id: int = Depends(_owner_scope)) -> dict:
    # ``owner_id`` is declared only by the dependency, and is not a name the
    # permission gate reads, so only the dependency walk can find it.
    return {"item_id": item_id, "owner_id": owner_id}


async def _named(name: str) -> dict:
    return {"name": name}


_DBAPI = AsyncAdapt_asyncpg_dbapi(asyncpg)


def _as_sqlalchemy_raises(driver_error: Exception) -> DBAPIError:
    """*driver_error* as SQLAlchemy's asyncpg adapter hands it to a route.

    The adapter translates by the driver error's class (its
    ``_handle_exception``), then SQLAlchemy wraps the result by DBAPI class.
    Built here the same two steps, so the test sees production's shape.
    """
    mapping = _DBAPI._asyncpg_error_translate
    cls = next(mapping[c] for c in type(driver_error).__mro__ if c in mapping)
    translated = cls(f"{type(driver_error)}: {driver_error}")
    translated.pgcode = translated.sqlstate = getattr(driver_error, "sqlstate", None)
    translated.__cause__ = driver_error
    return DBAPIError.instance(
        "SELECT 1 WHERE x = %(p)s", {"p": SECRET}, translated, _DBAPI.Error
    )


_DRIVER_ERRORS = {
    "nul-byte": pg.CharacterNotInRepertoireError(SECRET),
    "out-of-range": pg.NumericValueOutOfRangeError(SECRET),
    "malformed": pg.InvalidTextRepresentationError(SECRET),
    "argument": AsyncpgArgumentError(SECRET),
    "unique": pg.UniqueViolationError(SECRET),
}


async def _db_error(kind: str) -> None:
    raise _as_sqlalchemy_raises(_DRIVER_ERRORS[kind])


async def _boom() -> None:
    raise RuntimeError(SECRET)


_TEST_ROUTES = [
    ("/__eng1045__/owners/{owner_id}/items/{item_id}", _item),
    ("/__eng1045__/named/{name}", _named),
    ("/__eng1045__/db-error/{kind}", _db_error),
    ("/__eng1045__/boom", _boom),
    # A credential-bearing path, to check what the handler logs.
    ("/api/v1/public/binder/{token}/__eng1045__", _boom),
]


@pytest.fixture
async def raw_client():
    """A client that receives the 500 response rather than the re-raised error."""
    added = []
    for path, endpoint in _TEST_ROUTES:
        app.router.add_api_route(path, endpoint, methods=["GET"])
        added.append(app.router.routes[-1])
    # A route added after the router is built still has to sit ahead of any
    # catch-all, so move the new ones to the front.
    for route in added:
        app.router.routes.remove(route)
    app.router.routes[0:0] = added
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as ac:
            yield ac
    finally:
        for route in added:
            app.router.routes.remove(route)


class TestPathIdBound:
    async def test_id_past_int4_is_422_before_dependencies(self, raw_client):
        resp = await raw_client.get(f"/__eng1045__/owners/1/items/{MAX_RECORD_ID + 1}")
        assert resp.status_code == 422
        [error] = resp.json()["detail"]
        assert error["loc"] == ["path", "item_id"]
        assert error["type"] == "less_than_equal"

    async def test_id_in_a_dependency_is_bounded_too(self, raw_client):
        resp = await raw_client.get(f"/__eng1045__/owners/{10**11}/items/1")
        assert resp.status_code == 422

    async def test_negative_id_past_int4_is_422(self, raw_client):
        resp = await raw_client.get(f"/__eng1045__/owners/1/items/-{10**11}")
        assert resp.status_code == 422

    async def test_largest_int4_passes(self, raw_client):
        resp = await raw_client.get(f"/__eng1045__/owners/{MAX_RECORD_ID}/items/1")
        assert resp.status_code == 200
        assert resp.json() == {"item_id": 1, "owner_id": MAX_RECORD_ID}

    async def test_non_integer_still_gets_validation_422(self, raw_client):
        resp = await raw_client.get("/__eng1045__/owners/1/items/abc")
        assert resp.status_code == 422

    async def test_string_path_param_is_left_alone(self, raw_client):
        resp = await raw_client.get(f"/__eng1045__/named/{10**11}")
        assert resp.status_code == 200

    async def test_real_route_rejects_huge_id_without_auth_lookup(self, raw_client):
        # Unauthenticated: the bound answers before the auth dependency would 401.
        resp = await raw_client.get(f"/api/v1/carriers/{10**11}")
        assert resp.status_code == 422

    async def test_carrier_id_read_only_by_the_gate_is_bounded(self, raw_client):
        # The handler declares no ``client_id``; ``require_carrier_permission``
        # parses it from the path and would look the carrier up by it.
        resp = await raw_client.get(f"/api/v1/carriers/{10**11}/dvir/templates")
        assert resp.status_code == 422

    def test_every_carrier_scoped_route_is_covered(self):
        carrier_routes = [
            r for r in app.routes if isinstance(r, APIRoute) and "{client_id}" in r.path
        ]
        # The carrier-scoped surface is hundreds of routes; a walk that found
        # none would pass the tests above on stub routes alone.
        assert len(carrier_routes) > 300
        uncovered = [
            r.path for r in carrier_routes if "client_id" not in _int_path_params(r)
        ]
        assert uncovered == []


class TestDatabaseError:
    def test_wired_on_the_app(self):
        assert app.exception_handlers[DBAPIError] is database_error_handler

    def test_asyncpg_never_raises_sqlalchemy_data_error(self):
        # Why the handler classifies by SQLSTATE: a NUL byte reaches the route
        # as a plain DBAPIError.
        err = _as_sqlalchemy_raises(_DRIVER_ERRORS["nul-byte"])
        assert type(err) is DBAPIError
        assert err.orig.sqlstate == "22021"

    @pytest.mark.parametrize(
        "kind", ["nul-byte", "out-of-range", "malformed", "argument"]
    )
    async def test_refused_value_is_400_without_the_statement(self, raw_client, kind):
        with capture_logs() as logs:
            resp = await raw_client.get(f"/__eng1045__/db-error/{kind}")
        assert resp.status_code == 400
        assert resp.json() == {"detail": "A value in the request is not valid."}
        assert "hunter2" not in resp.text
        (entry,) = [e for e in logs if e["event"] == "request_rejected_by_database"]
        assert entry["log_level"] == "warning"
        assert entry["path"] == f"/__eng1045__/db-error/{kind}"

    async def test_other_database_error_is_a_logged_500(self, raw_client):
        with capture_logs() as logs:
            resp = await raw_client.get("/__eng1045__/db-error/unique")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal server error"
        assert "hunter2" not in resp.text
        (entry,) = [e for e in logs if e["event"] == "unhandled_exception"]
        assert isinstance(entry["exc_info"], DBAPIError)


class TestUnhandledException:
    def test_wired_on_the_app(self):
        assert app.exception_handlers[Exception] is unhandled_exception_handler

    async def test_generic_body_with_request_id(self, raw_client):
        with capture_logs() as logs:
            resp = await raw_client.get(
                "/__eng1045__/boom", headers={"X-Request-ID": "req-eng1045"}
            )
        assert resp.status_code == 500
        assert resp.json() == {
            "detail": "Internal server error",
            "request_id": "req-eng1045",
        }
        assert "hunter2" not in resp.text
        (entry,) = [e for e in logs if e["event"] == "unhandled_exception"]
        assert entry["log_level"] == "error"
        assert isinstance(entry["exc_info"], RuntimeError)
        assert entry["error_type"] == "RuntimeError"

    async def test_logged_path_is_redacted(self, raw_client):
        with capture_logs() as logs:
            resp = await raw_client.get(
                "/api/v1/public/binder/tok-secret-123/__eng1045__"
            )
        assert resp.status_code == 500
        (entry,) = [e for e in logs if e["event"] == "unhandled_exception"]
        assert entry["path"] == "/api/v1/public/binder/<redacted>/__eng1045__"
