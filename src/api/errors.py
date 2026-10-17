"""What the API answers when a request cannot be served (ENG-1045).

Three gaps, each closed here once rather than per route:

* **An id the database cannot hold.** Every integer path parameter is a
  32-bit primary key (or an index), and Postgres rejects a larger value with a
  driver error, so ``/carriers/99999999999`` reached a 500 before any
  permission check ran. :func:`bounded_path_ids` answers 422 first, the answer
  the routes that already bound their ids with ``le=MAX_RECORD_ID`` give.
* **A value Postgres refuses.** A NUL byte in a string, text that is not a
  number, a number out of range: raised from inside the route, it used to
  surface as a 500. :func:`database_error_handler` answers 400.
* **Anything else.** An unhandled exception went to uvicorn's error logger,
  which does not propagate to the root logger, so Logfire held the 500's access
  line and never its traceback. :func:`unhandled_exception_handler` logs it
  through structlog, which does reach Logfire, and answers a generic body with
  the request id.

No response carries exception text: a database error's message includes the
statement and its bound parameters. Logged paths go through
:func:`~src.middleware.logging_middleware.redact_path`, as the access log's do.
"""

from __future__ import annotations

import inspect

import structlog
from asyncpg.exceptions._base import DataError as AsyncpgArgumentError
from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.requests import HTTPConnection
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from sqlalchemy.exc import DataError, DBAPIError

from src.middleware.logging_middleware import redact_path

logger = structlog.get_logger(__name__)

#: The largest id PostgreSQL's INTEGER columns hold. Primary keys are
#: ``INTEGER`` (fleetmule-core models); the one ``BIGINT`` key,
#: ``domain_events.id``, is not taken by any route.
MAX_RECORD_ID = 2**31 - 1

# ``require_carrier_permission`` reads the carrier id straight from the path, so
# a route whose handler never declares it is still looked up by it.
_GATE_PATH_PARAMS = frozenset({"carrier_id", "client_id"})

# Cached on the route itself: ``APIRoute`` defines ``__eq__``, so it cannot key
# a dict, and an ``id()`` key can be reused by a later route.
_CACHE_ATTR = "_fm_int_path_params"


def _int_path_params(route: APIRoute) -> frozenset[str]:
    """Names of *route*'s path parameters that hold a database id.

    Those declared ``int`` by the route or any of its dependencies, plus the
    carrier id the permission gate parses itself.
    """
    cached = route.__dict__.get(_CACHE_ATTR)
    if cached is not None:
        return cached

    names: set[str] = set()

    def walk(dependant) -> None:
        for field in dependant.path_params:
            annotation = field.field_info.annotation
            if annotation is int or (
                inspect.isclass(annotation) and issubclass(annotation, int)
            ):
                names.add(field.name)
        for sub in dependant.dependencies:
            walk(sub)

    walk(route.dependant)
    names |= _GATE_PATH_PARAMS & route.param_convertors.keys()
    result = frozenset(names)
    setattr(route, _CACHE_ATTR, result)
    return result


async def bounded_path_ids(request: HTTPConnection) -> None:
    """422 for an integer path parameter no row can have.

    App-level, so it runs before every route's own dependencies, the carrier
    permission check and the resource lookups among them.
    """
    route = request.scope.get("route")
    if not isinstance(route, APIRoute):
        return
    for name in _int_path_params(route):
        raw = request.path_params.get(name)
        if raw is None:
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue  # FastAPI's own validation answers 422
        if abs(value) > MAX_RECORD_ID:
            # FastAPI's own shape for a failed ``le=`` bound, so a route that
            # declares one and a route that does not answer alike.
            raise RequestValidationError(
                [
                    {
                        "type": "less_than_equal",
                        "loc": ("path", name),
                        "msg": f"Input should be less than or equal to {MAX_RECORD_ID}",
                        "input": raw,
                        "ctx": {"le": MAX_RECORD_ID},
                    }
                ]
            )


def _refused_value(exc: DBAPIError) -> bool:
    """Whether *exc* is the database refusing a value rather than failing.

    Under asyncpg this is never ``sqlalchemy.exc.DataError``: SQLAlchemy's
    asyncpg adapter maps every server error outside its few named classes to
    its generic ``Error``, so a refused value arrives as a plain ``DBAPIError``
    carrying the SQLSTATE — class ``22``, "data exception" (``22021`` a NUL
    byte, ``22003`` out of range, ``22P02`` malformed text). A value asyncpg
    cannot even encode for its parameter (an int past int4) is refused
    client-side with asyncpg's own argument ``DataError``, which the adapter
    maps to ``InterfaceError``.
    """
    if isinstance(exc, DataError):
        return True
    sqlstate = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
    if isinstance(sqlstate, str) and sqlstate.startswith("22"):
        return True
    return isinstance(getattr(exc.orig, "__cause__", None), AsyncpgArgumentError)


async def database_error_handler(request: Request, exc: DBAPIError) -> JSONResponse:
    """400 for a value the database refused; any other database error is a 500.

    Neither echoes the statement.
    """
    if not _refused_value(exc):
        return await unhandled_exception_handler(request, exc)
    logger.warning(
        "request_rejected_by_database",
        method=request.method,
        path=redact_path(request.url.path),
        error_type=type(exc.orig).__name__ if exc.orig is not None else None,
        sqlstate=getattr(exc.orig, "sqlstate", None),
    )
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": "A value in the request is not valid."},
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log the traceback where Logfire sees it; answer a generic 500."""
    logger.error(
        "unhandled_exception",
        exc_info=exc,
        method=request.method,
        path=redact_path(request.url.path),
        error_type=type(exc).__name__,
    )
    request_id = structlog.contextvars.get_contextvars().get("request_id")
    body: dict[str, str] = {"detail": "Internal server error"}
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=body)
