"""No agent-tagged route may carry a portal-login secret, in or out.

``tests/unit/test_mcp_critical_endpoint_exclusions.py`` names the routes that
must stay off the agent surface. That list is exact and it only protects the
routes somebody remembered to add. This is the rule underneath it: whatever a
route is called, if it *accepts* or *returns* a value that reads as a login
secret, an ``agent:*`` tag on it turns this red.

Two checks, and they fail on different things:

* The **concrete** one is over ``ClientCredential``'s own secret columns, which
  ``fleetmule-core`` enumerates. No judgement, no heuristic — a response model
  or request body carrying ``password``, ``totp_secret`` or
  ``mfa_backup_codes`` on a tagged route is refused outright.
* The **forward-looking** one is over field names nobody has classified, using
  ``is_secret_field_name``. It exists for the integration that does not exist
  yet: the day somebody tags a route taking an ``api_key`` or a ``passphrase``,
  this fails without them having heard of this file.

``fleetmule-agents`` runs the same parameter sweep against the *shipped
manifest*. This one runs against the live app, so a tagged route is refused
before its manifest entry is ever generated — the two catch the same class one
step apart, and only this one fires on the pull request that introduces it.

The vocabulary is imported from ``fleetmule_core.constants.credential_secrets``
rather than restated. A copy here would be free to disagree with the gate in
the consuming repo, silently and in the direction that matters.

What this cannot see
--------------------
Both checks read *declared* shapes: a route's ``response_model`` and the body,
query and path parameters it and its dependencies take — not headers or
cookies, which carry the transport's own credential rather than a carrier's
(see :func:`_dependant_names`). A handler that answers with a bare ``dict`` and no
``response_model`` declares nothing, so nothing here can look inside it — the
same blind spot the response projection in ``fleetmule-agents`` has, one layer
up. That is a reason to declare a response model on an agent-tagged route, not
a reason to read this module as covering every case; the exact-column check in
``test_mcp_critical_endpoint_exclusions.py`` is what names the routes that must
stay off the surface whatever they return.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import pytest
from fastapi.routing import APIRoute

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("fleetmule_core.constants.credential_secrets") is None,
    reason="fleetmule-core pin predates the shared credential-secret contract",
)

#: Deep enough for every body schema the app produces, and bounded so a
#: self-referential model cannot spin the sweep.
_MAX_DEPTH = 12


def _has_agent_tag(route: APIRoute) -> bool:
    return any(tag.startswith("agent:") for tag in (route.tags or []))


def _model_field_names(model: Any, depth: int = 0) -> set[str]:
    """Every field name on *model* and on the models it nests, recursively."""
    fields = getattr(model, "model_fields", None)
    if not fields or depth > _MAX_DEPTH:
        return set()
    names: set[str] = set()
    for name, field in fields.items():
        names.add(name)
        for nested in _annotated_models(field.annotation):
            names |= _model_field_names(nested, depth + 1)
    return names


def _annotated_models(annotation: Any) -> list[Any]:
    """Pydantic models reachable from a field annotation.

    Walks ``list[X]``, ``X | None`` and ``dict[str, X]`` rather than only bare
    ``X``: a body carrying ``credentials: list[ClientCredentialCreate]`` hides
    the secret one container deep, which is exactly where one would end up.
    """
    found: list[Any] = []
    if hasattr(annotation, "model_fields"):
        found.append(annotation)
    for arg in getattr(annotation, "__args__", ()) or ():
        found.extend(_annotated_models(arg))
    return found


@pytest.fixture(scope="module")
def agent_routes(test_settings):  # noqa: ARG001 — ensures the test env is set
    from src.main import app

    routes = [
        route
        for route in app.routes
        if isinstance(route, APIRoute) and _has_agent_tag(route)
    ]
    assert routes, "no agent-tagged routes found; this module proves nothing"
    return routes


def _dependant_names(dependant: Any, depth: int = 0) -> set[str]:
    """Every body, query and path name a dependant and its sub-dependencies take.

    Sub-dependencies are walked because a value injected through ``Depends``
    reaches the handler exactly as a declared parameter would; stopping at the
    route's own signature would make "in" a claim about the easy half.
    """
    if depth > _MAX_DEPTH:
        return set()
    names: set[str] = set()
    for field in dependant.body_params:
        names.add(field.name)
        for model in _annotated_models(field.field_info.annotation):
            names |= _model_field_names(model)
    # Body, query and path — not headers or cookies. Those carry the
    # *transport's* own credential rather than a carrier's: ``X-Bot-Api-Key``
    # is declared by the bot-auth dependency on every agent-reachable route, so
    # including them would flag all 400 of them and the gate would have to be
    # switched off on the day it was added. A portal login arrives in a body or
    # comes back in a response; that is what this is scoped to.
    for group in (dependant.query_params, dependant.path_params):
        names |= {param.name for param in group}
    for sub in dependant.dependencies:
        names |= _dependant_names(sub, depth + 1)
    return names


def _exposed_names(route: APIRoute) -> set[str]:
    """Every field name this route accepts or returns.

    Body *and* response: a route that takes no secret can still hand one back,
    and ``get_credential`` is precisely that shape.
    """
    return _model_field_names(route.response_model) | _dependant_names(route.dependant)


def test_no_agent_route_touches_a_vault_secret_column(agent_routes) -> None:
    """The concrete promise: these names, on none of these routes.

    Widened to ``ALL_LOGIN_SECRET_FIELDS`` — ``CREDENTIAL_SECRET_FIELDS``
    (``ClientCredential``) union ``SCREENING_ACCOUNT_SECRET_FIELDS``
    (``CarrierScreeningAccount``, ticket 1) — via a ``getattr`` fallback
    rather than a hard import: the module-level skip above only guards
    ``credential_secrets`` existing at all, and that module already carries
    ``CREDENTIAL_SECRET_FIELDS`` at a pin that predates ticket 1's screening
    partition. Falling back to the old constant keeps this test running
    (checking the smaller, still-correct set) in that window instead of
    failing an import that has nothing to do with what changed here.
    """
    from fleetmule_core.constants import credential_secrets

    # Pin-window shim — delete with the pin bump that carries
    # ALL_LOGIN_SECRET_FIELDS (ticket 1's screening-account partition) and
    # read the attribute directly.
    secret_fields = getattr(
        credential_secrets,
        "ALL_LOGIN_SECRET_FIELDS",
        credential_secrets.CREDENTIAL_SECRET_FIELDS,
    )

    offenders = {
        route.operation_id or route.path: sorted(_exposed_names(route) & secret_fields)
        for route in agent_routes
        if _exposed_names(route) & secret_fields
    }
    assert not offenders, (
        "agent-tagged routes exposing a portal-login secret: "
        f"{offenders}. Drop the agent:* tag — a credential write or read must "
        "stay off the agent surface. Molly arranges a login through "
        "start_portal_login_setup and never sees one."
    )


def test_no_agent_route_takes_a_secret_shaped_parameter(agent_routes) -> None:
    """The forward-looking one: the *next* credential route, on the day it lands."""
    from fleetmule_core.constants.credential_secrets import secret_field_names

    offenders = {
        route.operation_id or route.path: sorted(
            secret_field_names(_exposed_names(route))
        )
        for route in agent_routes
        if secret_field_names(_exposed_names(route))
    }
    assert not offenders, (
        "agent-tagged routes exposing a secret-shaped field: "
        f"{offenders}. If one of these is genuinely not a secret, the name is "
        "the thing to change — see fleetmule-core's "
        "constants/credential_secrets.py for what the check reads."
    )


def test_the_sweep_actually_looked_at_the_routes(agent_routes) -> None:
    """A sweep that found no field names passes by examining nothing."""
    names: set[str] = set()
    for route in agent_routes:
        names |= _exposed_names(route)
    assert "client_id" in names, "the walker found no parameters at all"
    # Something with a nested body, so the recursion is known to be reached.
    assert "status" in names


def test_the_gate_catches_a_credential_route(agent_routes) -> None:
    """Prove the sweep bites before trusting that it found nothing.

    Driven through a *real* route object rather than a hand-built dict: the
    thing that would go wrong here is reading the wrong attribute off a route,
    and a fabricated one cannot show that. ``get_credential`` is the untagged
    route whose response carries the password today, so tagging it is exactly
    the mistake this exists to catch.
    """
    from fleetmule_core.constants.credential_secrets import CREDENTIAL_SECRET_FIELDS

    from src.main import app

    credential_route = next(
        route
        for route in app.routes
        if isinstance(route, APIRoute) and route.operation_id == "get_credential"
    )
    assert not _has_agent_tag(credential_route), (
        "get_credential has acquired an agent:* tag — that is the finding, not "
        "a broken test"
    )
    assert _exposed_names(credential_route) & CREDENTIAL_SECRET_FIELDS == {
        "password",
        "mfa_backup_codes",
    }


def test_the_gate_catches_this_tickets_own_write_route(test_settings) -> None:  # noqa: ARG001 — ensures the test env is set
    """Prove the widened sweep bites on ticket 4's own route, not just the
    credential one above.

    Driven through the real ``upsert_screening_account`` route, same shape as
    ``test_the_gate_catches_a_credential_route``. Guarded independently of the
    module-level skip: ``credential_secrets`` already exists at the pin this
    repo carries (that skip does not fire), but
    ``upsert_screening_account``'s router only mounts once the pin carries
    ``fleetmule_core.services.screening_account_service`` — see
    ``_SCREENING_ACCOUNTS_IN_CORE`` in ``src/api/v1/api.py``. This test fails
    for real the moment the pin moves and ``agent:compliance`` is ever added
    to that route.

    ``test_settings`` is requested explicitly (mirroring the ``agent_routes``
    fixture above) rather than relied on implicitly: this test does its own
    ``from src.main import app`` instead of going through ``agent_routes``,
    so without a direct dependency here it would only get a properly
    env-configured app by accident of test ordering.
    """
    if (
        importlib.util.find_spec("fleetmule_core.services.screening_account_service")
        is None
    ):
        pytest.skip(
            "fleetmule-core pin predates screening_account_service; "
            "upsert_screening_account is not mounted yet"
        )

    from fleetmule_core.constants.credential_secrets import ALL_LOGIN_SECRET_FIELDS

    from src.main import app

    route = next(
        route
        for route in app.routes
        if isinstance(route, APIRoute)
        and route.operation_id == "upsert_screening_account"
    )
    assert not _has_agent_tag(route), (
        "upsert_screening_account has acquired an agent:* tag — that is the "
        "finding, not a broken test"
    )
    assert _exposed_names(route) & ALL_LOGIN_SECRET_FIELDS == {"password"}
