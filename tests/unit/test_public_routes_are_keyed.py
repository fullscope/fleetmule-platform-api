"""Every unauthenticated route is reached by holding an unguessable value.

Routes under ``/api/v1/public/`` carry no bearer token and no ``CurrentUser``.
What stands in for authentication is a secret in the URL — an application
token emailed to a driver, a binder link handed to a roadside inspector, an
e-signature grant sent to a signer.  A public route keyed on anything else is
reachable by whoever can name that key, and if it reads a record it discloses
it.

``GET /api/v1/public/telegram/session/{telegram_chat_id}`` was exactly that
(ENG-840): keyed on a Telegram chat id — a small integer that appears in bot
logs and webhook payloads and is known to everyone in the chat — and it
returned the driver's ``application_token``, the credential the rest of this
surface is authorised by.  It shipped in February and nothing failed.
"""

from __future__ import annotations

import re

_PATH_PARAMETER = re.compile(r"\{[^}:]+(?::[^}]*)?\}")

#: Public routes deliberately keyed on nothing.  Each takes no database
#: session, which is the checkable form of "has no stored record to disclose":
#:
#: - ``apply/config`` returns the driver portal's base URL out of settings.
#:
#: ``process-media`` used to be here: it transcribed or extracted the caller's
#: own upload, so it could disclose nothing, but it spent model tokens for
#: anyone who could reach the API and nothing in any client called it. It was
#: removed (ENG-1108) rather than left as the one AI endpoint with no
#: credential.  A new entry is a claim that the route cannot leak a record,
#: and wants a reviewer who agrees; anything that reads one belongs behind a
#: credential.
_KEYED_ON_NOTHING = frozenset(
    {
        "/api/v1/public/apply/config",
    }
)


def _public_routes() -> list:
    from fastapi.routing import APIRoute

    from src.main import app

    return [
        route
        for route in app.routes
        if isinstance(route, APIRoute) and "/api/v1/public/" in route.path
    ]


def _public_route_paths() -> set[str]:
    return {route.path for route in _public_routes()}


def _takes_a_database_session(route) -> bool:
    """True when anything in ``route``'s dependency tree opens a session.

    The checkable form of "this route can read a stored record": the session
    is the only way to one, and it always arrives as a dependency rather than
    being built in the handler (``AsyncSessionDep``, ``get_uc_db``).
    """
    seen, stack = set(), list(route.dependant.dependencies)
    while stack:
        dependant = stack.pop()
        call = getattr(dependant, "call", None)
        name = getattr(call, "__name__", "")
        if name in {"get_db", "get_uc_db"}:
            return True
        if id(dependant) not in seen:
            seen.add(id(dependant))
            stack += dependant.dependencies
    return False


def _is_keyed_on_a_credential(path: str) -> bool:
    """True when the URL of ``path`` carries a credential.

    Read off ``_SECRET_PATH_SEGMENTS``, which is where this repo already
    records which public paths hold a secret and in which segment.  That list
    exists to keep the secret out of the logs, so a path it redacts is by
    construction a path that carries one — which makes it the single place
    both facts are declared, rather than a second copy kept in step by hand.
    """
    from src.middleware.logging_middleware import redact_path

    return "<redacted>" in redact_path(_PATH_PARAMETER.sub("X", path))


class TestEveryPublicRouteIsKeyedOnACredential:
    def test_no_public_route_is_reachable_without_a_secret(self):
        unkeyed = sorted(
            path
            for path in _public_route_paths()
            if path not in _KEYED_ON_NOTHING and not _is_keyed_on_a_credential(path)
        )

        assert not unkeyed, (
            "public routes reachable without holding a secret: "
            f"{unkeyed}\n"
            "Either the route is keyed on a guessable value and must not read a "
            "record (ENG-840), or it does carry a credential and is missing its "
            "_SECRET_PATH_SEGMENTS entry — which would also be logging that "
            "credential in plaintext. Add the rule, or add the path to "
            "_KEYED_ON_NOTHING with the reason it cannot leak one."
        )

    def test_the_allowlist_still_names_live_routes(self):
        """A stale entry silently exempts nothing and hides that it is stale."""
        paths = _public_route_paths()
        stale = sorted(_KEYED_ON_NOTHING - paths)

        assert not stale, f"allowlisted paths no public route has: {stale}"

    def test_nothing_on_the_allowlist_can_reach_the_database(self):
        """The allowlist's reason, enforced rather than asserted in a comment.

        Each entry is exempt because it has no stored record to disclose. A
        route that grows a session has one, and the exemption stops being
        true without anything else noticing.
        """
        reaching = sorted(
            route.path
            for route in _public_routes()
            if route.path in _KEYED_ON_NOTHING and _takes_a_database_session(route)
        )

        assert not reaching, (
            f"allowlisted public routes that open a database session: {reaching}\n"
            "They are exempt from needing a credential only because they read "
            "no stored record. Give the route a credential, or say here why a "
            "session cannot reach one."
        )

    def test_the_session_check_can_actually_see_one(self):
        """Otherwise the exemption check above passes over everything."""
        with_session = [
            route for route in _public_routes() if _takes_a_database_session(route)
        ]

        assert with_session, (
            "no public route detected as taking a database session — "
            "_takes_a_database_session is looking for the wrong dependency"
        )

    def test_the_public_surface_was_actually_found(self):
        """A typo'd prefix makes every assertion above vacuous.

        Both halves have to work for the sweep above to mean anything: it has
        to find the routes, and it has to be able to call one keyed.  Asserted
        rather than counted — a route count is stale the next time the surface
        legitimately grows or shrinks.
        """
        paths = _public_route_paths()

        assert paths, "no /api/v1/public/ route found — has the prefix moved?"
        assert any(_is_keyed_on_a_credential(path) for path in paths), (
            f"no public route classified as keyed — the predicate is broken "
            f"or _SECRET_PATH_SEGMENTS is empty; found {sorted(paths)}"
        )

    def test_the_open_media_endpoint_stays_gone(self):
        """ENG-1108: document extraction and transcription need a credential."""
        assert "/api/v1/public/process-media" not in _public_route_paths()
