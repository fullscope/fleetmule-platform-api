"""Regression tests pinning the five ``agent:user_prefs`` routes to their tag.

The mirror image of ``test_mcp_critical_endpoint_exclusions.py``: that file
pins operation_ids that must carry *no* ``agent:*`` tag, this one pins the
handful that must carry a specific one.

The tag is load-bearing and its removal is silent. ``agent-tool-manifest.yml``
regenerates the manifest from this same code and ``cp``s it over
``fleetmule-agents``' copy on every push to ``main``, so an untagged router
drops the five entries there; ``build_rest_tools("user_prefs")`` then returns
``[]`` and ``UserPrefsAgent``, built ``defer=False``, ships with no tools and
no error. Nothing else catches it: the contract test only walks operations
that already carry an ``agent:*`` tag, and the ``check-manifest`` gate
regenerates from the code it is checking, so it agrees with a smaller
manifest.

If one of these routes is deliberately taken off the agent surface, delete
its entry here in the same commit that removes the tag.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.routing import APIRoute

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "generate_agent_tool_manifest.py"
)

DOMAIN = "user_prefs"

# operation_id -> (method, path) as the manifest publishes them.
USER_PREFS_OPERATIONS: dict[str, tuple[str, str]] = {
    "list_notification_events": ("GET", "/api/v1/notification-events"),
    "get_notification_preferences": (
        "GET",
        "/api/v1/users/me/notification-preferences",
    ),
    "update_notification_preferences": (
        "PUT",
        "/api/v1/users/me/notification-preferences",
    ),
    "get_inbox_channel_notifications": (
        "GET",
        "/api/v1/users/me/inbox-channel-notifications",
    ),
    "update_inbox_channel_notifications": (
        "PUT",
        "/api/v1/users/me/inbox-channel-notifications",
    ),
    # The Molly digest's own two, tagged agent:user_prefs beside the rest. The
    # fleetmule-agents side keeps the matching pins — its prompt names every
    # tool, and carrier_guard has to exempt the route or the tool refuses for
    # want of a carrier it does not need.
    "get_digest_preferences": ("GET", "/api/v1/users/me/digest-preferences"),
    "update_digest_preferences": ("PUT", "/api/v1/users/me/digest-preferences"),
}


@pytest.fixture(scope="module")
def routes_by_operation_id() -> dict[str, APIRoute]:
    """Return a map of ``operation_id -> APIRoute`` for the whole app."""
    from src.main import app

    return {
        route.operation_id: route
        for route in app.routes
        if isinstance(route, APIRoute) and route.operation_id
    }


@pytest.fixture(scope="module")
def generator() -> Any:
    """Load the manifest generator script as a module."""
    spec = importlib.util.spec_from_file_location("_manifest_gen", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["_manifest_gen"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("operation_id", sorted(USER_PREFS_OPERATIONS))
def test_route_carries_the_user_prefs_tag(
    operation_id: str,
    routes_by_operation_id: dict[str, APIRoute],
) -> None:
    """Each notification-preference route must carry ``agent:user_prefs``."""
    route = routes_by_operation_id.get(operation_id)
    assert route is not None, (
        f"operation_id {operation_id!r} is no longer registered on the app — "
        "either the endpoint was renamed or its explicit operation_id was "
        "dropped, which alone is enough to take it out of the manifest."
    )
    assert f"agent:{DOMAIN}" in [str(t) for t in (route.tags or [])], (
        f"operation_id {operation_id!r} no longer carries 'agent:{DOMAIN}' "
        f"(tags={route.tags!r}). Molly's UserPrefsAgent is built from the "
        "generated manifest and ships toolless without it."
    )

    expected_method, expected_path = USER_PREFS_OPERATIONS[operation_id]
    assert route.path == expected_path, (
        f"{operation_id} moved to {route.path!r}; fleetmule-agents calls the "
        "path the manifest publishes, so update the expected path here."
    )
    assert expected_method in route.methods


class TestGeneratedManifestCarriesTheUserPrefsTools:
    """Drive the real generator, not a hand-built schema.

    The tag reaching the *manifest* is what fleetmule-agents consumes; the
    route-level assertions above cannot see a generator-side exclusion (a
    file-body handler, an unusable operation_id) that would drop an entry
    while the tag stayed put.
    """

    @pytest.fixture(scope="class")
    def manifest_entries(self, generator) -> dict[str, dict[str, Any]]:
        from src.main import app

        manifest, unusable = generator.build_manifest(
            app.openapi(), generator.file_response_operation_ids(app)
        )
        assert not unusable, f"generator rejected operations: {unusable}"
        return {e["operation_id"]: e for e in manifest["tools"]}

    def test_the_domain_holds_exactly_these_operations(
        self, manifest_entries
    ) -> None:
        emitted = {
            oid
            for oid, entry in manifest_entries.items()
            if DOMAIN in entry["agent_domains"]
        }
        assert emitted == set(USER_PREFS_OPERATIONS), (
            f"the '{DOMAIN}' domain emits {sorted(emitted)}; expected "
            f"{sorted(USER_PREFS_OPERATIONS)}. A route gained or lost the tag."
        )

    @pytest.mark.parametrize("operation_id", sorted(USER_PREFS_OPERATIONS))
    def test_entry_is_published_at_the_expected_path(
        self, operation_id: str, manifest_entries
    ) -> None:
        entry = manifest_entries.get(operation_id)
        assert entry is not None, (
            f"{operation_id!r} is absent from the generated manifest — "
            "fleetmule-agents would build UserPrefsAgent without it."
        )
        expected_method, expected_path = USER_PREFS_OPERATIONS[operation_id]
        assert (entry["method"], entry["path"]) == (expected_method, expected_path)
