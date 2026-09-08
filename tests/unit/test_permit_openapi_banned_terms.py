"""PERM-LEAK-02 (task 6b): the OpenAPI schema itself must never carry
engineering/automation vocabulary on a route the AI agent can call.

FastAPI route docstrings become the agent tool description shown to the
model (via the `agent:*` tag -> MCP tool surface, and the committed
`agent_tool_manifest.json`). Scoped to `/permits/**` and the clearinghouse
endpoints — the surfaces this ticket (and the leak it fixes) is about — not
every `agent:*`-tagged route in the app: unrelated product features (bot
groups, notification "automations", a UI toggle) legitimately use a handful
of these words in their ordinary, non-leaking sense and are out of scope
for this contract.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from src.services.permit_failure_public import BANNED_USER_FACING_TERMS

_SUBSTRING_TERMS = {"net::", "err_", "timeout(ms)"}
_WORD_TERMS = [t for t in BANNED_USER_FACING_TERMS if t not in _SUBSTRING_TERMS]

_WORD_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in _WORD_TERMS) + r")\b",
    re.IGNORECASE,
)
_SUBSTRING_PATTERN = re.compile(
    "|".join(re.escape(t) for t in _SUBSTRING_TERMS),
    re.IGNORECASE,
)


def _find_banned_terms(text: str) -> set[str]:
    hits = {m.lower() for m in _WORD_PATTERN.findall(text)}
    hits |= {m.lower() for m in _SUBSTRING_PATTERN.findall(text)}
    return hits


def _is_in_scope(path: str) -> bool:
    """Restrict the sweep to the surfaces this ticket actually changed."""
    return "/permits" in path or "clearinghouse" in path


@pytest.fixture(scope="module")
def openapi_schema(test_settings):  # noqa: ARG001 — ensures test env is set
    from src.main import app  # noqa: PLC0415

    return app.openapi()


@pytest.fixture(scope="module")
def in_scope_agent_operations(openapi_schema) -> list[dict[str, Any]]:
    results = []
    for path, path_item in openapi_schema.get("paths", {}).items():
        if not _is_in_scope(path):
            continue
        for method, operation in path_item.items():
            if method not in {
                "get",
                "post",
                "put",
                "patch",
                "delete",
                "head",
                "options",
            }:
                continue
            if not isinstance(operation, dict):
                continue
            tags = operation.get("tags") or []
            if not any(t.startswith("agent:") for t in tags):
                continue
            results.append(
                {
                    "path": path,
                    "method": method.upper(),
                    "operation_id": operation.get("operationId"),
                    "summary": operation.get("summary") or "",
                    "description": operation.get("description") or "",
                }
            )
    return results


class TestPermitAndClearinghouseOpenApiIsFreeOfBannedVocabulary:
    def test_at_least_one_in_scope_operation_exists(
        self, in_scope_agent_operations
    ) -> None:
        assert len(in_scope_agent_operations) > 0, (
            "No agent:* tagged /permits or clearinghouse operations found — "
            "check that permits.router/permit_portal.router still carry "
            "their tags."
        )

    def test_no_summary_or_description_carries_a_banned_term(
        self, in_scope_agent_operations
    ) -> None:
        offenders = []
        for op in in_scope_agent_operations:
            text = f"{op['summary']} {op['description']}"
            hits = _find_banned_terms(text)
            if hits:
                offenders.append(
                    f"{op['method']} {op['path']} "
                    f"(operation_id={op['operation_id']!r}): {sorted(hits)}"
                )
        assert not offenders, (
            "The following agent-tool-facing /permits or clearinghouse "
            "route docstrings contain banned engineering/automation "
            "vocabulary (see docs/tickets/PERM-LEAK-00-shared-contract.md):"
            "\n" + "\n".join(f"  - {o}" for o in offenders)
        )


class TestScopeFilterItself:
    def test_permits_path_is_in_scope(self) -> None:
        assert _is_in_scope(
            "/api/v1/carriers/{client_id}/permits/portal/task/{task_id}"
        )

    def test_clearinghouse_path_is_in_scope(self) -> None:
        assert _is_in_scope(
            "/api/v1/carriers/{client_id}/candidates/{candidate_id}"
            "/run-clearinghouse-check"
        )

    def test_unrelated_path_is_out_of_scope(self) -> None:
        assert not _is_in_scope(
            "/api/v1/carriers/{client_id}/notification-automations/"
        )
