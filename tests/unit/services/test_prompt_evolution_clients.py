"""Unit tests for the prompt-evolution GitHub App and Logfire clients.

All HTTP goes through ``httpx.MockTransport`` — no network, no real keys.
The GitHub App JWT is stubbed at the method level so no RSA key material
is needed.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from src.services.prompt_evolution.github_client import (
    GitHubAppClient,
    GitHubError,
)
from src.services.prompt_evolution.logfire_client import LogfireQueryClient


def make_github(handler) -> GitHubAppClient:
    client = GitHubAppClient(
        client_id="Iv1.test",
        private_key_pem="unused",
        repo="fleetmule/fleetmule-agents",
        http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    # RS256 signing needs a real key; the JWT content is not under test.
    patcher = patch.object(client, "_app_jwt", return_value="stub-jwt")
    patcher.start()
    return client


def auth_routes(request: httpx.Request) -> httpx.Response | None:
    if request.url.path == "/app/installations" and request.method == "GET":
        return httpx.Response(
            200,
            json=[{"id": 42, "account": {"login": "fleetmule"}}],
        )
    if request.url.path == "/app/installations/42/access_tokens":
        return httpx.Response(201, json={"token": "inst-token"})
    return None


class TestGitHubAppClient:
    @pytest.mark.asyncio
    async def test_installation_token_flow_and_auth_header(self):
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            seen["auth"] = request.headers["Authorization"]
            return httpx.Response(200, json={"default_branch": "main"})

        github = make_github(handler)
        assert await github.get_default_branch() == "main"
        assert seen["auth"] == "Bearer inst-token"

    @pytest.mark.asyncio
    async def test_get_file_text_decodes_base64(self):
        import base64

        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            assert request.url.params["ref"] == "main"
            return httpx.Response(
                200,
                json={
                    "encoding": "base64",
                    "content": base64.b64encode("héllo".encode()).decode(),
                },
            )

        github = make_github(handler)
        assert await github.get_file_text("x.md", ref="main") == "héllo"

    @pytest.mark.asyncio
    async def test_error_status_raises_github_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            return httpx.Response(404, json={"message": "Not Found"})

        github = make_github(handler)
        with pytest.raises(GitHubError, match="404"):
            await github.get_file_text("gone.md", ref="main")

    @pytest.mark.asyncio
    async def test_force_branch_falls_back_to_patch_when_exists(self):
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            calls.append(f"{request.method} {request.url.path}")
            if request.method == "POST":
                return httpx.Response(422, json={"message": "exists"})
            return httpx.Response(200, json={})

        github = make_github(handler)
        await github.force_branch("bot/x", "abc")
        assert calls == [
            "POST /repos/fleetmule/fleetmule-agents/git/refs",
            "PATCH /repos/fleetmule/fleetmule-agents/git/refs/heads/bot/x",
        ]

    @pytest.mark.asyncio
    async def test_commit_files_is_one_commit_for_all_files(self):
        state: dict[str, Any] = {"blobs": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            path = request.url.path
            if path.endswith("/git/blobs"):
                state["blobs"] += 1
                return httpx.Response(201, json={"sha": f"blob{state['blobs']}"})
            if path.endswith("/git/trees"):
                state["tree"] = json.loads(request.content)
                return httpx.Response(201, json={"sha": "tree1"})
            if path.endswith("/git/commits"):
                state["commit"] = json.loads(request.content)
                return httpx.Response(201, json={"sha": "commit1"})
            if "/git/commits/" in path:
                return httpx.Response(200, json={"tree": {"sha": "parenttree"}})
            if "/git/refs/heads/" in path:
                state["ref"] = json.loads(request.content)
                return httpx.Response(200, json={})
            raise AssertionError(f"unexpected call {path}")

        github = make_github(handler)
        sha = await github.commit_files(
            branch="bot/x",
            parent_sha="parent",
            message="msg",
            files={"a.md": "A", "b.json": "B"},
        )
        assert sha == "commit1"
        assert len(state["tree"]["tree"]) == 2
        assert state["commit"]["parents"] == ["parent"]
        assert state["ref"] == {"sha": "commit1", "force": True}

    @pytest.mark.asyncio
    async def test_the_new_tree_is_based_on_the_parent_commits_tree(self):
        """``base_tree`` takes a tree sha; ``parent_sha`` is a commit sha.

        Sending the commit relies on GitHub peeling it, which the API does
        not promise. If it ever stopped, the result would not be an error —
        the tree would contain only the paths in the request, so the commit
        would show every other file in the repository as deleted.
        """
        state: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            path = request.url.path
            if path.endswith("/git/blobs"):
                return httpx.Response(201, json={"sha": "blob"})
            if path.endswith("/git/trees"):
                state["tree"] = json.loads(request.content)
                return httpx.Response(201, json={"sha": "tree1"})
            if path.endswith("/git/commits"):
                return httpx.Response(201, json={"sha": "commit1"})
            if "/git/commits/" in path:
                state["resolved"] = path.rsplit("/", 1)[-1]
                return httpx.Response(200, json={"tree": {"sha": "parenttree"}})
            if "/git/refs/heads/" in path:
                return httpx.Response(200, json={})
            raise AssertionError(f"unexpected call {path}")

        github = make_github(handler)
        await github.commit_files(
            branch="bot/x", parent_sha="parentcommit", message="m", files={"a.md": "A"}
        )

        assert state["resolved"] == "parentcommit"
        assert state["tree"]["base_tree"] == "parenttree"

    @pytest.mark.asyncio
    async def test_closed_unmerged_prs_are_queried_by_branch_and_filtered(self):
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            seen["path"] = request.url.path
            seen["head"] = request.url.params["head"]
            seen["state"] = request.url.params["state"]
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 2,
                        "title": "merged pr",
                        "body": "b",
                        "merged_at": "2026-01-01T00:00:00Z",
                    },
                    {
                        "number": 3,
                        "title": "rejected pr",
                        "body": "b",
                        "merged_at": None,
                    },
                ],
            )

        github = make_github(handler)
        prs = await github.list_closed_unmerged_prs(head="bot/prompt-evolution")
        # Branch-keyed, so a PR whose labelling failed is still found.
        assert seen["path"] == "/repos/fleetmule/fleetmule-agents/pulls"
        assert seen["head"] == "fleetmule:bot/prompt-evolution"
        assert seen["state"] == "closed"
        assert [pr.number for pr in prs] == [3]


class TestIssueDedupPagination:
    """The dedup scan must not stop at page one, or duplicates get filed."""

    @pytest.mark.asyncio
    async def test_follows_pagination_until_short_page(self):
        pages: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            page = int(request.url.params["page"])
            pages.append(page)
            if page == 1:
                # A full page means "there may be more".
                return httpx.Response(
                    200, json=[{"title": f"issue {i}"} for i in range(100)]
                )
            return httpx.Response(200, json=[{"title": "issue 100"}])

        github = make_github(handler)
        titles = await github.list_open_issue_titles(label="auto-bug-candidate")
        assert pages == [1, 2]
        assert len(titles) == 101
        assert "issue 100" in titles

    @pytest.mark.asyncio
    async def test_single_short_page_stops_immediately(self):
        calls: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            calls.append(1)
            return httpx.Response(200, json=[{"title": "only issue"}])

        github = make_github(handler)
        assert await github.list_open_issue_titles(label="x") == ["only issue"]
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_prs_are_excluded_from_issue_titles(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if (response := auth_routes(request)) is not None:
                return response
            return httpx.Response(
                200,
                json=[
                    {"title": "a real issue"},
                    {"title": "a pull request", "pull_request": {"url": "x"}},
                ],
            )

        github = make_github(handler)
        assert await github.list_open_issue_titles(label="x") == ["a real issue"]


class TestInstallationTokenExpiry:
    def test_server_expiry_is_honoured(self):
        from src.services.prompt_evolution.github_client import _parse_expiry

        assert (
            _parse_expiry("2026-07-31T10:00:00Z")
            == datetime(2026, 7, 31, 10, 0, tzinfo=UTC).timestamp()
        )

    def test_missing_or_bad_expiry_falls_back_to_an_hour(self):
        from src.services.prompt_evolution.github_client import (
            _DEFAULT_TOKEN_TTL_SECONDS,
            _parse_expiry,
        )

        for raw in (None, "", "not-a-date"):
            assert _parse_expiry(raw) == pytest.approx(
                time.time() + _DEFAULT_TOKEN_TTL_SECONDS, abs=5
            )


class TestLogfireQueryClient:
    @pytest.mark.asyncio
    async def test_column_payload_normalized_to_rows(self):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.headers["Authorization"] == "Bearer tok"
            return httpx.Response(
                200,
                json={
                    "columns": [
                        {"name": "span_name", "values": ["a", "b"]},
                        {"name": "message", "values": ["m1", "m2"]},
                    ]
                },
            )

        client = LogfireQueryClient(
            "tok", http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        rows = await client.query("SELECT 1")
        assert rows == [
            {"span_name": "a", "message": "m1"},
            {"span_name": "b", "message": "m2"},
        ]

    @pytest.mark.asyncio
    async def test_failures_return_empty_never_raise(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom")

        client = LogfireQueryClient(
            "tok", http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        assert await client.query("SELECT 1") == []

    @pytest.mark.parametrize(
        "body", [[1, 2, 3], "a string", 42, None], ids=["list", "str", "int", "null"]
    )
    @pytest.mark.asyncio
    async def test_unexpected_payload_shapes_degrade_to_empty(self, body):
        """A 200 with a surprising body must not sink the bug-filing stage."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=body)

        client = LogfireQueryClient(
            "tok", http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        assert await client.query("SELECT 1") == []

    @pytest.mark.asyncio
    async def test_row_oriented_payload_is_accepted(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"rows": [{"span_name": "a"}, "not-a-row"]})

        client = LogfireQueryClient(
            "tok", http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        assert await client.query("SELECT 1") == [{"span_name": "a"}]

    @pytest.mark.asyncio
    async def test_exception_details_sanitizes_trace_ids(self):
        seen: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["sql"] = request.url.params["sql"]
            return httpx.Response(200, json={"columns": []})

        client = LogfireQueryClient(
            "tok", http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        await client.exception_details(["abc123", "bad'id; DROP", "def456"])
        assert "abc123" in seen["sql"]
        assert "def456" in seen["sql"]
        assert "DROP" not in seen["sql"]

    @pytest.mark.asyncio
    async def test_no_valid_trace_ids_short_circuits(self):
        def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
            raise AssertionError("must not be called")

        client = LogfireQueryClient(
            "tok", http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        assert await client.exception_details(["nope!"]) == []
