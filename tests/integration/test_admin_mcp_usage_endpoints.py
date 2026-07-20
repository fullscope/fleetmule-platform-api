"""Integration tests for the admin MCP usage tracking endpoints (issue #308).

Covers:
- RBAC: unauthenticated → 401; ``manager`` → 403; ``super_admin`` → 200.
- Range validation (365-day cap, from >= to).
- Happy path with a couple of seeded rows.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fleetmule_core.models.mcp_tool_usage import MCPToolUsage
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession


async def _seed_rows(db: AsyncSession) -> None:
    """Insert a small mixed set of tracking rows."""
    now = datetime.now(UTC)
    rows = [
        MCPToolUsage(
            caller_type="bot",
            surface="tgbot",
            iss="fleetmule-tgbot",
            tool_name="list_drivers",
            outcome="success",
            http_status=200,
            user_id=1,
            duration_ms=42,
        ),
        MCPToolUsage(
            caller_type="bot",
            surface="tgbot",
            iss="fleetmule-tgbot",
            tool_name="list_drivers",
            outcome="tool_error",
            http_status=200,
            user_id=1,
            duration_ms=17,
            metadata_={"error_type": "RuntimeError"},
        ),
        MCPToolUsage(
            caller_type="anonymous",
            outcome="auth_error",
            http_status=401,
            ip="203.0.113.4",
            metadata_={"unverified_sub": "42"},
        ),
        MCPToolUsage(
            caller_type="user",
            outcome="origin_rejected",
            http_status=403,
            metadata_={"reject_reason": "origin"},
        ),
    ]
    for r in rows:
        r.created_at = now
        db.add(r)
    await db.commit()


class TestPermissions:
    async def test_unauthenticated_401(self, client: AsyncClient) -> None:
        resp = await client.get("/api/v1/admin/mcp/usage/summary")
        assert resp.status_code == 401

    async def test_manager_forbidden(
        self, client: AsyncClient, test_token: str
    ) -> None:
        # test_user is a manager — no ``system.mcp.usage.read`` grant.
        resp = await client.get(
            "/api/v1/admin/mcp/usage/summary",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 403

    async def test_admin_ok(self, client: AsyncClient, admin_token: str) -> None:
        resp = await client.get(
            "/api/v1/admin/mcp/usage/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200

    async def test_super_admin_ok(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        resp = await client.get(
            "/api/v1/admin/mcp/usage/summary",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200


class TestRangeValidation:
    async def test_range_over_365_days_rejected(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        # ``params=`` handles the ``+00:00`` timezone-offset URL encoding
        # that a plain f-string would break.
        resp = await client.get(
            "/api/v1/admin/mcp/usage/summary",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            params={
                "date_from": (datetime.now(UTC) - timedelta(days=400)).isoformat(),
                "date_to": datetime.now(UTC).isoformat(),
            },
        )
        assert resp.status_code == 400
        assert "365" in resp.json()["detail"]

    async def test_from_after_to_rejected(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        now = datetime.now(UTC)
        resp = await client.get(
            "/api/v1/admin/mcp/usage/summary",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            params={
                "date_from": now.isoformat(),
                "date_to": (now - timedelta(days=1)).isoformat(),
            },
        )
        assert resp.status_code == 400


class TestSummary:
    async def test_returns_expected_shape(
        self,
        client: AsyncClient,
        super_admin_token: str,
        db: AsyncSession,
    ) -> None:
        await _seed_rows(db)
        resp = await client.get(
            "/api/v1/admin/mcp/usage/summary",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_events"] == 4
        assert body["unique_users"] == 1  # user_id=1
        # OAuth breakdown is Postgres-JSON only; ``None`` on SQLite signals
        # "not computed" so callers can tell it apart from "no rows".
        assert body["unique_oauth_emails"] is None
        assert body["outcomes"]["success"] == 1
        assert body["outcomes"]["tool_error"] == 1
        assert body["outcomes"]["auth_error"] == 1
        assert body["outcomes"]["origin_rejected"] == 1
        assert body["caller_types"]["bot"] == 2
        assert body["caller_types"]["anonymous"] == 1
        assert body["caller_types"]["user"] == 1


class TestByUser:
    async def test_only_verified_users(
        self,
        client: AsyncClient,
        super_admin_token: str,
        db: AsyncSession,
    ) -> None:
        await _seed_rows(db)
        resp = await client.get(
            "/api/v1/admin/mcp/usage/by_user",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        # Only user_id=1 (bot rows) — anonymous auth failure has no user_id.
        assert len(items) == 1
        assert items[0]["user_id"] == 1
        assert items[0]["total"] == 2
        assert items[0]["success"] == 1
        assert items[0]["tool_error"] == 1


class TestByTool:
    async def test_groups_by_tool_name(
        self,
        client: AsyncClient,
        super_admin_token: str,
        db: AsyncSession,
    ) -> None:
        await _seed_rows(db)
        resp = await client.get(
            "/api/v1/admin/mcp/usage/by_tool",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        assert items[0]["tool_name"] == "list_drivers"
        assert items[0]["total"] == 2
        assert items[0]["success"] == 1
        assert items[0]["tool_error"] == 1


class TestByEmail:
    async def test_sqlite_returns_dialect_flag(
        self,
        client: AsyncClient,
        super_admin_token: str,
    ) -> None:
        # Tests run on SQLite — the metadata->>'email' expression may fail
        # or return nothing.  The endpoint must always return a valid shape.
        resp = await client.get(
            "/api/v1/admin/mcp/usage/by_email",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "dialect_supported" in body
        assert isinstance(body["items"], list)


class TestRecent:
    async def test_filters(
        self,
        client: AsyncClient,
        super_admin_token: str,
        db: AsyncSession,
    ) -> None:
        await _seed_rows(db)
        headers = {"Authorization": f"Bearer {super_admin_token}"}

        # No filter — all four rows.
        resp = await client.get("/api/v1/admin/mcp/usage/recent", headers=headers)
        assert resp.status_code == 200
        assert len(resp.json()["items"]) == 4

        # outcome filter.
        resp = await client.get(
            "/api/v1/admin/mcp/usage/recent?outcome=auth_error", headers=headers
        )
        items = resp.json()["items"]
        assert len(items) == 1
        assert items[0]["outcome"] == "auth_error"

        # caller_type filter.
        resp = await client.get(
            "/api/v1/admin/mcp/usage/recent?caller_type=bot", headers=headers
        )
        items = resp.json()["items"]
        assert len(items) == 2
        assert all(r["caller_type"] == "bot" for r in items)


class TestFilterValidation:
    async def test_bad_outcome_rejected(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        # ``Outcome`` is a Literal so FastAPI returns 422 for unknown values.
        resp = await client.get(
            "/api/v1/admin/mcp/usage/recent?outcome=bogus",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 422

    async def test_bad_caller_type_rejected(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        resp = await client.get(
            "/api/v1/admin/mcp/usage/recent?caller_type=hacker",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 422
