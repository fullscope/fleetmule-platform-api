"""Integration tests for the admin permit-portal health-check endpoints (R2).

Covers:
- RBAC: unauthenticated → 401; unpermissioned (``manager``) → 403;
  ``admin``/``super_admin`` (both hold ``system.permits.health.read``) → 200.
- ``GET /admin/permit-health`` latest-per-portal + ``last_ok_at`` aggregation.
- ``GET /admin/permit-health/{portal}`` history, most-recent-first, respects
  ``limit``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fleetmule_core.models.permit_health import PermitPortalHealthCheck
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession


async def _row(
    db: AsyncSession,
    *,
    portal: str,
    status: str,
    checked_at: datetime,
    carrier_id: int | None = None,
) -> PermitPortalHealthCheck:
    row = PermitPortalHealthCheck(
        portal=portal,
        status=status,
        checks={"login": {"ok": status == "ok"}},
        carrier_id=carrier_id,
        checked_at=checked_at,
    )
    await row.save(db)
    return row


class TestPermissions:
    async def test_latest_unauthenticated_401(self, client: AsyncClient) -> None:
        resp = await client.get("/api/v1/admin/permit-health")
        assert resp.status_code == 401

    async def test_latest_manager_forbidden(
        self, client: AsyncClient, test_token: str
    ) -> None:
        # test_user is a manager — no system.permits.health.read grant.
        resp = await client.get(
            "/api/v1/admin/permit-health",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 403

    async def test_latest_admin_ok(self, client: AsyncClient, admin_token: str) -> None:
        resp = await client.get(
            "/api/v1/admin/permit-health",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200

    async def test_latest_super_admin_ok(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        resp = await client.get(
            "/api/v1/admin/permit-health",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200

    async def test_history_unauthenticated_401(self, client: AsyncClient) -> None:
        resp = await client.get("/api/v1/admin/permit-health/oregon")
        assert resp.status_code == 401

    async def test_history_manager_forbidden(
        self, client: AsyncClient, test_token: str
    ) -> None:
        resp = await client.get(
            "/api/v1/admin/permit-health/oregon",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 403

    async def test_history_super_admin_ok(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        resp = await client.get(
            "/api/v1/admin/permit-health/oregon",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200


class TestLatestPerPortal:
    async def test_never_checked_portal_has_null_latest_and_last_ok(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        resp = await client.get(
            "/api/v1/admin/permit-health",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        portals = {item["portal"]: item for item in body["items"]}
        assert "kentucky" in portals
        assert portals["kentucky"]["latest"] is None
        assert portals["kentucky"]["last_ok_at"] is None

    async def test_returns_the_most_recent_row_and_last_ok_at(
        self, client: AsyncClient, db: AsyncSession, super_admin_token: str
    ) -> None:
        now = datetime.now(UTC)
        await _row(
            db,
            portal="oregon",
            status="ok",
            checked_at=now - timedelta(hours=12),
            carrier_id=1,
        )
        latest_failed = await _row(
            db,
            portal="oregon",
            status="failed",
            checked_at=now - timedelta(hours=1),
            carrier_id=1,
        )

        resp = await client.get(
            "/api/v1/admin/permit-health",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200
        portals = {item["portal"]: item for item in resp.json()["items"]}
        oregon = portals["oregon"]
        assert oregon["latest"]["id"] == latest_failed.id
        assert oregon["latest"]["status"] == "failed"
        # last_ok_at reflects the earlier `ok` row, not the latest (failed) one.
        assert oregon["last_ok_at"] is not None

    async def test_live_portals_are_all_present_even_without_rows(
        self, client: AsyncClient, super_admin_token: str
    ) -> None:
        resp = await client.get(
            "/api/v1/admin/permit-health",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200
        portals = {item["portal"] for item in resp.json()["items"]}
        assert portals == {
            "oregon",
            "kentucky",
            "new_york",
            "new_mexico",
            "california_ctc",
        }


class TestPortalHistory:
    async def test_returns_most_recent_first_and_respects_limit(
        self, client: AsyncClient, db: AsyncSession, super_admin_token: str
    ) -> None:
        now = datetime.now(UTC)
        rows = [
            await _row(
                db,
                portal="kentucky",
                status="ok",
                checked_at=now - timedelta(hours=i),
                carrier_id=2,
            )
            for i in range(5)
        ]

        resp = await client.get(
            "/api/v1/admin/permit-health/kentucky",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            params={"limit": 3},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["portal"] == "kentucky"
        assert len(body["items"]) == 3
        # rows[0] has the most recent checked_at (i=0 -> smallest offset).
        assert body["items"][0]["id"] == rows[0].id

    async def test_only_returns_rows_for_the_requested_portal(
        self, client: AsyncClient, db: AsyncSession, super_admin_token: str
    ) -> None:
        now = datetime.now(UTC)
        await _row(db, portal="oregon", status="ok", checked_at=now, carrier_id=3)
        await _row(db, portal="new_york", status="ok", checked_at=now, carrier_id=3)

        resp = await client.get(
            "/api/v1/admin/permit-health/oregon",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert all(item["portal"] == "oregon" for item in body["items"])
