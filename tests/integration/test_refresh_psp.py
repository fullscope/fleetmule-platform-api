"""Integration tests for POST /{candidate_id}/refresh-psp.

The simplified refresh_psp endpoint no longer issues FMCSA orders — it just
returns the cached PSP data already stored on the candidate, or 400 if no
PSP check has ever been run.
"""

from __future__ import annotations

from datetime import date

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers (mirrored from test_run_psp_attaches_document.py)
# ---------------------------------------------------------------------------


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    """Create a Carrier and establish membership for the given user."""
    carrier = Client(
        name="Refresh PSP Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user, carrier)
    return carrier


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    last_name: str = "TestDriver",
    psp_status: str | None = None,
    psp_order_id: str | None = None,
    psp_result: str | None = None,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Refresh",
        last_name=last_name,
        license_number="DL999000",
        license_state="TX",
        date_of_birth=date(1980, 3, 10),
        status=DriverStatus.screening,
        psp_status=psp_status,
        psp_order_id=psp_order_id,
        psp_result=psp_result,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRefreshPsp:
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/refresh-psp"""

    @pytest.mark.asyncio
    async def test_refresh_psp_returns_cached_data_no_fmcsa_call(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Candidate with existing psp_status — endpoint returns cached data with no FMCSA call."""
        from unittest.mock import MagicMock, patch

        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="RPSP100001"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            last_name="Cached",
            psp_status="clear",
            psp_order_id="CACHED_123",
            psp_result="pass",
        )

        # Patch get_psp_service to a sentinel — if the endpoint calls it the test fails
        mock_psp_factory = MagicMock(
            side_effect=AssertionError("get_psp_service must NOT be called")
        )

        with patch(
            "fleetmule_core.services.psp_service.get_psp_service",
            mock_psp_factory,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["psp_status"] == "clear"
        assert data["psp_order_id"] == "CACHED_123"
        assert data["psp_result"] == "pass"

        # Confirm get_psp_service was never invoked
        mock_psp_factory.assert_not_called()

    @pytest.mark.asyncio
    async def test_refresh_psp_no_prior_order_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Candidate with psp_status=None (no prior PSP run) → 400."""
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="RPSP200001"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            last_name="NoPsp",
            psp_status=None,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-psp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "No PSP check has been run" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_refresh_psp_without_auth_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth header → 401."""
        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="RPSP300001"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            last_name="NoAuth",
            psp_status="clear",
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-psp",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_refresh_psp_without_carrier_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """User without carrier-role assignment → 403 (RBAC v2 carrier-permission check)."""
        from datetime import timedelta

        carrier = await _make_carrier_with_membership(
            db, admin_user, usdot="RPSP400001"
        )
        candidate = await _make_candidate(
            db,
            carrier.id,
            last_name="NoPerm",
            psp_status="clear",
        )

        # Create a plain user with no carrier role — system role "user" does NOT
        # bypass carrier-permission checks.
        unprivileged = User(
            email="noperm_refresh_psp@example.com",
            first_name="No",
            last_name="Perm",
            hashed_password=get_password_hash("pw"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await unprivileged.save(db)
        token = create_access_token(
            token_version=0, subject=unprivileged.id, expires_delta=timedelta(hours=1)
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-psp",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 403
