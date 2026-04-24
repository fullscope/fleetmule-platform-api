"""Integration tests for hiring pipeline settings endpoints.

Covers GET /api/v1/carriers/{carrier_id}/settings and
PATCH /api/v1/carriers/{carrier_id}/settings focusing on the
``hiring_pipeline`` field introduced in the pipeline-config feature.

Admin users (system role='admin') bypass all carrier-permission checks,
so all tests here use the ``admin_token`` fixture.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession,
    *,
    usdot: str,
    name: str = "Test Co",
) -> Client:
    """Create and persist a minimal carrier for use in a single test."""
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _give_carrier_access(
    db: AsyncSession, user: User, carrier: Client
) -> None:
    """Assign carrier_owner role to *user* on *carrier*."""
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


# ---------------------------------------------------------------------------
# Class: GET /carriers/{carrier_id}/settings — hiring_pipeline field
# ---------------------------------------------------------------------------


class TestCarrierSettingsAuth:
    """Auth / permission boundary tests for carrier settings endpoints."""

    @pytest.mark.asyncio
    async def test_get_settings_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """GET settings without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="7810001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_patch_settings_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """PATCH settings without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="7810002")
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            json={"hiring_pipeline": None},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_settings_unpermissioned_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """GET settings with a user lacking settings.view returns 403.

        test_user has system_role=manager which does NOT bypass
        carrier permission checks; no carrier role membership is seeded,
        so the permission gate should deny access.
        """
        carrier = await _make_carrier(db, usdot="7810003")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_patch_settings_unpermissioned_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """PATCH settings with a user lacking settings.manage returns 403."""
        carrier = await _make_carrier(db, usdot="7810004")
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"hiring_pipeline": None},
        )
        assert response.status_code == 403


class TestCarrierSettingsGet:
    """GET /api/v1/carriers/{carrier_id}/settings — hiring_pipeline field."""

    @pytest.mark.asyncio
    async def test_get_settings_returns_null_pipeline_when_unset(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET settings on a carrier with no settings returns hiring_pipeline: null."""
        carrier = await _make_carrier(db, usdot="7800001")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["hiring_pipeline"] is None

    @pytest.mark.asyncio
    async def test_get_settings_returns_saved_pipeline(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """After PATCH, GET returns the saved hiring_pipeline config."""
        carrier = await _make_carrier(db, usdot="7800002")
        await _give_carrier_access(db, admin_user, carrier)

        pipeline_payload = {
            "steps": [
                {"id": "cdl_review", "enabled": True, "position": 0},
                {"id": "mvr", "enabled": True, "position": 1},
                {"id": "drug_test", "enabled": False, "position": 2},
            ],
            "enforce_order": True,
        }

        # Save the pipeline via PATCH.
        patch_response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"hiring_pipeline": pipeline_payload},
        )
        assert patch_response.status_code == 200

        # Verify GET returns the same config.
        get_response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert get_response.status_code == 200
        data = get_response.json()
        assert data["hiring_pipeline"] is not None
        assert len(data["hiring_pipeline"]["steps"]) == 3
        step_ids = [s["id"] for s in data["hiring_pipeline"]["steps"]]
        assert "cdl_review" in step_ids
        assert "mvr" in step_ids
        assert "drug_test" in step_ids
        assert data["hiring_pipeline"]["enforce_order"] is True


# ---------------------------------------------------------------------------
# Class: PATCH /carriers/{carrier_id}/settings — hiring_pipeline field
# ---------------------------------------------------------------------------


class TestCarrierSettingsPipelinePatch:
    """PATCH /api/v1/carriers/{carrier_id}/settings — hiring_pipeline field."""

    @pytest.mark.asyncio
    async def test_patch_valid_pipeline_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with a valid 3-step pipeline config returns 200 with the saved steps."""
        carrier = await _make_carrier(db, usdot="7800003")
        await _give_carrier_access(db, admin_user, carrier)

        pipeline_payload = {
            "steps": [
                {"id": "cdl_review", "enabled": True, "position": 0},
                {"id": "background", "enabled": True, "position": 1},
                {"id": "orientation", "enabled": True, "position": 2},
            ],
            "enforce_order": False,
        }

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"hiring_pipeline": pipeline_payload},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["hiring_pipeline"] is not None
        assert len(data["hiring_pipeline"]["steps"]) == 3
        assert data["hiring_pipeline"]["enforce_order"] is False
        step_ids = {s["id"] for s in data["hiring_pipeline"]["steps"]}
        assert step_ids == {"cdl_review", "background", "orientation"}

    @pytest.mark.asyncio
    async def test_patch_pipeline_clear_with_null(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH hiring_pipeline: null clears the pipeline config."""
        carrier = await _make_carrier(db, usdot="7800004")
        await _give_carrier_access(db, admin_user, carrier)

        # First save a pipeline.
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "cdl_review", "enabled": True, "position": 0},
                    ],
                    "enforce_order": True,
                }
            },
        )

        # Now clear it.
        clear_response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"hiring_pipeline": None},
        )

        assert clear_response.status_code == 200
        data = clear_response.json()
        assert data["hiring_pipeline"] is None

        # Confirm GET also returns null.
        get_response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_response.status_code == 200
        assert get_response.json()["hiring_pipeline"] is None

    @pytest.mark.asyncio
    async def test_patch_rejects_unknown_step_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with an unknown step ID returns 422 Unprocessable Entity."""
        carrier = await _make_carrier(db, usdot="7800005")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "hiring_pipeline": {
                    "steps": [{"id": "bogus", "enabled": True, "position": 0}],
                    "enforce_order": True,
                }
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_patch_rejects_duplicate_step_ids(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with two steps sharing the same ID returns 422."""
        carrier = await _make_carrier(db, usdot="7800006")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "cdl_review", "enabled": True, "position": 0},
                        {"id": "cdl_review", "enabled": False, "position": 1},
                    ],
                    "enforce_order": True,
                }
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_patch_rejects_duplicate_positions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with two steps sharing the same position returns 422."""
        carrier = await _make_carrier(db, usdot="7800007")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "cdl_review", "enabled": True, "position": 0},
                        {"id": "mvr", "enabled": True, "position": 0},
                    ],
                    "enforce_order": True,
                }
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_patch_pipeline_preserves_other_settings(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with pipeline only does not clobber existing required_documents."""
        carrier = await _make_carrier(db, usdot="7800008")
        await _give_carrier_access(db, admin_user, carrier)

        # First set required_documents.
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"required_documents": {"driver": ["CDL Front", "Medical Card"]}},
        )

        # Then PATCH only the hiring_pipeline.
        pipeline_response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "psp", "enabled": True, "position": 0},
                        {"id": "contracts", "enabled": True, "position": 1},
                    ],
                    "enforce_order": True,
                }
            },
        )

        assert pipeline_response.status_code == 200
        data = pipeline_response.json()

        # required_documents must still be intact.
        assert data["required_documents"] is not None
        assert data["required_documents"]["driver"] == ["CDL Front", "Medical Card"]

        # hiring_pipeline must be set.
        assert data["hiring_pipeline"] is not None
        step_ids = {s["id"] for s in data["hiring_pipeline"]["steps"]}
        assert step_ids == {"psp", "contracts"}
