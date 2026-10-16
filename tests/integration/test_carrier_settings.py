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


async def _give_carrier_access(db: AsyncSession, user: User, carrier: Client) -> None:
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

    @pytest.mark.asyncio
    async def test_patch_settings_cannot_sneak_system_automations_pausable(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """ClientSettingsUpdate has no `system_automations_pausable` field —
        sending it must be silently dropped (extra='ignore'), not sneak the
        automation-policy flag past the dedicated super_admin-only admin
        endpoint."""
        from fleetmule_core.services.compliance_service import (
            system_automations_pausable,
        )

        carrier = await _make_carrier(db, usdot="7800009")
        await _give_carrier_access(db, admin_user, carrier)

        assert system_automations_pausable(carrier) is False

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "system_automations_pausable": True,
                "required_documents": {"driver": ["CDL Front"]},
            },
        )
        assert response.status_code == 200

        await db.refresh(carrier)
        assert system_automations_pausable(carrier) is False


# ---------------------------------------------------------------------------
# Class: required_documents — the deprecated ``candidate`` list (ENG-947)
# ---------------------------------------------------------------------------


class TestRequiredDocumentsCandidateAlias:
    """A candidate is a driver, so there is one list for both. A client built
    when there were two still sends ``candidate``; it is merged into
    ``driver`` and never stored or returned."""

    @staticmethod
    async def _patch(client: AsyncClient, carrier: Client, token: str, lists: dict):
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {token}"},
            json={"required_documents": lists},
        )
        assert response.status_code == 200, response.text
        return response.json()["required_documents"]

    @pytest.mark.asyncio
    async def test_an_old_client_s_add_and_remove_land_on_the_driver_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="7800101")
        await _give_carrier_access(db, admin_user, carrier)
        await self._patch(client, carrier, admin_token, {"driver": ["CDL Front"]})

        # Adding: the old page appends the type to both lists, sending only
        # the lists it changed.
        added = await self._patch(
            client,
            carrier,
            admin_token,
            {"driver": ["CDL Front", "Hazmat"], "candidate": ["Hazmat"]},
        )
        assert added["driver"] == ["CDL Front", "Hazmat"]
        assert "candidate" not in added

        # Removing: it filters both; the candidate list it read was empty.
        removed = await self._patch(
            client, carrier, admin_token, {"driver": ["CDL Front"], "candidate": []}
        )
        assert removed["driver"] == ["CDL Front"]

        await db.refresh(carrier)
        assert "candidate" not in carrier.settings["required_documents"]

    @pytest.mark.asyncio
    async def test_a_candidate_list_alone_joins_the_carrier_s_driver_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from fleetmule_core.constants.required_documents import (
            LEGACY_REQUIRED_DOCUMENTS,
        )

        carrier = await _make_carrier(db, usdot="7800102")
        await _give_carrier_access(db, admin_user, carrier)

        lists = await self._patch(
            client, carrier, admin_token, {"candidate": ["Medical card", "Hazmat"]}
        )

        assert lists["driver"] == [*LEGACY_REQUIRED_DOCUMENTS["driver"], "Hazmat"]

    @pytest.mark.asyncio
    async def test_the_schema_does_not_offer_a_candidate_list(
        self, client: AsyncClient
    ):
        schemas = (await client.get("/openapi.json")).json()["components"]["schemas"]
        shapes = [
            body["properties"]
            for name, body in schemas.items()
            if name.startswith("RequiredDocumentsSettings")
        ]
        assert shapes
        for props in shapes:
            assert "candidate" not in props
            assert "driver" in props


# ---------------------------------------------------------------------------
# Class: PATCH /carriers/{carrier_id}/settings — auto_advance config
# ---------------------------------------------------------------------------


class TestAutoAdvanceSettingsRoundTrip:
    """Tests for auto_advance block within hiring_pipeline settings."""

    @pytest.mark.asyncio
    async def test_patch_auto_advance_enabled_false_roundtrips(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with auto_advance.enabled=False persists and round-trips via GET."""
        carrier = await _make_carrier(db, usdot="7900001")
        await _give_carrier_access(db, admin_user, carrier)

        payload = {
            "steps": [
                {"id": "mvr", "enabled": True, "position": 0},
                {"id": "drug_test", "enabled": True, "position": 1},
            ],
            "enforce_order": True,
            "auto_advance": {"enabled": False},
        }

        patch_resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"hiring_pipeline": payload},
        )
        assert patch_resp.status_code == 200
        data = patch_resp.json()
        aa = data["hiring_pipeline"]["auto_advance"]
        assert aa is not None
        assert aa["enabled"] is False

        # Also verify via GET
        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_resp.status_code == 200
        aa_get = get_resp.json()["hiring_pipeline"]["auto_advance"]
        assert aa_get["enabled"] is False

    @pytest.mark.asyncio
    async def test_patch_auto_advance_with_custom_rules_roundtrips(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with custom rules dict persists and round-trips."""
        carrier = await _make_carrier(db, usdot="7900002")
        await _give_carrier_access(db, admin_user, carrier)

        payload = {
            "steps": [
                {"id": "mvr", "enabled": True, "position": 0},
            ],
            "enforce_order": False,
            "auto_advance": {
                "enabled": True,
                "rules": {"mvr": "offer"},
            },
        }

        patch_resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"hiring_pipeline": payload},
        )
        assert patch_resp.status_code == 200
        aa = patch_resp.json()["hiring_pipeline"]["auto_advance"]
        assert aa["enabled"] is True
        assert aa["rules"] == {"mvr": "offer"}

    @pytest.mark.asyncio
    async def test_patch_auto_advance_invalid_target_stage_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with a rules value that is not a valid DriverStatus returns 422."""
        carrier = await _make_carrier(db, usdot="7900003")
        await _give_carrier_access(db, admin_user, carrier)

        payload = {
            "steps": [{"id": "mvr", "enabled": True, "position": 0}],
            "enforce_order": True,
            "auto_advance": {
                "enabled": True,
                "rules": {"mvr": "not_a_real_stage"},
            },
        }

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"hiring_pipeline": payload},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_patch_auto_advance_omitted_defaults_to_null(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH without auto_advance key leaves it null in the response."""
        carrier = await _make_carrier(db, usdot="7900004")
        await _give_carrier_access(db, admin_user, carrier)

        payload = {
            "steps": [{"id": "mvr", "enabled": True, "position": 0}],
            "enforce_order": True,
        }

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"hiring_pipeline": payload},
        )
        assert resp.status_code == 200
        aa = resp.json()["hiring_pipeline"].get("auto_advance")
        assert aa is None


# ---------------------------------------------------------------------------
# BLOCKER 2 — DriverScoreWeights backward-compatibility
# ---------------------------------------------------------------------------


class TestDriverScoreWeightsBackwardCompat:
    """Regression tests for BLOCKER 2: DriverScoreWeights backward-compat.

    An existing carrier whose stored settings contain the pre-F2 three-weight
    config (samsara_weight, mvr_weight, psp_weight — no roadside_weight) must
    load without raising a validation error.  A brand-new carrier with no
    driver_score_weights key must still get the 60/10/10/20 defaults.
    A full four-weight config must continue to work normally.
    """

    @pytest.mark.asyncio
    async def test_get_settings_old_3weight_config_loads_without_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """BLOCKER 2 regression: old 3-weight stored config (no roadside) loads via GET.

        A carrier whose settings include samsara/mvr/psp but NOT roadside_weight
        (e.g. {'samsara_weight':70,'mvr_weight':15,'psp_weight':15}) must NOT
        cause a 500 — roadside_weight should be back-filled to 0.
        """
        # Directly seed the carrier with a legacy 3-weight config.
        carrier = await _make_carrier(db, usdot="8800001")
        await _give_carrier_access(db, admin_user, carrier)
        carrier.settings = {
            "driver_score_weights": {
                "samsara_weight": 70,
                "mvr_weight": 15,
                "psp_weight": 15,
                # roadside_weight deliberately absent — legacy format
            }
        }
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )
        data = response.json()
        weights = data.get("driver_score_weights")
        assert weights is not None
        # roadside should be back-filled to 0 (not 20) so the sum stays 100
        assert weights["samsara_weight"] == 70
        assert weights["mvr_weight"] == 15
        assert weights["psp_weight"] == 15
        assert weights["roadside_weight"] == 0

    @pytest.mark.asyncio
    async def test_get_settings_no_weights_stored_returns_null(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier with no driver_score_weights key stored returns null (not the defaults).

        The 60/10/10/20 defaults are used only when constructing DriverScoreWeights()
        directly; the GET endpoint returns null when the key is absent from settings.
        """
        carrier = await _make_carrier(db, usdot="8800002")
        await _give_carrier_access(db, admin_user, carrier)
        # No driver_score_weights in settings
        carrier.settings = {}
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data.get("driver_score_weights") is None

    @pytest.mark.asyncio
    async def test_patch_and_get_full_4weight_config_roundtrips(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A full 4-weight config (samsara/mvr/psp/roadside) round-trips correctly."""
        carrier = await _make_carrier(db, usdot="8800003")
        await _give_carrier_access(db, admin_user, carrier)

        weights_payload = {
            "samsara_weight": 60,
            "mvr_weight": 10,
            "psp_weight": 10,
            "roadside_weight": 20,
        }

        patch_resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_score_weights": weights_payload},
        )
        assert patch_resp.status_code == 200, patch_resp.text

        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_resp.status_code == 200
        weights = get_resp.json()["driver_score_weights"]
        assert weights["samsara_weight"] == 60
        assert weights["mvr_weight"] == 10
        assert weights["psp_weight"] == 10
        assert weights["roadside_weight"] == 20

    @pytest.mark.asyncio
    async def test_patch_old_3weight_roundtrips_without_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH a 3-weight config where roadside is absent must return 422 (sum != 100).

        The before-validator only backfills when the input already has other weight
        keys — so a PATCH with 70/15/15 and no roadside sums to 100 and is accepted
        IF roadside is omitted from the payload (backfilled to 0).
        """
        carrier = await _make_carrier(db, usdot="8800004")
        await _give_carrier_access(db, admin_user, carrier)

        # A legacy-style 3-weight PATCH (no roadside_weight): backfilled to 0 → sum=100
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "driver_score_weights": {
                    "samsara_weight": 70,
                    "mvr_weight": 15,
                    "psp_weight": 15,
                    # roadside_weight absent — backfilled to 0
                }
            },
        )
        assert resp.status_code == 200, resp.text
        weights = resp.json()["driver_score_weights"]
        assert weights["roadside_weight"] == 0


# ---------------------------------------------------------------------------
# HIGH 3 — per-carrier weights unit test (DriverScoreWeights schema)
# ---------------------------------------------------------------------------


class TestDriverScoreWeightsSchema:
    """Unit-level tests for the DriverScoreWeights Pydantic schema."""

    def test_default_construction_gives_60_10_10_20(self):
        """DriverScoreWeights() with no args yields the 60/10/10/20 spec defaults."""
        from src.schemas.client import DriverScoreWeights

        w = DriverScoreWeights()
        assert w.samsara_weight == 60
        assert w.mvr_weight == 10
        assert w.psp_weight == 10
        assert w.roadside_weight == 20

    def test_old_3weight_dict_backfills_roadside_to_0(self):
        """Legacy 3-weight stored dict is back-filled with roadside_weight=0."""
        from src.schemas.client import DriverScoreWeights

        w = DriverScoreWeights.model_validate(
            {"samsara_weight": 70, "mvr_weight": 15, "psp_weight": 15}
        )
        assert w.samsara_weight == 70
        assert w.mvr_weight == 15
        assert w.psp_weight == 15
        assert w.roadside_weight == 0  # back-filled

    def test_full_4weight_dict_validates(self):
        """Full 4-weight dict passes validate_weights_sum."""
        from src.schemas.client import DriverScoreWeights

        w = DriverScoreWeights.model_validate(
            {
                "samsara_weight": 60,
                "mvr_weight": 10,
                "psp_weight": 10,
                "roadside_weight": 20,
            }
        )
        assert w.roadside_weight == 20

    def test_invalid_sum_raises(self):
        """A dict where weights sum != 100 raises ValidationError."""
        import pytest
        from pydantic import ValidationError

        from src.schemas.client import DriverScoreWeights

        with pytest.raises(ValidationError, match="sum to 100"):
            DriverScoreWeights.model_validate(
                {
                    "samsara_weight": 70,
                    "mvr_weight": 15,
                    "psp_weight": 15,
                    "roadside_weight": 20,  # sum = 120
                }
            )


# ---------------------------------------------------------------------------
# Class: application_sections — the driver application's sections
# ---------------------------------------------------------------------------


class TestApplicationSections:
    """GET/PATCH ``application_sections``: on/off and order of the sections."""

    @pytest.mark.asyncio
    async def test_unset_reads_as_every_section_in_the_default_order(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="7800101")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        sections = response.json()["application_sections"]["sections"]
        assert sections[0] == {
            "id": "documents",
            "label": "Supporting Documents",
            "enabled": True,
            "locked": True,
            "position": 0,
        }
        assert all(s["enabled"] for s in sections)
        assert len(sections) == 16
        assert {s["id"] for s in sections if not s["locked"]} == {
            "medical",
            "education",
            "legal",
            "military",
            "driving-school",
            "orientation",
        }

    @pytest.mark.asyncio
    async def test_patch_saves_the_order_and_switches(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="7800102")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "application_sections": {
                    "sections": [
                        {"id": "documents", "enabled": True, "position": 0},
                        {"id": "employment", "enabled": True, "position": 1},
                        {"id": "military", "enabled": False, "position": 2},
                    ]
                }
            },
        )

        assert response.status_code == 200
        sections = response.json()["application_sections"]["sections"]
        assert [s["id"] for s in sections[:3]] == [
            "documents",
            "employment",
            "military",
        ]
        assert sections[2]["enabled"] is False
        # Stored normalised: every section, positions 0..n-1.
        await db.refresh(carrier)
        stored = carrier.settings["application_sections"]["sections"]
        assert len(stored) == 16
        assert [s["position"] for s in stored] == list(range(16))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rows",
        [
            [{"id": "license", "enabled": False, "position": 0}],
            [{"id": "nope", "enabled": True, "position": 0}],
            [
                {"id": "legal", "enabled": True, "position": 0},
                {"id": "legal", "enabled": False, "position": 1},
            ],
        ],
    )
    async def test_patch_refuses_what_cannot_be_stored(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        rows: list[dict],
    ):
        carrier = await _make_carrier(db, usdot="7800103")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"application_sections": {"sections": rows}},
        )

        assert response.status_code == 422
        await db.refresh(carrier)
        assert "application_sections" not in (carrier.settings or {})

    @pytest.mark.asyncio
    async def test_null_resets_and_other_settings_stay(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="7800104")
        carrier.settings = {
            "hiring_requirements": {"mvr": "No DUIs"},
            "application_sections": {
                "sections": [{"id": "education", "enabled": False, "position": 1}]
            },
        }
        await carrier.save(db)
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"application_sections": None},
        )

        assert response.status_code == 200
        body = response.json()
        assert all(s["enabled"] for s in body["application_sections"]["sections"])
        assert body["hiring_requirements"] == {"mvr": "No DUIs"}
