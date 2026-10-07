"""Integration tests for the winter-chains vehicle endpoints.

Covers the settings gate (the feature is off until a carrier opts in), the
bulk tag endpoint's tenant scoping and RBAC, the summary payload that drives
the banner, and the ``has_chains`` list filter.

All routes live under /api/v1/carriers/{client_id}/vehicles.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

BASE = "/api/v1/carriers/{client_id}/vehicles"

# A season that is open all year, so tests never depend on the wall clock.
ALWAYS_OPEN = {
    "state": "CO",
    "start_month": 1,
    "start_day": 1,
    "end_month": 12,
    "end_day": 31,
}

# The same, for a state whose window is advisory rather than statutory.
ALWAYS_OPEN_RECOMMENDED = {**ALWAYS_OPEN, "state": "UT"}


def starting_in(days: int, *, state: str = "CO", length: int = 60) -> dict:
    """A window opening ``days`` from now — pinned to today, not the calendar.

    Only ``enforcement`` is the law's; the dates are the carrier's, so a
    statutory state can be given whatever window a test needs.
    """
    start = datetime.now(UTC).date() + timedelta(days=days)
    end = start + timedelta(days=length)
    return {
        "state": state,
        "start_month": start.month,
        "start_day": start.day,
        "end_month": end.month,
        "end_day": end.day,
    }


def chains_settings(**overrides) -> dict:
    base = {"enabled": True, "applies_to": ["tractor"], "states": [ALWAYS_OPEN]}
    base.update(overrides)
    return {"winter_chains": base}


async def _make_client(db: AsyncSession, usdot: str, name: str, **kwargs) -> Client:
    carrier = Client(name=name, usdot_number=usdot, **kwargs)
    await carrier.save(db)
    return carrier


async def _add_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_vehicle(
    db: AsyncSession,
    client_id: int,
    unit_number: str,
    *,
    vtype: str = "tractor",
    status: str = "active",
    has_chains: bool = False,
    archived: bool = False,
) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        type=vtype,
        status=status,
        has_chains=has_chains,
    )
    if archived:
        vehicle.archived_at = datetime.now(UTC)
        vehicle.status = "inactive"
    await vehicle.save(db)
    return vehicle


async def _make_viewer(
    db: AsyncSession, carrier: Client, admin_user: User, suffix: str
) -> str:
    user = User(
        email=f"chains-viewer{suffix}@test.com",
        first_name="Viewer",
        last_name="User",
        hashed_password=get_password_hash("viewer_password"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name="viewer", actor=admin_user
    )
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )


# ---------------------------------------------------------------------------
# chains-summary
# ---------------------------------------------------------------------------


class TestChainsSummary:
    @pytest.mark.asyncio
    async def test_disabled_carrier_reports_only_disabled(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(db, "CH100001", "Chains Off")
        await _add_membership(db, admin_user, carrier)
        await _make_vehicle(db, carrier.id, "T-1")

        response = await client.get(
            f"{BASE.format(client_id=carrier.id)}/chains-summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["enabled"] is False
        assert body["total"] == 0

    @pytest.mark.asyncio
    async def test_enabled_carrier_reports_coverage(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH100002", "Chains On", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        await _make_vehicle(db, carrier.id, "T-1", has_chains=True)
        await _make_vehicle(db, carrier.id, "T-2")
        await _make_vehicle(db, carrier.id, "T-3", status="inactive")
        await _make_vehicle(db, carrier.id, "TR-1", vtype="trailer")

        response = await client.get(
            f"{BASE.format(client_id=carrier.id)}/chains-summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["enabled"] is True
        assert body["in_season"] is True
        # Only in-service tractors count: T-1 (tagged) + T-2 (untagged).
        assert (body["total"], body["tagged"], body["untagged"]) == (2, 1, 1)
        assert body["states_open"] == ["CO"]
        # Colorado is statutory, so the banner gets the compliance wording.
        assert body["states_required"] == ["CO"]
        assert "$500 fine" in body["enforcement_note"]

    @pytest.mark.asyncio
    async def test_recommended_only_season_is_informational(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A season of advisory states must not claim chains are the law."""
        carrier = await _make_client(
            db,
            "CH100006",
            "Chains Recommended",
            settings=chains_settings(states=[ALWAYS_OPEN_RECOMMENDED]),
        )
        await _add_membership(db, admin_user, carrier)
        await _make_vehicle(db, carrier.id, "T-1")

        response = await client.get(
            f"{BASE.format(client_id=carrier.id)}/chains-summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["in_season"] is True
        assert body["states_open"] == ["UT"]
        assert body["states_required"] == []
        assert body["enforcement_note"] is None

    @pytest.mark.asyncio
    async def test_pre_season_reports_required_states_with_nothing_open(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``states_required`` is not a subset of ``states_open`` before the start.

        Nothing is open yet, so core populates it from the window about to
        open.  For the ~45 pre-season days a banner that renders it as
        "required by law right now" would be wrong — ``in_season`` is the flag
        that separates the two, and ``enforcement_note`` is already tensed.
        """
        carrier = await _make_client(
            db,
            "CH100007",
            "Chains Pre-Season",
            settings=chains_settings(states=[starting_in(10)]),
        )
        await _add_membership(db, admin_user, carrier)
        await _make_vehicle(db, carrier.id, "T-1")

        response = await client.get(
            f"{BASE.format(client_id=carrier.id)}/chains-summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["in_season"] is False
        assert body["pre_season"] is True
        assert body["states_open"] == []
        assert body["states_required"] == ["CO"]
        assert (
            body["enforcement_note"]
            == "Chains become required by law in Colorado ($500 fine)."
        )

    @pytest.mark.asyncio
    async def test_summary_is_tenant_scoped(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH100003", "Chains Mine", settings=chains_settings()
        )
        other = await _make_client(db, "CH100004", "Chains Theirs")
        await _add_membership(db, admin_user, carrier)
        await _make_vehicle(db, carrier.id, "T-1")
        await _make_vehicle(db, other.id, "X-1")
        await _make_vehicle(db, other.id, "X-2")

        response = await client.get(
            f"{BASE.format(client_id=carrier.id)}/chains-summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.json()["total"] == 1


# ---------------------------------------------------------------------------
# POST /chains  (bulk tag)
# ---------------------------------------------------------------------------


class TestBulkChainsTag:
    @pytest.mark.asyncio
    async def test_tag_marks_units_and_stamps_provenance(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH200001", "Bulk Tag", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        v1 = await _make_vehicle(db, carrier.id, "T-1")
        v2 = await _make_vehicle(db, carrier.id, "T-2")

        response = await client.post(
            f"{BASE.format(client_id=carrier.id)}/chains",
            json={
                "vehicle_ids": [v1.id, v2.id],
                "has_chains": True,
                "note": "4 sets, cab box",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["updated"] == 2

        detail = await client.get(
            f"{BASE.format(client_id=carrier.id)}/{v1.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        body = detail.json()
        assert body["has_chains"] is True
        assert body["chains_note"] == "4 sets, cab box"
        assert body["chains_tagged_by"] == admin_user.email

    @pytest.mark.asyncio
    async def test_disabled_feature_rejects_the_tag(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(db, "CH200002", "Bulk Tag Off")
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1")

        response = await client.post(
            f"{BASE.format(client_id=carrier.id)}/chains",
            json={"vehicle_ids": [vehicle.id], "has_chains": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "disabled" in response.json()["detail"].lower()
        await db.refresh(vehicle)
        assert vehicle.has_chains is False

    @pytest.mark.asyncio
    async def test_other_carriers_vehicle_is_never_touched(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Passing a foreign vehicle id must not tag it (IDOR guard)."""
        carrier = await _make_client(
            db, "CH200003", "Bulk Mine", settings=chains_settings()
        )
        other = await _make_client(db, "CH200004", "Bulk Theirs")
        await _add_membership(db, admin_user, carrier)
        mine = await _make_vehicle(db, carrier.id, "T-1")
        theirs = await _make_vehicle(db, other.id, "X-1")

        response = await client.post(
            f"{BASE.format(client_id=carrier.id)}/chains",
            json={"vehicle_ids": [mine.id, theirs.id], "has_chains": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["updated"] == 1
        await db.refresh(theirs)
        assert theirs.has_chains is False

    @pytest.mark.asyncio
    async def test_only_foreign_ids_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH200005", "Bulk None", settings=chains_settings()
        )
        other = await _make_client(db, "CH200006", "Bulk Other")
        await _add_membership(db, admin_user, carrier)
        theirs = await _make_vehicle(db, other.id, "X-1")

        response = await client.post(
            f"{BASE.format(client_id=carrier.id)}/chains",
            json={"vehicle_ids": [theirs.id], "has_chains": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_viewer_cannot_tag(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH200007", "Bulk RBAC", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1")
        viewer_token = await _make_viewer(db, carrier, admin_user, "-bulk")

        response = await client.post(
            f"{BASE.format(client_id=carrier.id)}/chains",
            json={"vehicle_ids": [vehicle.id], "has_chains": True},
            headers={"Authorization": f"Bearer {viewer_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_viewer_can_read_the_summary(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH200008", "Summary RBAC", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        viewer_token = await _make_viewer(db, carrier, admin_user, "-summary")

        response = await client.get(
            f"{BASE.format(client_id=carrier.id)}/chains-summary",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_empty_vehicle_ids_is_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH200009", "Bulk Empty", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"{BASE.format(client_id=carrier.id)}/chains",
            json={"vehicle_ids": [], "has_chains": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_untag_clears_provenance(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH200010", "Bulk Untag", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1", has_chains=True)

        response = await client.post(
            f"{BASE.format(client_id=carrier.id)}/chains",
            json={"vehicle_ids": [vehicle.id], "has_chains": False},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        await db.refresh(vehicle)
        assert vehicle.has_chains is False
        assert vehicle.chains_tagged_at is None
        assert vehicle.chains_note is None


# ---------------------------------------------------------------------------
# PATCH /{vehicle_id} and the list filter
# ---------------------------------------------------------------------------


class TestVehicleChainsPatchAndFilter:
    @pytest.mark.asyncio
    async def test_patch_tags_a_single_unit(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH300001", "Patch Tag", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1")

        response = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{vehicle.id}",
            json={"has_chains": True, "chains_note": "2 sets"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["has_chains"] is True
        assert body["chains_tagged_by"] == admin_user.email
        assert body["chains_note"] == "2 sets"

    @pytest.mark.asyncio
    async def test_patch_untag_clears_the_note(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH300002", "Patch Untag", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1", has_chains=True)

        response = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{vehicle.id}",
            json={"has_chains": False},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["has_chains"] is False
        assert body["chains_tagged_at"] is None
        assert body["chains_note"] is None

    @pytest.mark.asyncio
    async def test_patch_is_rejected_while_disabled(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(db, "CH300003", "Patch Off")
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1")

        response = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{vehicle.id}",
            json={"has_chains": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_unchanged_chain_field_does_not_trip_the_gate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The edit form round-trips every field — a no-op must not 400."""
        carrier = await _make_client(db, "CH300007", "Patch Noop")
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1")

        response = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{vehicle.id}",
            json={"make": "Volvo", "has_chains": False, "chains_note": None},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["make"] == "Volvo"

    @pytest.mark.asyncio
    async def test_unrelated_edit_does_not_restamp_the_tag(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH300008", "Patch Restamp", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1")
        await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{vehicle.id}",
            json={"has_chains": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        await db.refresh(vehicle)
        first_stamp = vehicle.chains_tagged_at

        response = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{vehicle.id}",
            json={"make": "Kenworth", "has_chains": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        await db.refresh(vehicle)
        assert vehicle.chains_tagged_at == first_stamp

    @pytest.mark.asyncio
    async def test_other_patch_fields_still_work_while_disabled(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The chains gate must not block ordinary vehicle edits."""
        carrier = await _make_client(db, "CH300004", "Patch Other")
        await _add_membership(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, "T-1")

        response = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{vehicle.id}",
            json={"make": "Freightliner"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["make"] == "Freightliner"

    @pytest.mark.asyncio
    async def test_list_filters_by_chain_tag(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH300005", "Chain Filter", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        await _make_vehicle(db, carrier.id, "T-1", has_chains=True)
        await _make_vehicle(db, carrier.id, "T-2")

        tagged = await client.get(
            f"{BASE.format(client_id=carrier.id)}/",
            params={"has_chains": "true"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        untagged = await client.get(
            f"{BASE.format(client_id=carrier.id)}/",
            params={"has_chains": "false"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert [v["unit_number"] for v in tagged.json()["items"]] == ["T-1"]
        assert [v["unit_number"] for v in untagged.json()["items"]] == ["T-2"]

    @pytest.mark.asyncio
    async def test_list_item_exposes_the_tag(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client(
            db, "CH300006", "Chain List", settings=chains_settings()
        )
        await _add_membership(db, admin_user, carrier)
        await _make_vehicle(db, carrier.id, "T-1", has_chains=True)

        response = await client.get(
            f"{BASE.format(client_id=carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        item = response.json()["items"][0]
        assert item["has_chains"] is True
        assert "chains_tagged_at" in item
