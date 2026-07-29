"""Integration tests for the permit-count columns on the vehicle list.

GET /api/v1/carriers/{client_id}/vehicles/ decorates each ``VehicleListItem``
with ``permits_ready`` / ``permits_total``:

* ``permits_total`` = number of active permit portals configured for the carrier
  that can actually produce a permit document (``GET_DOCUMENT`` capability).
* ``permits_ready`` = number of those portals for which the vehicle already has a
  real permit document on file — canonical, ``{permit_type} Permit``, or
  ``{portal display name} Permit`` doc type; a ``permit attempt`` proof does NOT
  count.
* Both are ``None`` only when the carrier has no permit portals configured.

The "permits" column is also server-sortable via the correlated count subquery.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.document import EntityDocument, EntityType
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import PermitType
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(
        name="Permit Count Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_vehicle(
    db: AsyncSession, client_id: int, unit_number: str, vin: str | None = None
) -> Vehicle:
    v = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        type="tractor",
        status="active",
        vin=vin,
    )
    await v.save(db)
    return v


async def _make_config(
    db: AsyncSession,
    client_id: int,
    permit_type: PermitType,
    *,
    is_active: bool = True,
) -> CarrierPermitConfig:
    cfg = CarrierPermitConfig(
        client_id=client_id,
        permit_type=permit_type,
        is_active=is_active,
        config_data={},
    )
    await cfg.save(db)
    return cfg


async def _add_permit_doc(
    db: AsyncSession, client_id: int, vehicle_id: int, document_type: str
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.vehicle,
        entity_id=vehicle_id,
        document_type=document_type,
    )
    await doc.save(db)
    return doc


async def _list_vehicles(
    client: AsyncClient, carrier_id: int, token: str, params: dict | None = None
) -> list[dict]:
    response = await client.get(
        f"/api/v1/carriers/{carrier_id}/vehicles/",
        headers={"Authorization": f"Bearer {token}"},
        params=params or {},
    )
    assert response.status_code == 200, response.text
    return response.json()["items"]


def _by_unit(items: list[dict]) -> dict[str, dict]:
    return {it["unit_number"]: it for it in items}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestVehiclePermitCounts:
    """permits_ready / permits_total on GET /vehicles/."""

    @pytest.mark.asyncio
    async def test_no_permit_config_leaves_counts_none(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No configured portals → both counts None (UI renders nothing)."""
        carrier = await _make_carrier(db, admin_user, "PC000001")
        await _make_vehicle(db, carrier.id, "V-1")

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert len(items) == 1
        assert items[0]["permits_ready"] is None
        assert items[0]["permits_total"] is None

    @pytest.mark.asyncio
    async def test_matched_canonical_doc_counts_toward_ready(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A canonical Kentucky permit doc → 1 ready of the 2 configured portals."""
        carrier = await _make_carrier(db, admin_user, "PC000002")
        await _make_config(db, carrier.id, PermitType.kentucky)
        await _make_config(db, carrier.id, PermitType.oregon)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        await _add_permit_doc(
            db, carrier.id, vehicle.id, "Kentucky weight-distance tax permit"
        )

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 1
        assert items[0]["permits_total"] == 2

    @pytest.mark.asyncio
    async def test_vehicle_without_doc_shows_zero_over_total(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A vehicle with no permit doc still gets a count of 0 / N."""
        carrier = await _make_carrier(db, admin_user, "PC000003")
        await _make_config(db, carrier.id, PermitType.kentucky)
        await _make_config(db, carrier.id, PermitType.oregon)
        await _make_vehicle(db, carrier.id, "V-1")

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 0
        assert items[0]["permits_total"] == 2

    @pytest.mark.asyncio
    async def test_legacy_permit_doctype_form_matches(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The legacy ``{permit_type} Permit`` doc type also counts as ready."""
        carrier = await _make_carrier(db, admin_user, "PC000004")
        await _make_config(db, carrier.id, PermitType.oregon)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        # Legacy naming produced by attach_permit_document: "oregon Permit".
        await _add_permit_doc(db, carrier.id, vehicle.id, "oregon Permit")

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 1
        assert items[0]["permits_total"] == 1

    @pytest.mark.asyncio
    async def test_legacy_portal_display_name_doctype_matches(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``{portal display name} Permit`` docs count as ready too.

        This is the form the permit automation wrote before the canonical
        mapping landed (and the sync-HTTP branch of get_permit_document kept
        writing). Documents stored under it were invisible to the count, so a
        fully-permitted vehicle showed e.g. "4 / 5" forever.
        """
        carrier = await _make_carrier(db, admin_user, "PC000012")
        await _make_config(db, carrier.id, PermitType.kentucky)
        await _make_config(db, carrier.id, PermitType.california_ctc)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        await _add_permit_doc(db, carrier.id, vehicle.id, "Kentucky KYU Permit")
        await _add_permit_doc(db, carrier.id, vehicle.id, "California CTC Permit")

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 2
        assert items[0]["permits_total"] == 2

    @pytest.mark.asyncio
    async def test_portal_display_name_attempt_proof_still_does_not_count(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Accepting "{portal} Permit" must not also accept "{portal} permit
        attempt" — the failure proof is a distinct document."""
        carrier = await _make_carrier(db, admin_user, "PC000013")
        await _make_config(db, carrier.id, PermitType.kentucky)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        await _add_permit_doc(db, carrier.id, vehicle.id, "Kentucky KYU permit attempt")

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 0
        assert items[0]["permits_total"] == 1

    @pytest.mark.asyncio
    async def test_clean_air_certificate_counts_as_ca_ctc_permit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The CA CTC portal is CARB Clean Truck Check, so its certificate is
        routinely filed under the "Clean air emissions certificate" required
        document rather than the canonical name — and must still count."""
        carrier = await _make_carrier(db, admin_user, "PC000015")
        await _make_config(db, carrier.id, PermitType.kentucky)
        await _make_config(db, carrier.id, PermitType.california_ctc)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        await _add_permit_doc(
            db, carrier.id, vehicle.id, "Kentucky weight-distance tax permit"
        )
        await _add_permit_doc(
            db, carrier.id, vehicle.id, "Clean air emissions certificate"
        )

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 2
        assert items[0]["permits_total"] == 2

    @pytest.mark.asyncio
    async def test_clean_air_certificate_does_not_count_without_ctc_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The alias only applies to carriers that configured the CTC portal."""
        carrier = await _make_carrier(db, admin_user, "PC000016")
        await _make_config(db, carrier.id, PermitType.kentucky)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        await _add_permit_doc(
            db, carrier.id, vehicle.id, "Clean air emissions certificate"
        )

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 0
        assert items[0]["permits_total"] == 1

    @pytest.mark.asyncio
    async def test_portal_without_get_document_excluded_from_total(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A config for a portal that can never produce a permit document is
        left out of the denominator, so the column stays reachable."""
        carrier = await _make_carrier(db, admin_user, "PC000014")
        await _make_config(db, carrier.id, PermitType.kentucky)
        # No capabilities in the portal registry — nothing can ever satisfy it.
        await _make_config(db, carrier.id, PermitType.irp)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        await _add_permit_doc(
            db, carrier.id, vehicle.id, "Kentucky weight-distance tax permit"
        )

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 1
        assert items[0]["permits_total"] == 1

    @pytest.mark.asyncio
    async def test_permit_attempt_proof_does_not_count(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A ``permit attempt`` proof is not a real permit → does not count."""
        carrier = await _make_carrier(db, admin_user, "PC000005")
        await _make_config(db, carrier.id, PermitType.kentucky)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        await _add_permit_doc(db, carrier.id, vehicle.id, "Kentucky permit attempt")

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 0
        assert items[0]["permits_total"] == 1

    @pytest.mark.asyncio
    async def test_inactive_config_excluded_from_total(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Only active permit configs count toward the denominator."""
        carrier = await _make_carrier(db, admin_user, "PC000006")
        await _make_config(db, carrier.id, PermitType.kentucky, is_active=True)
        await _make_config(db, carrier.id, PermitType.oregon, is_active=False)
        await _make_vehicle(db, carrier.id, "V-1")

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_total"] == 1

    @pytest.mark.asyncio
    async def test_duplicate_docs_for_same_portal_count_once(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Two permit docs for the same portal still count as a single ready."""
        carrier = await _make_carrier(db, admin_user, "PC000007")
        await _make_config(db, carrier.id, PermitType.kentucky)
        await _make_config(db, carrier.id, PermitType.oregon)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        # Both a canonical and a legacy-form Kentucky doc — same portal.
        await _add_permit_doc(
            db, carrier.id, vehicle.id, "Kentucky weight-distance tax permit"
        )
        await _add_permit_doc(db, carrier.id, vehicle.id, "kentucky Permit")

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 1
        assert items[0]["permits_total"] == 2

    @pytest.mark.asyncio
    async def test_doc_for_unconfigured_portal_does_not_count(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A permit doc for a portal that isn't configured is ignored."""
        carrier = await _make_carrier(db, admin_user, "PC000008")
        await _make_config(db, carrier.id, PermitType.kentucky)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        # Oregon doc, but only Kentucky is configured.
        await _add_permit_doc(
            db, carrier.id, vehicle.id, "Oregon weight-mile tax permit"
        )

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 0
        assert items[0]["permits_total"] == 1

    @pytest.mark.asyncio
    async def test_counts_are_per_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Each vehicle gets its own ready count; the total is shared."""
        carrier = await _make_carrier(db, admin_user, "PC000009")
        await _make_config(db, carrier.id, PermitType.kentucky)
        await _make_config(db, carrier.id, PermitType.oregon)
        v1 = await _make_vehicle(db, carrier.id, "HAS-BOTH")
        await _make_vehicle(db, carrier.id, "HAS-NONE")
        await _add_permit_doc(
            db, carrier.id, v1.id, "Kentucky weight-distance tax permit"
        )
        await _add_permit_doc(db, carrier.id, v1.id, "Oregon weight-mile tax permit")

        by_unit = _by_unit(await _list_vehicles(client, carrier.id, admin_token))
        assert by_unit["HAS-BOTH"]["permits_ready"] == 2
        assert by_unit["HAS-BOTH"]["permits_total"] == 2
        assert by_unit["HAS-NONE"]["permits_ready"] == 0
        assert by_unit["HAS-NONE"]["permits_total"] == 2

    @pytest.mark.asyncio
    async def test_permit_doc_on_other_vehicle_does_not_leak(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A driver-entity document must not be counted as a vehicle permit."""
        carrier = await _make_carrier(db, admin_user, "PC000010")
        await _make_config(db, carrier.id, PermitType.kentucky)
        vehicle = await _make_vehicle(db, carrier.id, "V-1")
        # A doc of the right type but attached to a DRIVER entity, not a vehicle.
        driver_doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.driver,
            entity_id=vehicle.id,
            document_type="Kentucky weight-distance tax permit",
        )
        await driver_doc.save(db)

        items = await _list_vehicles(client, carrier.id, admin_token)
        assert items[0]["permits_ready"] == 0

    @pytest.mark.asyncio
    async def test_sort_by_permits_orders_by_ready_count(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """?sort_by=permits exercises the correlated count subquery ORDER BY."""
        carrier = await _make_carrier(db, admin_user, "PC000011")
        await _make_config(db, carrier.id, PermitType.kentucky)
        await _make_config(db, carrier.id, PermitType.oregon)
        await _make_vehicle(db, carrier.id, "NONE")
        v_one = await _make_vehicle(db, carrier.id, "ONE")
        v_two = await _make_vehicle(db, carrier.id, "TWO")
        await _add_permit_doc(
            db, carrier.id, v_one.id, "Kentucky weight-distance tax permit"
        )
        await _add_permit_doc(
            db, carrier.id, v_two.id, "Kentucky weight-distance tax permit"
        )
        await _add_permit_doc(db, carrier.id, v_two.id, "Oregon weight-mile tax permit")

        items = await _list_vehicles(
            client,
            carrier.id,
            admin_token,
            params={"sort_by": "permits", "sort_order": "desc"},
        )
        units_in_order = [it["unit_number"] for it in items]
        # Most permits first (TWO=2, ONE=1, NONE=0).
        assert units_in_order == ["TWO", "ONE", "NONE"]
