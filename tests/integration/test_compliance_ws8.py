"""
Integration tests for WS-8 compliance endpoints:
  #6  POST /compliance/inspections        (manual inspection entry + de-dup)
  #8  GET  /compliance/inspections/{id}/csa-impact  (CSA impact detail)
  #9  GET  /compliance/csa-trend          (time-weighted CSA/BASIC trend)
"""

from datetime import UTC, date, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.fmcsa import (
    FmcsaInspection,
    FmcsaViolation,
    ViolationType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers (mirrors test_compliance.py helpers to stay self-contained)
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, usdot: str = "1234567") -> Client:
    c = Client(
        name="WS-8 Test Carrier",
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
    )
    await c.save(db)
    return c


async def _carrier_no_dot(db: AsyncSession) -> Client:
    c = Client(name="No-DOT Carrier", usdot_number="", driver_count=1, vehicle_count=1)
    await c.save(db)
    return c


async def _add_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    """Add UserClientMembership only — no carrier role (403 test helper)."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)


async def _add_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    """Add UserClientMembership + carrier_owner role."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_driver(db: AsyncSession, client_id: int, **kwargs) -> Driver:
    d = Driver(
        client_id=client_id,
        first_name=kwargs.get("first_name", "John"),
        last_name=kwargs.get("last_name", "Doe"),
    )
    await d.save(db)
    return d


async def _make_vehicle(db: AsyncSession, client_id: int, **kwargs) -> Vehicle:
    v = Vehicle(
        client_id=client_id,
        unit_number=kwargs.get("unit_number", "UNIT-001"),
    )
    await v.save(db)
    return v


async def _make_inspection(
    db: AsyncSession, client_id: int, **kwargs
) -> FmcsaInspection:
    defaults: dict = {
        "client_id": client_id,
        "carrier_usdot": "1234567",
        "report_number": "RPT-WS8-001",
        "inspection_date": date(2025, 1, 15),
    }
    defaults.update(kwargs)
    insp = FmcsaInspection(**defaults)
    await insp.save(db)
    return insp


async def _make_violation(
    db: AsyncSession, inspection_id: int, **kwargs
) -> FmcsaViolation:
    defaults: dict = {
        "inspection_id": inspection_id,
        "violation_code": "393.9A",
        "violation_type": ViolationType.vehicle,
        "oos_status": False,
    }
    defaults.update(kwargs)
    v = FmcsaViolation(**defaults)
    await v.save(db)
    return v


# ===========================================================================
# #6 — Manual inspection entry
# ===========================================================================


class TestManualInspectionCreate:
    """POST /api/v1/carriers/{client_id}/compliance/inspections"""

    @pytest.mark.asyncio
    async def test_create_manual_inspection_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates a manual inspection and returns 201 with InspectionRead shape."""
        carrier = await _make_carrier(db, usdot="8810001")
        await _add_owner(db, admin_user, carrier)

        payload = {
            "report_number": "MANUAL-001",
            "inspection_date": "2025-06-15",
            "state": "TX",
            "level": 1,
            "oos_vehicle": False,
            "oos_driver": False,
            "hazmat": False,
        }

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json=payload,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["report_number"] == "MANUAL-001"
        assert data["inspection_date"] == "2025-06-15"
        assert data["state"] == "TX"
        assert data["level"] == 1

    @pytest.mark.asyncio
    async def test_create_manual_inspection_flagged_as_manual(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The created inspection is retrievable via GET and flagged manual in csa-impact."""
        carrier = await _make_carrier(db, usdot="8810002")
        await _add_owner(db, admin_user, carrier)

        payload = {
            "report_number": "MANUAL-FLAG-001",
            "inspection_date": "2025-05-01",
        }

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json=payload,
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create_resp.status_code == 201
        insp_id = create_resp.json()["id"]

        # Verify the CSA impact endpoint reports is_manual=True
        impact_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp_id}/csa-impact",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert impact_resp.status_code == 200
        assert impact_resp.json()["is_manual"] is True

    @pytest.mark.asyncio
    async def test_create_manual_inspection_with_violations(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Violations attached in the payload are created and counts are derived."""
        carrier = await _make_carrier(db, usdot="8810003")
        await _add_owner(db, admin_user, carrier)

        payload = {
            "report_number": "MANUAL-VIOL-001",
            "inspection_date": "2025-04-20",
            "violations": [
                {
                    "violation_code": "392.2",
                    "violation_description": "Speeding",
                    "violation_type": "driver",
                    "oos_status": True,
                    "basic_category": "Unsafe Driving",
                    "severity": 7,
                },
                {
                    "violation_code": "393.9A",
                    "violation_description": "Inoperative brake",
                    "violation_type": "vehicle",
                    "oos_status": False,
                    "basic_category": "Vehicle Maintenance",
                    "severity": 4,
                },
            ],
        }

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json=payload,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["total_violations_count"] == 2
        assert data["driver_violations_count"] == 1
        assert data["vehicle_violations_count"] == 1
        assert data["oos_total"] == 1

    @pytest.mark.asyncio
    async def test_create_manual_inspection_dedup_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a second inspection with the same report_number returns 409."""
        carrier = await _make_carrier(db, usdot="8810004")
        await _add_owner(db, admin_user, carrier)

        payload = {
            "report_number": "MANUAL-DUP-001",
            "inspection_date": "2025-03-01",
        }

        r1 = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json=payload,
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert r1.status_code == 201

        r2 = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json=payload,
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert r2.status_code == 409
        assert "MANUAL-DUP-001" in r2.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_manual_inspection_dedup_against_fmcsa_synced(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """409 is returned even when the existing record was created by FMCSA sync."""
        carrier = await _make_carrier(db, usdot="8810005")
        await _add_owner(db, admin_user, carrier)

        # Simulate an FMCSA-synced inspection (no source=manual in raw_payload)
        await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8810005",
            report_number="FMCSA-SYNCED-001",
            inspection_date=date(2025, 1, 1),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "FMCSA-SYNCED-001",
                "inspection_date": "2025-01-01",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_create_manual_inspection_with_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Links an existing driver and returns driver_name in the response."""
        carrier = await _make_carrier(db, usdot="8810006")
        await _add_owner(db, admin_user, carrier)
        driver = await _make_driver(
            db, carrier.id, first_name="Alice", last_name="Smith"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "MANUAL-DRV-001",
                "inspection_date": "2025-06-01",
                "driver_id": driver.id,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["driver_name"] == "Alice Smith"
        assert data["link_method"] == "manual"
        assert data["linked_at"] is not None

    @pytest.mark.asyncio
    async def test_create_manual_inspection_cross_tenant_driver_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Using a driver from a different carrier returns 404."""
        carrier = await _make_carrier(db, usdot="8810007")
        other = await _make_carrier(db, usdot="8810008")
        await _add_owner(db, admin_user, carrier)
        other_driver = await _make_driver(db, other.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "MANUAL-XTENANT-001",
                "inspection_date": "2025-06-01",
                "driver_id": other_driver.id,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_create_manual_inspection_cross_tenant_vehicle_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Using a vehicle from a different carrier returns 404."""
        carrier = await _make_carrier(db, usdot="8810011")
        other = await _make_carrier(db, usdot="8810012")
        await _add_owner(db, admin_user, carrier)
        other_vehicle = await _make_vehicle(db, other.id, unit_number="UNIT-X-001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "MANUAL-XTENANT-VEH-001",
                "inspection_date": "2025-06-01",
                "vehicle_id": other_vehicle.id,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_create_manual_inspection_no_dot_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 400 when carrier has no DOT number."""
        carrier = await _carrier_no_dot(db)
        await _add_owner(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={"report_number": "MANUAL-NODOT", "inspection_date": "2025-01-01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400
        assert "DOT" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_manual_inspection_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A user without compliance.manage permission gets 403."""
        carrier = await _make_carrier(db, usdot="8810009")
        await _add_membership(db, test_user, carrier)  # no carrier role → 403

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={"report_number": "MANUAL-PERM-001", "inspection_date": "2025-01-01"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code in (403, 401)

    @pytest.mark.asyncio
    async def test_create_manual_inspection_appears_in_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """After creation, the inspection appears in GET /inspections."""
        carrier = await _make_carrier(db, usdot="8810010")
        await _add_owner(db, admin_user, carrier)

        await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={"report_number": "MANUAL-LIST-001", "inspection_date": "2025-06-01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        report_numbers = [r["report_number"] for r in list_resp.json()]
        assert "MANUAL-LIST-001" in report_numbers

    @pytest.mark.asyncio
    async def test_create_manual_inspection_with_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Links an existing vehicle and returns unit number + manual link method."""
        carrier = await _make_carrier(db, usdot="8810013")
        await _add_owner(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, unit_number="TRK-42")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "MANUAL-VEH-001",
                "inspection_date": "2025-06-02",
                "vehicle_id": vehicle.id,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["vehicle_id"] == vehicle.id
        assert data["vehicle_unit_number"] == "TRK-42"
        assert data["link_method"] == "manual"
        assert data["linked_at"] is not None

    @pytest.mark.asyncio
    async def test_create_manual_inspection_marked_source_manual(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The persisted row is tagged raw_payload source=manual for de-dup/CSA."""
        carrier = await _make_carrier(db, usdot="8810014")
        await _add_owner(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={"report_number": "MANUAL-SRC-001", "inspection_date": "2025-06-03"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 201

        db.expire_all()
        insp = await FmcsaInspection.find(db, response.json()["id"])
        assert insp is not None
        assert insp.raw_payload == {"source": "manual"}

    @pytest.mark.asyncio
    async def test_create_manual_inspection_persists_violation_rows(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Supplied violations are persisted and retrievable via GET /violations."""
        carrier = await _make_carrier(db, usdot="8810015")
        await _add_owner(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "MANUAL-VIOLROWS-001",
                "inspection_date": "2025-06-04",
                "violations": [
                    {
                        "violation_code": "392.2",
                        "violation_description": "Speeding",
                        "violation_type": "driver",
                        "oos_status": True,
                        "basic_category": "Unsafe Driving",
                        "severity": 7,
                        "citation_number": "C-100",
                    },
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create_resp.status_code == 201
        insp_id = create_resp.json()["id"]

        viol_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp_id}/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert viol_resp.status_code == 200
        violations = viol_resp.json()
        assert len(violations) == 1
        v = violations[0]
        assert v["violation_code"] == "392.2"
        assert v["violation_type"] == "driver"
        assert v["oos_status"] is True
        assert v["basic_category"] == "Unsafe Driving"
        assert v["severity"] == 7
        assert v["citation_number"] == "C-100"

    @pytest.mark.asyncio
    async def test_create_manual_inspection_duplicate_violation_codes(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Repeated violation codes are disambiguated by sequence_no (no 500)."""
        carrier = await _make_carrier(db, usdot="8810016")
        await _add_owner(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "MANUAL-DUPVIOL-001",
                "inspection_date": "2025-06-05",
                "violations": [
                    {"violation_code": "393.9A", "violation_type": "vehicle"},
                    {"violation_code": "393.9A", "violation_type": "vehicle"},
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create_resp.status_code == 201
        assert create_resp.json()["total_violations_count"] == 2

        viol_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/"
            f"{create_resp.json()['id']}/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert viol_resp.status_code == 200
        assert len(viol_resp.json()) == 2

    @pytest.mark.asyncio
    async def test_create_manual_inspection_persists_optional_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Optional detail fields round-trip through create → GET detail."""
        carrier = await _make_carrier(db, usdot="8810017")
        await _add_owner(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "MANUAL-OPT-001",
                "inspection_date": "2025-06-06",
                "level_description": "Level 1 - Full",
                "vin": "1FUJGLDR0CSBP1234",
                "vehicle_make": "Freightliner",
                "vehicle_type": "Truck Tractor",
                "hazmat": True,
                "oos_vehicle": True,
                "notes": "Entered from paper report.",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create_resp.status_code == 201
        insp_id = create_resp.json()["id"]

        detail_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert detail_resp.status_code == 200
        data = detail_resp.json()
        assert data["level_description"] == "Level 1 - Full"
        assert data["vin"] == "1FUJGLDR0CSBP1234"
        assert data["vehicle_make"] == "Freightliner"
        assert data["vehicle_type"] == "Truck Tractor"
        assert data["hazmat"] is True
        assert data["oos_vehicle"] is True
        assert data["notes"] == "Entered from paper report."


# ===========================================================================
# #8 — Inspection CSA impact detail
# ===========================================================================


class TestInspectionCsaImpact:
    """GET /api/v1/carriers/{client_id}/compliance/inspections/{id}/csa-impact"""

    @pytest.mark.asyncio
    async def test_csa_impact_returns_expected_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns inspection metadata, violations, and affected_basics."""
        carrier = await _make_carrier(db, usdot="8820001")
        await _add_owner(db, admin_user, carrier)

        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8820001",
            report_number="IMPACT-001",
            inspection_date=date(2025, 3, 10),
            state="FL",
            oos_driver=True,
            oos_vehicle=False,
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="395.3A1",
            violation_type=ViolationType.driver,
            oos_status=True,
            basic_category="Hours-of-Service Compliance",
            severity=5,
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="393.9A",
            violation_type=ViolationType.vehicle,
            oos_status=False,
            basic_category="Vehicle Maintenance",
            severity=3,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/csa-impact",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["inspection_id"] == insp.id
        assert data["report_number"] == "IMPACT-001"
        assert data["inspection_date"] == "2025-03-10"
        assert data["state"] == "FL"
        assert data["oos_driver"] is True
        assert data["oos_vehicle"] is False

        # Violations
        assert len(data["violations"]) == 2
        codes = {v["violation_code"] for v in data["violations"]}
        assert codes == {"395.3A1", "393.9A"}

        # BASIC categories
        assert set(data["affected_basics"]) == {
            "Hours-of-Service Compliance",
            "Vehicle Maintenance",
        }

        # OOS indicators
        assert data["has_oos_violation"] is True
        assert data["oos_violation_count"] == 1

        # Not manually entered
        assert data["is_manual"] is False

    @pytest.mark.asyncio
    async def test_csa_impact_includes_driver_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """driver_name is populated when the inspection has a linked driver."""
        carrier = await _make_carrier(db, usdot="8820002")
        await _add_owner(db, admin_user, carrier)
        driver = await _make_driver(db, carrier.id, first_name="Bob", last_name="Jones")
        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8820002",
            report_number="IMPACT-DRV-001",
            inspection_date=date(2025, 4, 1),
            driver_id=driver.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/csa-impact",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["driver_name"] == "Bob Jones"

    @pytest.mark.asyncio
    async def test_csa_impact_empty_violations(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty violations and affected_basics lists when no violations exist."""
        carrier = await _make_carrier(db, usdot="8820003")
        await _add_owner(db, admin_user, carrier)
        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8820003",
            report_number="IMPACT-EMPTY-001",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/csa-impact",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["violations"] == []
        assert data["affected_basics"] == []
        assert data["has_oos_violation"] is False
        assert data["oos_violation_count"] == 0

    @pytest.mark.asyncio
    async def test_csa_impact_manual_flag_from_create(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """is_manual is True for inspections created via POST /compliance/inspections."""
        carrier = await _make_carrier(db, usdot="8820004")
        await _add_owner(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            json={
                "report_number": "IMPACT-MANUAL-001",
                "inspection_date": "2025-05-10",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create_resp.status_code == 201
        insp_id = create_resp.json()["id"]

        impact_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp_id}/csa-impact",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert impact_resp.status_code == 200
        assert impact_resp.json()["is_manual"] is True

    @pytest.mark.asyncio
    async def test_csa_impact_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when inspection does not exist."""
        carrier = await _make_carrier(db, usdot="8820005")
        await _add_owner(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/99999/csa-impact",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_csa_impact_cross_tenant_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when the inspection belongs to a different carrier."""
        carrier = await _make_carrier(db, usdot="8820006")
        other = await _make_carrier(db, usdot="8820007")
        await _add_owner(db, admin_user, carrier)
        insp = await _make_inspection(
            db, other.id, carrier_usdot="8820007", report_number="IMPACT-XTEN-001"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/csa-impact",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_csa_impact_requires_view_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A user without compliance.view permission gets 403."""
        carrier = await _make_carrier(db, usdot="8820008")
        await _add_membership(db, test_user, carrier)  # no carrier role → 403
        insp = await _make_inspection(
            db, carrier.id, carrier_usdot="8820008", report_number="IMPACT-PERM-001"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/csa-impact",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code in (403, 401)

    @pytest.mark.asyncio
    async def test_csa_impact_violation_fields_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """ViolationWithBasic fields are all present in the response."""
        carrier = await _make_carrier(db, usdot="8820009")
        await _add_owner(db, admin_user, carrier)
        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8820009",
            report_number="IMPACT-SCHEMA-001",
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="392.2",
            violation_description="Speed Limit Violation",
            violation_type=ViolationType.driver,
            oos_status=True,
            basic_category="Unsafe Driving",
            severity=7,
            citation_number="TX-12345",
            unit_number="Driver",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/csa-impact",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        v = response.json()["violations"][0]
        assert v["violation_code"] == "392.2"
        assert v["violation_description"] == "Speed Limit Violation"
        assert v["violation_type"] == "driver"
        assert v["oos_status"] is True
        assert v["basic_category"] == "Unsafe Driving"
        assert v["severity"] == 7
        assert v["citation_number"] == "TX-12345"
        assert v["unit_number"] == "Driver"


# ===========================================================================
# #9 — CSA score prediction (time-weighted, 6/9/12-month trend)
# ===========================================================================


class TestCsaTrend:
    """GET /api/v1/carriers/{client_id}/compliance/csa-trend"""

    @pytest.mark.asyncio
    async def test_csa_trend_empty_returns_empty_basics(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty basics list when no violations exist."""
        carrier = await _make_carrier(db, usdot="8830001")
        await _add_owner(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["carrier_id"] == carrier.id
        assert "computed_at" in data
        assert data["basics"] == []

    @pytest.mark.asyncio
    async def test_csa_trend_response_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Response has correct top-level shape with three windows per BASIC."""
        carrier = await _make_carrier(db, usdot="8830002")
        await _add_owner(db, admin_user, carrier)

        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8830002",
            report_number="TREND-SCHEMA-001",
            inspection_date=date.today() - timedelta(days=30),
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="393.9A",
            violation_type=ViolationType.vehicle,
            oos_status=False,
            basic_category="Vehicle Maintenance",
            severity=3,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["carrier_id"] == carrier.id
        assert isinstance(data["basics"], list)
        assert len(data["basics"]) == 1

        basic = data["basics"][0]
        assert basic["basic_category"] == "Vehicle Maintenance"
        assert len(basic["windows"]) == 3

        window_months = {w["window_months"] for w in basic["windows"]}
        assert window_months == {6, 9, 12}

        # Check each window has required fields
        for w in basic["windows"]:
            assert "window_months" in w
            assert "weighted_score" in w
            assert "raw_violation_count" in w
            assert "oos_count" in w
            assert "trend" in w
            assert "projected_score" in w
            assert w["trend"] in ("improving", "stable", "worsening")

    @pytest.mark.asyncio
    async def test_csa_trend_multiple_basics(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Violations from different BASIC categories produce separate trend entries."""
        carrier = await _make_carrier(db, usdot="8830003")
        await _add_owner(db, admin_user, carrier)

        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8830003",
            report_number="TREND-MULTI-001",
            inspection_date=date.today() - timedelta(days=20),
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="392.2",
            violation_type=ViolationType.driver,
            basic_category="Unsafe Driving",
            severity=7,
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="393.9A",
            violation_type=ViolationType.vehicle,
            basic_category="Vehicle Maintenance",
            severity=4,
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="395.3A1",
            violation_type=ViolationType.driver,
            basic_category="Hours-of-Service Compliance",
            severity=5,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        basics = response.json()["basics"]
        categories = {b["basic_category"] for b in basics}
        assert "Unsafe Driving" in categories
        assert "Vehicle Maintenance" in categories
        assert "Hours-of-Service Compliance" in categories

    @pytest.mark.asyncio
    async def test_csa_trend_excludes_old_violations_beyond_12_months(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Violations older than 12 months are excluded from all windows."""
        carrier = await _make_carrier(db, usdot="8830004")
        await _add_owner(db, admin_user, carrier)

        old_date = date.today() - timedelta(days=400)  # >12 months ago
        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8830004",
            report_number="TREND-OLD-001",
            inspection_date=old_date,
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="393.9A",
            violation_type=ViolationType.vehicle,
            basic_category="Vehicle Maintenance",
            severity=3,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        # The old violation should not appear — basics list should be empty
        assert response.json()["basics"] == []

    @pytest.mark.asyncio
    async def test_csa_trend_weighted_score_is_higher_for_recent_violations(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """More recent violations should produce a higher weighted score than older ones."""
        carrier_recent = await _make_carrier(db, usdot="8830005")
        carrier_old = await _make_carrier(db, usdot="8830006")
        await _add_owner(db, admin_user, carrier_recent)
        await _add_owner(db, admin_user, carrier_old)

        recent_date = date.today() - timedelta(days=10)
        old_date = date.today() - timedelta(days=150)

        insp_recent = await _make_inspection(
            db,
            carrier_recent.id,
            carrier_usdot="8830005",
            report_number="TREND-SCORE-RECENT-001",
            inspection_date=recent_date,
        )
        await _make_violation(
            db,
            insp_recent.id,
            violation_code="392.2",
            violation_type=ViolationType.driver,
            basic_category="Unsafe Driving",
            severity=5,
        )

        insp_old = await _make_inspection(
            db,
            carrier_old.id,
            carrier_usdot="8830006",
            report_number="TREND-SCORE-OLD-001",
            inspection_date=old_date,
        )
        await _make_violation(
            db,
            insp_old.id,
            violation_code="392.2",
            violation_type=ViolationType.driver,
            basic_category="Unsafe Driving",
            severity=5,
        )

        resp_recent = await client.get(
            f"/api/v1/carriers/{carrier_recent.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        resp_old = await client.get(
            f"/api/v1/carriers/{carrier_old.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Both should have 1 BASIC
        recent_score = resp_recent.json()["basics"][0]["windows"][0]["weighted_score"]
        old_score = resp_old.json()["basics"][0]["windows"][0]["weighted_score"]

        # Recent violation should have higher weighted score
        assert recent_score > old_score

    @pytest.mark.asyncio
    async def test_csa_trend_oos_count_in_window(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """oos_count correctly reflects the number of OOS violations in each window."""
        carrier = await _make_carrier(db, usdot="8830007")
        await _add_owner(db, admin_user, carrier)

        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8830007",
            report_number="TREND-OOS-001",
            inspection_date=date.today() - timedelta(days=15),
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="393.9A",
            violation_type=ViolationType.vehicle,
            oos_status=True,
            basic_category="Vehicle Maintenance",
            severity=4,
        )
        await _make_violation(
            db,
            insp.id,
            violation_code="393.11",
            violation_type=ViolationType.vehicle,
            oos_status=False,
            basic_category="Vehicle Maintenance",
            severity=2,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        vm_basic = next(
            b
            for b in response.json()["basics"]
            if b["basic_category"] == "Vehicle Maintenance"
        )
        # All three windows should show oos_count=1
        for w in vm_basic["windows"]:
            assert w["oos_count"] == 1

    @pytest.mark.asyncio
    async def test_csa_trend_requires_view_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A user without compliance.view permission gets 403."""
        carrier = await _make_carrier(db, usdot="8830008")
        await _add_membership(db, test_user, carrier)  # no carrier role → 403

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code in (403, 401)

    @pytest.mark.asyncio
    async def test_csa_trend_excludes_other_carrier_violations(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Violations from other carriers are not included in the trend."""
        carrier = await _make_carrier(db, usdot="8830009")
        other = await _make_carrier(db, usdot="8830010")
        await _add_owner(db, admin_user, carrier)

        other_insp = await _make_inspection(
            db,
            other.id,
            carrier_usdot="8830010",
            report_number="TREND-OTHER-001",
            inspection_date=date.today() - timedelta(days=10),
        )
        await _make_violation(
            db,
            other_insp.id,
            violation_code="393.9A",
            violation_type=ViolationType.vehicle,
            basic_category="Vehicle Maintenance",
            severity=5,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["basics"] == []

    @pytest.mark.asyncio
    async def test_csa_trend_sorted_by_category_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Basics in the response are sorted alphabetically by category name."""
        carrier = await _make_carrier(db, usdot="8830011")
        await _add_owner(db, admin_user, carrier)

        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot="8830011",
            report_number="TREND-SORT-001",
            inspection_date=date.today() - timedelta(days=5),
        )
        # Add violations in non-alphabetical order
        for code, cat in [
            ("392.2", "Unsafe Driving"),
            ("393.9A", "Vehicle Maintenance"),
            ("395.3A1", "Hours-of-Service Compliance"),
        ]:
            await _make_violation(
                db,
                insp.id,
                violation_code=code,
                violation_type=ViolationType.driver,
                basic_category=cat,
                severity=3,
            )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/csa-trend",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        categories = [b["basic_category"] for b in response.json()["basics"]]
        assert categories == sorted(categories)
