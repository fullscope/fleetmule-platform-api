"""
Integration tests for Vehicle CRUD endpoints under carriers.

Covers: list, create, get detail, update, archive, restore, assign driver,
unassign driver — all routed under /api/v1/carriers/{client_id}/vehicles.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    LifecycleStage,
    Vehicle,
    VehicleAssignment,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client(db: AsyncSession, usdot: str, name: str) -> Client:
    c = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await c.save(db)
    return c


async def _add_membership(db: AsyncSession, user: User, client: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=client.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=client)


async def _make_vehicle(
    db: AsyncSession,
    client_id: int,
    unit_number: str = "UNIT-1",
    vin: str | None = None,
    archived: bool = False,
) -> Vehicle:
    v = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        type="tractor",
        status="active",
        vin=vin,
    )
    if archived:
        v.archived_at = datetime.now(UTC)
        v.archived_reason = "test archive"
        v.status = "inactive"
    await v.save(db)
    return v


async def _make_driver(
    db: AsyncSession, client_id: int, first_name: str = "Test", email: str = "d@x.com"
) -> Driver:
    d = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name="Driver",
        email=email,
        status="active",
        driver_type="company",
        lifecycle_stage=LifecycleStage.active,
    )
    await d.save(db)
    return d


# ---------------------------------------------------------------------------
# TestVehiclesListEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesListEndpoint:
    """GET /api/v1/carriers/{client_id}/vehicles/"""

    @pytest.mark.asyncio
    async def test_list_vehicles_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns vehicles belonging to the client."""
        tc = await _make_client(db, "VL111111", "List Vehicles Happy")
        await _add_membership(db, admin_user, tc)
        await _make_vehicle(db, tc.id, "T-001")
        await _make_vehicle(db, tc.id, "T-002")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        unit_numbers = [v["unit_number"] for v in data["items"]]
        assert "T-001" in unit_numbers
        assert "T-002" in unit_numbers

    @pytest.mark.asyncio
    async def test_list_vehicles_pagination(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Pagination params limit the result set (uses fastapi_pagination size/page)."""
        tc = await _make_client(db, "VL222222", "List Vehicles Pagination")
        await _add_membership(db, admin_user, tc)
        for i in range(5):
            await _make_vehicle(db, tc.id, f"PAG-{i}")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"size": 2, "page": 1},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        assert data["total"] >= 5

    @pytest.mark.asyncio
    async def test_list_vehicles_tenant_isolation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicles from another client do not appear in the list.

        Admin can access any client, so we verify that the list for client A
        does not contain vehicles created under client B even though the admin
        could also access client B.
        """
        tc_a = await _make_client(db, "VL333333", "TenantA")
        tc_b = await _make_client(db, "VL444444", "TenantB")
        await _add_membership(db, admin_user, tc_a)

        await _make_vehicle(db, tc_a.id, "TENANT-A-1")
        await _make_vehicle(db, tc_b.id, "TENANT-B-1")

        response = await client.get(
            f"/api/v1/carriers/{tc_a.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        unit_numbers = [v["unit_number"] for v in response.json()["items"]]
        assert "TENANT-A-1" in unit_numbers
        assert "TENANT-B-1" not in unit_numbers

    @pytest.mark.asyncio
    async def test_list_vehicles_default_excludes_archived(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Default listing must not include archived vehicles."""
        tc = await _make_client(db, "VL555555", "Archived Exclusion")
        await _add_membership(db, admin_user, tc)
        await _make_vehicle(db, tc.id, "ACTIVE-V")
        await _make_vehicle(db, tc.id, "ARCH-V", archived=True)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        unit_numbers = [v["unit_number"] for v in response.json()["items"]]
        assert "ACTIVE-V" in unit_numbers
        assert "ARCH-V" not in unit_numbers

    @pytest.mark.asyncio
    async def test_list_vehicles_includes_current_driver_when_assigned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List endpoint populates current_driver for vehicles with an active primary assignment."""
        tc = await _make_client(db, "VL666666", "List With Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DRV-V001")
        driver = await _make_driver(db, tc.id, "CurrentDriver", "curdrv@example.com")

        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        matched = [v for v in items if v["unit_number"] == "DRV-V001"]
        assert len(matched) == 1
        current_driver = matched[0]["current_driver"]
        assert current_driver is not None
        assert current_driver["id"] == driver.id
        assert current_driver["first_name"] == "CurrentDriver"
        # No co-driver assigned — field must be null
        assert matched[0]["co_driver"] is None

    @pytest.mark.asyncio
    async def test_list_vehicles_includes_co_driver_when_both_assigned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List endpoint populates both current_driver and co_driver when both roles are active."""
        tc = await _make_client(db, "VL888888", "List With Co-Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "CODRV-V001")
        primary = await _make_driver(db, tc.id, "PrimaryDriver", "primary@example.com")
        co = await _make_driver(db, tc.id, "CoDriver", "co@example.com")

        primary_assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=primary.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await primary_assignment.save(db)

        co_assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=co.id,
            client_id=tc.id,
            role=AssignmentRole.co_driver,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await co_assignment.save(db)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        matched = [v for v in items if v["unit_number"] == "CODRV-V001"]
        assert len(matched) == 1
        vehicle_item = matched[0]

        current_driver = vehicle_item["current_driver"]
        assert current_driver is not None
        assert current_driver["id"] == primary.id
        assert current_driver["first_name"] == "PrimaryDriver"
        assert current_driver["last_name"] == "Driver"

        co_driver = vehicle_item["co_driver"]
        assert co_driver is not None
        assert co_driver["id"] == co.id
        assert co_driver["first_name"] == "CoDriver"
        assert co_driver["last_name"] == "Driver"

    @pytest.mark.asyncio
    async def test_list_vehicles_current_driver_null_when_unassigned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List endpoint returns current_driver as null for vehicles with no active primary assignment."""
        tc = await _make_client(db, "VL777777", "List No Driver")
        await _add_membership(db, admin_user, tc)
        await _make_vehicle(db, tc.id, "NODRV-V001")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        matched = [v for v in items if v["unit_number"] == "NODRV-V001"]
        assert len(matched) == 1
        assert matched[0]["current_driver"] is None

    @pytest.mark.asyncio
    async def test_list_vehicles_with_active_driver_floats_to_top(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SUP-19: vehicles with an active driver assignment sort ahead of
        unassigned vehicles, even when the assigned vehicle is OLDER than the
        unassigned one.

        NOTE: the original version of this test created the unassigned
        vehicle first and the assigned vehicle second. Since the default
        sort_order is "desc" and the default tiebreaker column is
        created_at, that setup passed regardless of whether the
        has_active_driver ordering was applied at all -- created_at DESC
        alone already puts the more-recently-created (assigned) vehicle on
        top, so the assertion was a false positive that couldn't catch a
        regression. This version creates the assigned vehicle FIRST (older)
        so the assertion can only pass if has_active_driver genuinely
        outranks created_at.
        """
        tc = await _make_client(db, "VL999999", "Driver Floats Top")
        await _add_membership(db, admin_user, tc)

        assigned = await _make_vehicle(db, tc.id, "HAS-DRIVER")
        driver = await _make_driver(db, tc.id, "FloatDriver", "float@example.com")
        assignment = VehicleAssignment(
            vehicle_id=assigned.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        # Created AFTER the assigned vehicle, so it is newer -- under a bare
        # created_at DESC sort it would rank first. It must NOT.
        await _make_vehicle(db, tc.id, "NO-DRIVER")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        unit_numbers = [v["unit_number"] for v in response.json()["items"]]
        assert unit_numbers.index("HAS-DRIVER") < unit_numbers.index("NO-DRIVER")

    @pytest.mark.asyncio
    async def test_list_vehicles_older_assigned_floats_above_newer_unassigned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Reproduces the QA-reported repro shape directly: an older,
        currently-assigned truck (T-AL-1006 w/ a driver) must float above
        newer, unassigned trucks (QA-TEST-001/002) created after it -- even
        though the unassigned trucks are more recent and would otherwise
        win under the default created_at DESC sort."""
        tc = await _make_client(db, "VLQAREPRO", "QA Repro Order")
        await _add_membership(db, admin_user, tc)

        assigned = await _make_vehicle(db, tc.id, "T-AL-1006")
        driver = await _make_driver(db, tc.id, "Jennifer", "jennifer@example.com")
        assignment = VehicleAssignment(
            vehicle_id=assigned.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        await _make_vehicle(db, tc.id, "QA-TEST-001")
        await _make_vehicle(db, tc.id, "QA-TEST-002")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        unit_numbers = [v["unit_number"] for v in items]
        assert unit_numbers.index("T-AL-1006") < unit_numbers.index("QA-TEST-001")
        assert unit_numbers.index("T-AL-1006") < unit_numbers.index("QA-TEST-002")


# ---------------------------------------------------------------------------
# TestVehiclesCreateEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesCreateEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/"""

    @pytest.mark.asyncio
    async def test_create_vehicle_happy_path(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Admin can create a vehicle and gets the created resource back."""
        tc = await _make_client(db, "VC111111", "Create Vehicle Happy")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "unit_number": "NEW-001",
                "vin": "1FTFW1ET0EKE12345",
                "type": "tractor",
                "status": "active",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["unit_number"] == "NEW-001"
        assert data["vin"] == "1FTFW1ET0EKE12345"
        assert data["client_id"] == tc.id

    @pytest.mark.asyncio
    async def test_create_vehicle_missing_unit_number_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """unit_number is required; omitting it must return 422."""
        tc = await _make_client(db, "VC222222", "Create Vehicle Validation")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "NOUNITNUMBER12345"},
        )

        assert response.status_code == 422


# ---------------------------------------------------------------------------
# TestVehiclesGetEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesGetEndpoint:
    """GET /api/v1/carriers/{client_id}/vehicles/{vehicle_id}"""

    @pytest.mark.asyncio
    async def test_get_vehicle_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Fetching an existing vehicle returns the full resource."""
        tc = await _make_client(db, "VG111111", "Get Vehicle Happy")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "GET-001", vin="GETVIN0000000001")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == vehicle.id
        assert data["unit_number"] == "GET-001"
        assert data["vin"] == "GETVIN0000000001"

    @pytest.mark.asyncio
    async def test_get_vehicle_other_tenant_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A vehicle that belongs to client B, looked up under client A, must return 404."""
        tc_a = await _make_client(db, "VG222222", "GetA")
        tc_b = await _make_client(db, "VG333333", "GetB")
        await _add_membership(db, admin_user, tc_a)

        vehicle_b = await _make_vehicle(db, tc_b.id, "OTHER-GET-001")

        # Admin can access tc_a, but vehicle_b belongs to tc_b — VehicleDep rejects it
        response = await client.get(
            f"/api/v1/carriers/{tc_a.id}/vehicles/{vehicle_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_vehicle_detail_with_legacy_null_driver_fields_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Bug #5 regression: vehicle whose fleet_service returns a driver dict with
        legacy NULL values for contact_attempts, application_progress, and
        lifecycle_stage must still return 200, not an unhandled exception that
        strips CORS headers.

        Older production rows (e.g. IDs 1173-1176) were created before defaults
        were enforced on those DB columns. In Postgres (unlike SQLite), NOT NULL
        constraints added by a later migration leave pre-existing rows as NULL
        until a backfill migration is run. DriverRead previously declared those
        fields as bare ``int`` / ``LifecycleStage`` with no Python default, so
        Pydantic raised a ValidationError during response serialization. That
        exception escaped the handler (which had no try/except) and bypassed
        CORSMiddleware, producing ``net::ERR_FAILED`` in the browser.

        We simulate the Postgres-only NULL scenario via a mock that bypasses
        the SQLite NOT NULL constraint (which prevents raw-SQL NULL injection
        in the test database).
        """
        from unittest.mock import AsyncMock, patch

        tc = await _make_client(db, "VG444444", "Get Legacy Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "LEGACY-001")

        # Build a response_data dict that mimics what get_vehicle_with_current_driver
        # would return for a legacy row with NULL in the formerly non-optional fields.
        legacy_driver_dict = {
            "id": 9999,
            "client_id": tc.id,
            "first_name": "Legacy",
            "last_name": "Driver",
            "email": "legacy@example.com",
            "status": "active",
            "driver_type": "company",
            # These were non-optional fields with no default in DriverRead — NULL
            # in old Postgres rows caused a Pydantic ValidationError.
            "contact_attempts": None,
            "application_progress": None,
            "lifecycle_stage": None,
            # All other DriverRead fields that need defaults
            "has_password": False,
            "middle_name": None,
            "phone": None,
            "license_number": None,
            "license_state": None,
            "license_class": None,
            "license_expiry": None,
            "date_of_birth": None,
            "date_of_hire": None,
            "notes": None,
            "emergency_contact": None,
            "archived_at": None,
            "archived_reason": None,
            "created_at": None,
            "updated_at": None,
            "moved_to_active_at": None,
            "recruiter_assigned": None,
            "recruiter_user_id": None,
            "last_contact_date": None,
            "application_consent_status": None,
            "application_consent_last_sent_at": None,
            "application_consent_sent_count": 0,
            "application_consent_last_sent_via": None,
            "application_status": None,
            "application_link_last_sent_at": None,
            "application_link_sent_count": 0,
            "application_link_last_sent_via": None,
            "application_token": None,
            "drug_test_status": None,
            "drug_test_notes": None,
            "orientation_status": None,
            "orientation_date": None,
            "orientation_notes": None,
            "road_test_status": None,
            "road_test_date": None,
            "road_test_notes": None,
            "contract_status": None,
            "hired_date": None,
            "source": None,
            "insurance_notification_status": None,
            "insurance_notification_sent_at": None,
            "insurance_notification_sent_count": 0,
            "insurance_notification_notes": None,
            "insurance_notification_response": None,
            "insurance_notification_responded_at": None,
            "checkr_candidate_id": None,
            "checkr_report_id": None,
            "checkr_mvr_status": None,
            "checkr_mvr_result": None,
            "checkr_background_status": None,
            "checkr_background_result": None,
            "checkr_ordered_at": None,
            "mvr_provider": None,
            "mvr_order_id": None,
            "mvr_applicant_id": None,
            "mvr_status": None,
            "mvr_result": None,
            "mvr_ordered_at": None,
            "mvr_completed_at": None,
            "mvr_report_url": None,
            "clearinghouse_status": None,
            "clearinghouse_queried_at": None,
            "clearinghouse_submission_status": None,
            "clearinghouse_result": None,
            "clearinghouse_query_type": None,
            "clearinghouse_requested_at": None,
            "clearinghouse_completed_at": None,
            "clearinghouse_query_id": None,
            "clearinghouse_limited_status": None,
            "clearinghouse_limited_result": None,
            "clearinghouse_limited_submission_status": None,
            "clearinghouse_limited_completed_at": None,
            "clearinghouse_limited_query_id": None,
            "clearinghouse_screenshot_s3_key": None,
            "clearinghouse_limited_screenshot_s3_key": None,
            "cdl_review_status": None,
            "cdl_review_notes": None,
            "psp_provider": None,
            "psp_order_id": None,
            "psp_status": None,
            "psp_result": None,
            "psp_ordered_at": None,
            "psp_completed_at": None,
            "psp_report_url": None,
            "psp_inspection_count": None,
            "psp_violation_count": None,
            "psp_crash_count": None,
            "psp_oos_rate": None,
            "psp_report_document_id": None,
            "mvr_report_document_id": None,
            "ai_screening_reviews": None,
            "safety_score_samsara": None,
            "safety_score_samsara_updated_at": None,
            "safety_score_mvr": None,
            "safety_score_psp": None,
            "safety_score_roadside_inspection": None,
            "safety_score_roadside_inspection_updated_at": None,
            "overall_driver_score": None,
            "overall_score_updated_at": None,
            "is_reviewed": False,
            "reviewed_at": None,
            "reviewed_by": None,
            "next_review_date": None,
            "review_frequency": None,
            "current_vehicle_id": None,
            "current_vehicle_unit_number": None,
        }

        vehicle_data = vehicle.model_dump()
        vehicle_data["current_driver"] = legacy_driver_dict

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.get_vehicle_with_current_driver = AsyncMock(
                return_value=vehicle_data
            )

            response = await client.get(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        # Must be 200 with the full vehicle resource — not an unhandled crash.
        # With the fix, DriverRead defaults contact_attempts=0, application_progress=0,
        # lifecycle_stage=LifecycleStage.lead when the DB value is None/NULL.
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == vehicle.id
        assert data["unit_number"] == "LEGACY-001"
        assert data["current_driver"] is not None
        assert data["current_driver"]["first_name"] == "Legacy"
        # Confirm defaults were applied for the legacy-NULL fields
        assert data["current_driver"]["contact_attempts"] == 0
        assert data["current_driver"]["application_progress"] == 0


# ---------------------------------------------------------------------------
# TestGetVehicleDetailErrorHardening
# ---------------------------------------------------------------------------


class TestGetVehicleDetailErrorHardening:
    """GET /api/v1/carriers/{client_id}/vehicles/{vehicle_id} — CORS error-hardening.

    An unhandled exception in get_vehicle_detail previously bypassed
    CORSMiddleware, causing the browser to see ``net::ERR_FAILED`` with a
    missing ``Access-Control-Allow-Origin`` header instead of an error JSON
    body (Bug #5).  The handler now wraps its body in try/except so that any
    exception is converted to an HTTPException and travels through the full
    middleware stack, preserving CORS headers.
    """

    @pytest.mark.asyncio
    async def test_get_vehicle_detail_generic_exception_returns_500_json(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """RuntimeError from fleet_service.get_vehicle_with_current_driver
        becomes a 500 JSON response (not an unhandled exception that would
        strip CORS headers).
        """
        from unittest.mock import AsyncMock, patch

        tc = await _make_client(db, "GEH111111", "Get Detail Error 500")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "GEH-001")

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.get_vehicle_with_current_driver = AsyncMock(
                side_effect=RuntimeError("unexpected serialization failure")
            )

            response = await client.get(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        # Must be a proper 500 JSON response with a ``detail`` key — not an
        # unhandled exception that would strip CORS headers.
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        assert "unexpected serialization failure" in data["detail"]


# ---------------------------------------------------------------------------
# TestVehiclesUpdateEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesUpdateEndpoint:
    """PATCH /api/v1/carriers/{client_id}/vehicles/{vehicle_id}"""

    @pytest.mark.asyncio
    async def test_update_vehicle_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Partial update changes only the supplied fields."""
        tc = await _make_client(db, "VU111111", "Update Vehicle")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UPD-001")

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"unit_number": "UPD-002", "notes": "updated note"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["unit_number"] == "UPD-002"
        assert data["notes"] == "updated note"


# ---------------------------------------------------------------------------
# TestVehiclesArchiveEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesArchiveEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/archive"""

    @pytest.mark.asyncio
    async def test_archive_vehicle_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Archiving a vehicle sets archived_at and returns the updated resource."""
        tc = await _make_client(db, "VA111111", "Archive Vehicle")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ARCH-001")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/archive",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"reason": "decommissioned"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["archived_at"] is not None
        assert data["archived_reason"] == "decommissioned"
        assert data["status"] == "inactive"

    @pytest.mark.asyncio
    async def test_archive_vehicle_without_a_body(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A body-less archive is a real request, so it must not be a 422.

        ``reason`` is optional, but a bare Pydantic parameter is required
        regardless — and the generated tool schema lists no required body
        field, so the agent surface sends no body and used to get
        ``422 {"loc": ["body"], "msg": "Field required"}``.
        """
        tc = await _make_client(db, "VA111222", "Archive No Body")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ARCH-002")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/archive",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["archived_at"] is not None
        assert data["archived_reason"] is None


# ---------------------------------------------------------------------------
# TestVehiclesRestoreEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesRestoreEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/restore"""

    @pytest.mark.asyncio
    async def test_restore_vehicle_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Restoring an archived vehicle clears archived_at."""
        tc = await _make_client(db, "VR111111", "Restore Vehicle")
        await _add_membership(db, admin_user, tc)
        # Insert an archived vehicle directly — bypass VehicleDep which rejects archived
        archived = Vehicle(
            client_id=tc.id,
            unit_number="RESTORE-001",
            type="tractor",
            status="inactive",  # realistic: archive sets status to inactive
            archived_at=datetime.now(UTC),
            archived_reason="was broken",
        )
        await archived.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{archived.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["archived_at"] is None
        assert data["archived_reason"] is None
        assert data["status"] == "inactive"

    @pytest.mark.asyncio
    async def test_restore_vehicle_not_found_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Restoring a non-existent vehicle returns 404."""
        tc = await _make_client(db, "VR222222", "Restore 404")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/99999/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestVehiclesAssignEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesAssignEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/assign"""

    @pytest.mark.asyncio
    async def test_assign_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Assigning a driver to a vehicle creates an active assignment."""
        tc = await _make_client(db, "ASG111111", "Assign Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ASG-V001")
        driver = await _make_driver(db, tc.id, "Assign", "assign@example.com")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/assign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id, "role": "primary"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["vehicle_id"] == vehicle.id
        assert data["status"] == "active"
        assert data["role"] == "primary"

    @pytest.mark.asyncio
    async def test_assign_driver_not_found_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Assigning a non-existent driver returns 400 (DomainNotFound mapped to 400)."""
        tc = await _make_client(db, "ASG222222", "Assign 400")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ASG-V002")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/assign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": 99999, "role": "primary"},
        )

        assert response.status_code == 400


# ---------------------------------------------------------------------------
# TestVehiclesUnassignEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesUnassignEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/unassign"""

    @pytest.mark.asyncio
    async def test_unassign_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Unassigning a driver ends the active assignment."""
        tc = await _make_client(db, "UNA111111", "Unassign Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UNA-V001")
        driver = await _make_driver(db, tc.id, "Unassign", "unassign@example.com")

        # Create an active assignment directly
        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/unassign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id, "notes": "driver left"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["status"] == "ended"
        assert data["notes"] == "driver left"

    @pytest.mark.asyncio
    async def test_unassign_driver_not_assigned_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Unassigning a driver with no active assignment returns 404."""
        tc = await _make_client(db, "UNA222222", "Unassign 404")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UNA-V002")
        driver = await _make_driver(db, tc.id, "NoAssign", "noassign@example.com")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/unassign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestVehicleIsReviewedToggle
# ---------------------------------------------------------------------------


class TestVehicleIsReviewedToggle:
    """PATCH /api/v1/carriers/{client_id}/vehicles/{vehicle_id} is_reviewed toggle."""

    @pytest.mark.asyncio
    async def test_patch_vehicle_set_reviewed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH with is_reviewed=true sets reviewed_at and reviewed_by."""
        tc = await _make_client(db, "VIR111111", "Vehicle Reviewed Set")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "VIR-001")

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is True
        assert data["reviewed_at"] is not None
        assert data["reviewed_by"] == admin_user.email

    @pytest.mark.asyncio
    async def test_patch_vehicle_unset_reviewed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH with is_reviewed=false clears reviewed_at and reviewed_by."""
        tc = await _make_client(db, "VIR222222", "Vehicle Reviewed Unset")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "VIR-002")

        # First set reviewed to true
        await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        # Then unset it
        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is False
        assert data["reviewed_at"] is None
        assert data["reviewed_by"] is None

    @pytest.mark.asyncio
    async def test_patch_vehicle_without_is_reviewed_does_not_mutate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH without is_reviewed leaves existing reviewed fields unchanged."""
        tc = await _make_client(db, "VIR333333", "Vehicle Reviewed No Mutate")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "VIR-003")

        # Set reviewed first
        await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        # Now patch a different field without touching is_reviewed
        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "some note"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is True
        assert data["reviewed_at"] is not None


# ---------------------------------------------------------------------------
# TestCreateVehicleErrorHardening
# ---------------------------------------------------------------------------


class TestCreateVehicleErrorHardening:
    """POST /api/v1/carriers/{client_id}/vehicles/ — CORS error-hardening.

    An unhandled exception in create_vehicle previously bypassed CORSMiddleware,
    causing the browser to report a CORS error instead of a real error.  These
    tests prove that any exception is converted to a proper JSON HTTPException
    (with a ``detail`` field) so FastAPI passes it through the middleware stack
    and CORS headers are attached.
    """

    @pytest.mark.asyncio
    async def test_create_vehicle_happy_path_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful create returns 201 with the new vehicle resource."""
        tc = await _make_client(db, "CEH111111", "Create Error Happy")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"unit_number": "CEH-001", "type": "tractor", "status": "active"},
        )

        assert response.status_code == 201
        assert response.json()["unit_number"] == "CEH-001"

    @pytest.mark.asyncio
    async def test_create_vehicle_domain_validation_error_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DomainValidationError from fleet_service.create_vehicle is surfaced as 400."""
        tc = await _make_client(db, "CEH222222", "Create Error 400")
        await _add_membership(db, admin_user, tc)

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.create_vehicle = AsyncMock(
                side_effect=DomainValidationError("unit_number already exists")
            )

            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"unit_number": "CEH-DUP", "type": "tractor", "status": "active"},
            )

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "unit_number already exists" in data["detail"]

    @pytest.mark.asyncio
    async def test_create_vehicle_generic_exception_returns_500_json(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """RuntimeError from fleet_service.create_vehicle becomes a 500 JSON response.

        This is the core CORS-bypass bug: an unhandled exception skips
        CORSMiddleware and the browser sees a network error instead of a JSON
        error body.  With the guard in place, the exception is caught and
        re-raised as HTTPException(500), which FastAPI routes through the full
        middleware stack (including CORSMiddleware).
        """
        tc = await _make_client(db, "CEH333333", "Create Error 500")
        await _add_membership(db, admin_user, tc)

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.create_vehicle = AsyncMock(
                side_effect=RuntimeError("DB constraint violation")
            )

            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"unit_number": "CEH-ERR", "type": "tractor", "status": "active"},
            )

        # Must be 500 with a JSON body — NOT an unhandled exception that would
        # strip CORS headers.
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        assert "DB constraint violation" in data["detail"]


# ---------------------------------------------------------------------------
# TestUpdateVehicleErrorHardening
# ---------------------------------------------------------------------------


class TestUpdateVehicleErrorHardening:
    """PATCH /api/v1/carriers/{client_id}/vehicles/{vehicle_id} — CORS error-hardening."""

    @pytest.mark.asyncio
    async def test_update_vehicle_happy_path_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful update returns 200 with the updated resource."""
        tc = await _make_client(db, "UEH111111", "Update Error Happy")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UEH-001")

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "happy path note"},
        )

        assert response.status_code == 200
        assert response.json()["notes"] == "happy path note"

    @pytest.mark.asyncio
    async def test_update_vehicle_domain_validation_error_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DomainValidationError from fleet_service.update_vehicle is surfaced as 400."""
        tc = await _make_client(db, "UEH222222", "Update Error 400")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UEH-002")

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.update_vehicle = AsyncMock(
                side_effect=DomainValidationError("invalid status transition")
            )

            response = await client.patch(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"notes": "trigger error"},
            )

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "invalid status transition" in data["detail"]

    @pytest.mark.asyncio
    async def test_update_vehicle_generic_exception_returns_500_json(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """RuntimeError from fleet_service.update_vehicle becomes a 500 JSON response.

        Without the guard, this was an unhandled exception that bypassed
        CORSMiddleware.  With the guard, it is a proper HTTPException(500) that
        travels through the full middleware stack.
        """
        tc = await _make_client(db, "UEH333333", "Update Error 500")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UEH-003")

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.update_vehicle = AsyncMock(
                side_effect=RuntimeError("unexpected DB error")
            )

            response = await client.patch(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"notes": "trigger error"},
            )

        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        assert "unexpected DB error" in data["detail"]
