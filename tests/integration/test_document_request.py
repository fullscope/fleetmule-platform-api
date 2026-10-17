"""Integration tests for POST /api/v1/carriers/{client_id}/documents/request."""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document_request import (
    DocumentRequest,
    DocumentRequestStatus,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str = "9900001") -> Client:
    carrier = Client(
        name="Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_driver(
    db: AsyncSession,
    carrier_id: int,
    *,
    email: str | None = "driver@example.com",
    phone: str | None = "+15555550101",
) -> Driver:
    driver = Driver(
        client_id=carrier_id,
        first_name="John",
        last_name="Doe",
        email=email,
        phone=phone,
        status=DriverStatus.active,
    )
    await driver.save(db)
    return driver


async def _make_user_with_carrier_owner(
    db: AsyncSession,
    carrier: Client,
    *,
    email: str = "staff@example.com",
    role: SystemRoleEnum = SystemRoleEnum.manager,
) -> tuple[User, str]:
    """Return (user, jwt_token) with carrier_owner membership."""
    user = User(
        email=email,
        first_name="Staff",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    token = create_access_token(token_version=0, subject=user.id)
    return user, token


async def _make_user_no_carrier_access(
    db: AsyncSession,
    *,
    email: str = "noaccess@example.com",
) -> tuple[User, str]:
    """Return (user, jwt_token) with NO carrier membership (→ 403/404)."""
    user = User(
        email=email,
        first_name="No",
        last_name="Access",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(token_version=0, subject=user.id)
    return user, token


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestRequestDocumentsEndpoint:
    """Tests for POST /api/v1/carriers/{client_id}/documents/request."""

    # ------------------------------------------------------------------
    # 401 — unauthenticated
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_request_documents_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No JWT → 401."""
        carrier = await _make_carrier(db, usdot="9900010")
        driver = await _make_driver(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            json={"driver_id": driver.id, "document_types": ["CDL"]},
        )
        assert resp.status_code == 401

    # ------------------------------------------------------------------
    # 403 — no carrier membership / no permission
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_request_documents_no_carrier_access_returns_403_or_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """User with no carrier membership cannot reach the endpoint."""
        carrier = await _make_carrier(db, usdot="9900020")
        driver = await _make_driver(db, carrier.id)
        _, token = await _make_user_no_carrier_access(
            db, email="noaccess20@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={"driver_id": driver.id, "document_types": ["CDL"]},
        )
        # ClientDep raises 404 when the user has no membership; the permission
        # gate would raise 403 — either is an acceptable rejection response.
        assert resp.status_code in (403, 404)

    # ------------------------------------------------------------------
    # 404 — driver not in carrier
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_request_documents_driver_not_in_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Driver that belongs to a different carrier → 404."""
        carrier1 = await _make_carrier(db, usdot="9900030")
        carrier2 = await _make_carrier(db, usdot="9900031")
        driver_in_carrier2 = await _make_driver(db, carrier2.id)
        _, token = await _make_user_with_carrier_owner(
            db, carrier1, email="staff30@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier1.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "driver_id": driver_in_carrier2.id,
                "document_types": ["CDL"],
            },
        )
        assert resp.status_code == 404

    # ------------------------------------------------------------------
    # 201 — success path (driver has email)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_request_documents_creates_record_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Happy path: creates DocumentRequest, returns 201 with correct shape."""
        carrier = await _make_carrier(db, usdot="9900040")
        driver = await _make_driver(db, carrier.id, email="driver40@example.com")
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email="staff40@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "driver_id": driver.id,
                "document_types": ["CDL", "Medical Card"],
            },
        )

        assert resp.status_code == 201
        data = resp.json()
        assert data["driver_id"] == driver.id
        assert data["client_id"] == carrier.id
        assert set(data["document_types"]) == {"CDL", "Medical Card"}
        assert data["token"] is not None
        # Email mock is active in tests so email succeeds
        assert data["sent_via"] == "email"
        assert data["status"] == "sent"

    @pytest.mark.asyncio
    async def test_request_documents_persists_to_db(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """The DocumentRequest row is actually committed to the database."""
        carrier = await _make_carrier(db, usdot="9900050")
        driver = await _make_driver(db, carrier.id, email="driver50@example.com")
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email="staff50@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "driver_id": driver.id,
                "document_types": ["Medical Card"],
            },
        )
        assert resp.status_code == 201
        created_id = resp.json()["id"]

        # Query within the same test DB session (the test fixture uses
        # a shared transactional session so the row is visible here).
        result = await db.exec(
            select(DocumentRequest).where(DocumentRequest.id == created_id)
        )
        record = result.one_or_none()
        assert record is not None
        assert record.driver_id == driver.id
        assert record.client_id == carrier.id
        assert "Medical Card" in record.document_types

    @pytest.mark.asyncio
    async def test_request_documents_no_contact_info_sets_sent_via_none(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Driver with no email and no phone → request created, sent_via='none'."""
        carrier = await _make_carrier(db, usdot="9900060")
        driver = await _make_driver(db, carrier.id, email=None, phone=None)
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email="staff60@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "driver_id": driver.id,
                "document_types": ["CDL"],
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["sent_via"] == "none"
        assert data["status"] == "pending"

    @pytest.mark.asyncio
    async def test_request_documents_generates_token_for_driver_without_one(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Driver created without an application_token gets one assigned."""
        carrier = await _make_carrier(db, usdot="9900070")
        driver = Driver(
            client_id=carrier.id,
            first_name="Jane",
            last_name="Smith",
            email="jane@example.com",
            status=DriverStatus.active,
            # Deliberately clear the auto-generated token
            application_token=None,
        )
        await driver.save(db)
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email="staff70@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "driver_id": driver.id,
                "document_types": ["W-9"],
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        # A token must now exist
        assert data["token"] is not None
        assert len(data["token"]) > 10

    @pytest.mark.asyncio
    async def test_request_documents_response_shape_matches_contract(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Response body contains all required frontend contract fields."""
        carrier = await _make_carrier(db, usdot="9900080")
        driver = await _make_driver(db, carrier.id, email="driver80@example.com")
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email="staff80@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "driver_id": driver.id,
                "document_types": ["CDL"],
            },
        )
        assert resp.status_code == 201
        data = resp.json()

        # Verify all expected fields are present
        required_fields = {
            "id",
            "client_id",
            "driver_id",
            "requested_by_user_id",
            "document_types",
            "status",
            "token",
            "sent_via",
            "sent_at",
            "completed_at",
            "expires_at",
            "created_at",
            "updated_at",
        }
        assert required_fields.issubset(set(data.keys()))

    # ------------------------------------------------------------------
    # 400 — a closed record is not sent a link (ENG-1106)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "merged", "message"),
        [
            (DriverStatus.archived, False, "archived"),
            (DriverStatus.terminated, False, "terminated"),
            (DriverStatus.inactive, False, "inactive"),
            (DriverStatus.archived, True, "merged into record"),
        ],
    )
    async def test_request_documents_from_a_closed_record_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        status: DriverStatus,
        merged: bool,
        message: str,
    ):
        """No request row, no send, and the record's dead link stays dead."""
        from datetime import UTC, datetime, timedelta

        carrier = await _make_carrier(db, usdot="9900900")
        survivor = await _make_driver(db, carrier.id, email="kept@example.com")
        expired = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=1)
        driver = Driver(
            client_id=carrier.id,
            first_name="Closed",
            last_name="Record",
            email="closed@example.com",
            status=status,
            merged_into_driver_id=survivor.id if merged else None,
            application_token_expires_at=expired,
        )
        await driver.save(db)
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email="staff900@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={"driver_id": driver.id, "document_types": ["CDL"]},
        )

        assert resp.status_code == 400, resp.text
        assert message in resp.json()["detail"]
        await db.refresh(driver)
        assert driver.application_token_expires_at == expired
        requests = (
            await db.exec(
                select(DocumentRequest).where(DocumentRequest.driver_id == driver.id)
            )
        ).all()
        assert requests == []
