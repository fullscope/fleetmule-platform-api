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
    token = create_access_token(subject=user.id)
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
    token = create_access_token(subject=user.id)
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
        # "CDL" is the card, which is two required slots; "Medical Card" is
        # the slot's own spelling of the dialog's id.
        assert set(data["document_types"]) == {"CDL Front", "CDL Back", "Medical card"}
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
        # Stored under the slot's own spelling.
        assert record.document_types == ["Medical card"]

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
    # 409 — archived or merged record (B7-05)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize("closed_by", ["archived", "merged"])
    async def test_request_documents_closed_record_returns_409_and_sends_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        closed_by: str,
    ):
        """An archived or merged-away record gets no link, no email and no
        re-extended token: archive and merge closed that token on purpose."""
        from unittest.mock import patch

        usdot = "9900090" if closed_by == "archived" else "9900091"
        carrier = await _make_carrier(db, usdot=usdot)
        driver = await _make_driver(db, carrier.id, email=f"closed{usdot}@example.com")
        if closed_by == "archived":
            driver.status = DriverStatus.archived
        else:
            survivor = await _make_driver(db, carrier.id, email=None, phone=None)
            driver.merged_into_driver_id = survivor.id
        driver.application_token_expires_at = None
        await driver.save(db)
        token_before = driver.application_token
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email=f"staff{usdot}@example.com"
        )

        with patch(
            "fleetmule_core.integrations.email.get_email_service"
        ) as get_email_service:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/request",
                headers={"Authorization": f"Bearer {token}"},
                json={"driver_id": driver.id, "document_types": ["CDL"]},
            )

        assert resp.status_code == 409, resp.text
        get_email_service.assert_not_called()
        db.expunge_all()
        reloaded = await db.get(Driver, driver.id)
        assert reloaded.application_token == token_before
        assert reloaded.application_token_expires_at is None
        rows = await db.exec(
            select(DocumentRequest).where(DocumentRequest.driver_id == driver.id)
        )
        assert rows.all() == []

    @pytest.mark.asyncio
    async def test_request_documents_dialog_ids_are_stored_as_slot_names(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """The web dialog's ids become the required-document types, so the
        email, the upload page and the filed documents all name the driver's
        slots; a CDL is both sides, and a slot name passes through unchanged."""
        carrier = await _make_carrier(db, usdot="9900100")
        driver = await _make_driver(db, carrier.id, email=None, phone=None)
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email="staff100@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "driver_id": driver.id,
                "document_types": ["cdl", "medical_card", "Medical card", "Lease"],
            },
        )

        assert resp.status_code == 201, resp.text
        assert resp.json()["document_types"] == [
            "CDL Front",
            "CDL Back",
            "Medical card",
            "Lease",
        ]

    @pytest.mark.asyncio
    async def test_request_documents_typed_spellings_reach_their_slot(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Case, spaces, hyphens and underscores do not hide an id."""
        carrier = await _make_carrier(db, usdot="9900103")
        driver = await _make_driver(db, carrier.id, email=None, phone=None)
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email="staff103@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "driver_id": driver.id,
                "document_types": [
                    "Drug Test",
                    "W-9",
                    "w_9",
                    "Road test",
                    "Medical Card",
                    "medical-card",
                ],
            },
        )

        assert resp.status_code == 201, resp.text
        assert resp.json()["document_types"] == [
            "Pre-employment drug test results",
            "W-9 tax form",
            "Road Test Certificate",
            "Medical card",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("closed_status", ["terminated", "inactive"])
    async def test_request_documents_terminated_or_inactive_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        closed_status: str,
    ):
        """The public upload refuses these records, so a link sent to one
        would be dead on arrival: nothing is written or sent."""
        usdot = "9900101" if closed_status == "terminated" else "9900102"
        carrier = await _make_carrier(db, usdot=usdot)
        driver = await _make_driver(db, carrier.id, email=f"d{usdot}@example.com")
        driver.status = DriverStatus(closed_status)
        await driver.save(db)
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email=f"staff{usdot}@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={"driver_id": driver.id, "document_types": ["cdl"]},
        )

        assert resp.status_code == 409, resp.text
        rows = await db.exec(
            select(DocumentRequest).where(DocumentRequest.driver_id == driver.id)
        )
        assert rows.all() == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("types", [["  "], ["x" * 51]])
    async def test_request_documents_unfileable_types_return_422_and_send_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        types: list[str],
    ):
        """Blank types leave nothing to upload and a type over 50 characters
        could never be filed, so neither creates a request or moves the token."""
        usdot = "9900110" if types == ["  "] else "9900111"
        carrier = await _make_carrier(db, usdot=usdot)
        driver = await _make_driver(db, carrier.id, email=f"d{usdot}@example.com")
        driver.application_token_expires_at = None
        await driver.save(db)
        _, token = await _make_user_with_carrier_owner(
            db, carrier, email=f"staff{usdot}@example.com"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/request",
            headers={"Authorization": f"Bearer {token}"},
            json={"driver_id": driver.id, "document_types": types},
        )

        assert resp.status_code == 422, resp.text
        db.expunge_all()
        assert (await db.get(Driver, driver.id)).application_token_expires_at is None
        rows = await db.exec(
            select(DocumentRequest).where(DocumentRequest.driver_id == driver.id)
        )
        assert rows.all() == []
