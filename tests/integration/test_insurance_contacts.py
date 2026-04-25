"""
Integration tests for InsuranceContact CRUD endpoints.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.insurance_contact import CoverageType, InsuranceContact
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_client_with_membership(
    db: AsyncSession, user: User, usdot: str = "1111111"
) -> Client:
    """Create a carrier client and give *user* a membership."""
    carrier = Client(
        name="Test Carrier Co",
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _create_contact(
    db: AsyncSession,
    client_id: int,
    *,
    agent_name: str = "Jane Agent",
    agent_email: str = "jane@insurer.com",
    company_name: str = "Big Insurance Co",
    coverage_type: CoverageType = CoverageType.general,
) -> InsuranceContact:
    """Persist and return an InsuranceContact fixture."""
    contact = InsuranceContact(
        client_id=client_id,
        agent_name=agent_name,
        agent_email=agent_email,
        company_name=company_name,
        coverage_type=coverage_type,
    )
    await contact.save(db)
    return contact


# ===========================================================================
# LIST  GET /api/v1/carriers/{client_id}/insurance-contacts/
# ===========================================================================


class TestListInsuranceContacts:
    """GET /api/v1/carriers/{client_id}/insurance-contacts/"""

    @pytest.mark.asyncio
    async def test_list_contacts_empty_returns_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Empty client returns an empty list."""
        carrier = await _create_client_with_membership(db, admin_user, "2000001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_contacts_returns_all_for_client(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """All contacts for the scoped client are returned."""
        carrier = await _create_client_with_membership(db, admin_user, "2000002")
        await _create_contact(db, carrier.id, agent_name="Alice")
        await _create_contact(db, carrier.id, agent_name="Bob")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        names = {c["agent_name"] for c in data["items"]}
        assert names == {"Alice", "Bob"}

    @pytest.mark.asyncio
    async def test_list_contacts_tenant_isolation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Contacts from another client are not visible."""
        carrier_a = await _create_client_with_membership(db, admin_user, "2000003")
        carrier_b = Client(
            name="Other Carrier",
            usdot_number="2000004",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier_b.save(db)
        await _create_contact(db, carrier_b.id, agent_name="OtherAgent")

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/insurance-contacts/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_contacts_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request is rejected."""
        carrier = await _create_client_with_membership(db, admin_user, "2000005")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_contacts_forbidden_without_client_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """User without client membership cannot list contacts."""
        carrier = Client(
            name="Carrier No Access",
            usdot_number="2000006",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403


# ===========================================================================
# CREATE  POST /api/v1/carriers/{client_id}/insurance-contacts/
# ===========================================================================


class TestCreateInsuranceContact:
    """POST /api/v1/carriers/{client_id}/insurance-contacts/"""

    @pytest.mark.asyncio
    async def test_create_contact_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create a contact and get 201 with full payload."""
        carrier = await _create_client_with_membership(db, admin_user, "3000001")

        payload = {
            "agent_name": "John Smith",
            "agent_email": "john@insurer.com",
            "company_name": "Acme Insurance",
            "coverage_type": "liability",
            "phone": "555-1234",
            "policy_number": "POL-001",
            "notes": "Primary contact",
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["agent_name"] == "John Smith"
        assert data["agent_email"] == "john@insurer.com"
        assert data["company_name"] == "Acme Insurance"
        assert data["coverage_type"] == "liability"
        assert data["phone"] == "555-1234"
        assert data["policy_number"] == "POL-001"
        assert data["client_id"] == carrier.id
        assert data["id"] is not None

    @pytest.mark.asyncio
    async def test_create_contact_default_coverage_type(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Omitting coverage_type defaults to 'general'."""
        carrier = await _create_client_with_membership(db, admin_user, "3000002")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "agent_name": "Jane",
                "agent_email": "jane@insurer.com",
                "company_name": "Big Co",
            },
        )
        assert response.status_code == 201
        assert response.json()["coverage_type"] == "general"

    @pytest.mark.asyncio
    async def test_create_contact_missing_required_fields_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Missing required fields yield 422."""
        carrier = await _create_client_with_membership(db, admin_user, "3000003")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"agent_name": "Only Name"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_contact_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request is rejected."""
        carrier = await _create_client_with_membership(db, admin_user, "3000004")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
            json={
                "agent_name": "X",
                "agent_email": "x@x.com",
                "company_name": "X Co",
            },
        )
        assert response.status_code == 401


# ===========================================================================
# GET SINGLE  GET /api/v1/carriers/{client_id}/insurance-contacts/{contact_id}
# ===========================================================================


class TestGetInsuranceContact:
    """GET /api/v1/carriers/{client_id}/insurance-contacts/{contact_id}"""

    @pytest.mark.asyncio
    async def test_get_contact_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Existing contact returns 200 with correct data."""
        carrier = await _create_client_with_membership(db, admin_user, "4000001")
        contact = await _create_contact(
            db, carrier.id, agent_name="Alice", company_name="Insurer A"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/{contact.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == contact.id
        assert data["agent_name"] == "Alice"
        assert data["company_name"] == "Insurer A"

    @pytest.mark.asyncio
    async def test_get_contact_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent contact_id returns 404."""
        carrier = await _create_client_with_membership(db, admin_user, "4000002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_contact_wrong_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Contact belonging to a different client returns 404."""
        carrier_a = await _create_client_with_membership(db, admin_user, "4000003")
        carrier_b = Client(
            name="Other",
            usdot_number="4000004",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier_b.save(db)
        contact_b = await _create_contact(db, carrier_b.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/insurance-contacts/{contact_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404


# ===========================================================================
# UPDATE  PATCH /api/v1/carriers/{client_id}/insurance-contacts/{contact_id}
# ===========================================================================


class TestUpdateInsuranceContact:
    """PATCH /api/v1/carriers/{client_id}/insurance-contacts/{contact_id}"""

    @pytest.mark.asyncio
    async def test_update_contact_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Partial update changes only supplied fields."""
        carrier = await _create_client_with_membership(db, admin_user, "5000001")
        contact = await _create_contact(
            db,
            carrier.id,
            agent_name="Old Name",
            coverage_type=CoverageType.general,
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/{contact.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"agent_name": "New Name", "coverage_type": "liability"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["agent_name"] == "New Name"
        assert data["coverage_type"] == "liability"
        # Untouched fields stay intact
        assert data["agent_email"] == "jane@insurer.com"

    @pytest.mark.asyncio
    async def test_update_contact_ignores_unknown_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Extra fields in the payload are silently ignored (ConfigDict extra=ignore)."""
        carrier = await _create_client_with_membership(db, admin_user, "5000002")
        contact = await _create_contact(db, carrier.id)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/{contact.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"agent_name": "Updated", "nonexistent_field": "should be ignored"},
        )
        assert response.status_code == 200
        assert response.json()["agent_name"] == "Updated"

    @pytest.mark.asyncio
    async def test_update_contact_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent contact_id returns 404."""
        carrier = await _create_client_with_membership(db, admin_user, "5000003")
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"agent_name": "X"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_contact_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated PATCH is rejected."""
        carrier = await _create_client_with_membership(db, admin_user, "5000004")
        contact = await _create_contact(db, carrier.id)
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/{contact.id}",
            json={"agent_name": "X"},
        )
        assert response.status_code == 401


# ===========================================================================
# DELETE  DELETE /api/v1/carriers/{client_id}/insurance-contacts/{contact_id}
# ===========================================================================


class TestDeleteInsuranceContact:
    """DELETE /api/v1/carriers/{client_id}/insurance-contacts/{contact_id}"""

    @pytest.mark.asyncio
    async def test_delete_contact_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting an existing contact returns 204 and removes it."""
        carrier = await _create_client_with_membership(db, admin_user, "6000001")
        contact = await _create_contact(db, carrier.id)
        contact_id = contact.id

        delete_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/{contact_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert delete_resp.status_code == 204

        # Confirm it's gone
        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/{contact_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_contact_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a non-existent contact returns 404."""
        carrier = await _create_client_with_membership(db, admin_user, "6000002")
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_contact_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated DELETE is rejected."""
        carrier = await _create_client_with_membership(db, admin_user, "6000003")
        contact = await _create_contact(db, carrier.id)
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/{contact.id}",
        )
        assert response.status_code == 401


# ===========================================================================
# COVERAGE TYPES  — verify all enum values are accepted
# ===========================================================================


class TestCoverageTypeEnum:
    """Verify all CoverageType values work end-to-end."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "coverage_type",
        ["liability", "physical_damage", "cargo", "workers_comp", "general"],
    )
    async def test_create_contact_with_each_coverage_type(
        self,
        coverage_type: str,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Each valid coverage_type can be stored and returned."""
        carrier = await _create_client_with_membership(
            db, admin_user, f"700000{coverage_type[:1]}"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/insurance-contacts/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "agent_name": "Test Agent",
                "agent_email": "agent@test.com",
                "company_name": "Test Co",
                "coverage_type": coverage_type,
            },
        )
        assert response.status_code == 201
        assert response.json()["coverage_type"] == coverage_type
