"""
Integration tests for document template CRUD and document generation endpoints.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import (
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.document_template import (
    DocumentTemplate,
    DocumentTemplateCategory,
    DocumentTemplateStatus,
)
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_USDOT_COUNTER = iter(range(9800001, 9900000))


def _next_usdot() -> str:
    return str(next(_USDOT_COUNTER))


_PLAIN_USER_COUNTER = iter(range(1, 10000))


async def _make_plain_user(db: AsyncSession) -> tuple[User, str]:
    """Create a user with SystemRoleEnum.user (no system.audit.view permission).

    RBV2.7: the conftest test_user has role=UserRole.manager which maps to
    SystemRoleEnum.manager, and that role HAS system.audit.view.  Tests that
    expect 403 on template endpoints must use a plain SystemRoleEnum.user.
    Returns (user, token).
    """
    n = next(_PLAIN_USER_COUNTER)
    user = User(
        email=f"plainuser{n}@example.com",
        first_name="Plain",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )
    return user, token


async def _make_client_with_membership(
    db: AsyncSession,
    user: User,
    *,
    usdot: str | None = None,
) -> Client:
    """Only UserClientMembership — for permission-denial tests (test_user → 403)."""
    c = Client(
        name="Template Test Client",
        usdot_number=usdot or _next_usdot(),
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=c.id,
        access_scope="full",
    )
    await m.save(db)
    return c


async def _make_client_with_carrier_owner(
    db: AsyncSession,
    user: User,
    *,
    usdot: str | None = None,
) -> Client:
    """Membership + carrier_owner role — for admin tests that need carrier access."""
    c = await _make_client_with_membership(db, user, usdot=usdot)
    await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_template(
    db: AsyncSession,
    *,
    name: str = "Test Agreement",
    category: DocumentTemplateCategory = DocumentTemplateCategory.employment,
    status: DocumentTemplateStatus = DocumentTemplateStatus.active,
    content_html: str | None = "<p>Hello {{company.name}} and {{driver.fullName}}</p>",
    client_id: int | None = None,
    created_by: int | None = None,
) -> DocumentTemplate:
    t = DocumentTemplate(
        name=name,
        category=category,
        status=status,
        s3_key=f"templates/test_{name}.docx",
        content_html=content_html,
        placeholders=["company.name", "driver.fullName"] if content_html else None,
        is_global=client_id is None,
        client_id=client_id,
        created_by=created_by,
    )
    await t.save(db)
    return t


# ---------------------------------------------------------------------------
# GET /document-templates/
# ---------------------------------------------------------------------------


class TestListTemplates:
    """Test GET /api/v1/document-templates/"""

    @pytest.mark.asyncio
    async def test_list_templates_as_admin_returns_all(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can list all templates."""
        await _make_template(db, name="Tmpl-A")
        await _make_template(
            db,
            name="Tmpl-B",
            category=DocumentTemplateCategory.fuel_card,
        )

        resp = await client.get(
            "/api/v1/document-templates/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        names = [t["name"] for t in data["items"]]
        assert "Tmpl-A" in names
        assert "Tmpl-B" in names

    @pytest.mark.asyncio
    async def test_list_templates_filter_by_category(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Category filter narrows the result set."""
        await _make_template(
            db, name="Employment-1", category=DocumentTemplateCategory.employment
        )
        await _make_template(
            db, name="FuelCard-1", category=DocumentTemplateCategory.fuel_card
        )

        resp = await client.get(
            "/api/v1/document-templates/",
            params={"category": "employment"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert all(t["category"] == "employment" for t in data["items"])

    @pytest.mark.asyncio
    async def test_list_templates_filter_by_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Status filter narrows the result set."""
        await _make_template(db, name="Active-T", status=DocumentTemplateStatus.active)
        await _make_template(
            db, name="Archived-T", status=DocumentTemplateStatus.archived
        )

        resp = await client.get(
            "/api/v1/document-templates/",
            params={"status": "active"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert all(t["status"] == "active" for t in data["items"])

    @pytest.mark.asyncio
    async def test_list_templates_requires_auth(
        self,
        client: AsyncClient,
    ):
        """Unauthenticated request is rejected with 401."""
        resp = await client.get("/api/v1/document-templates/")
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_list_templates_permission_denied_for_plain_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user without system.audit.view is denied.

        RBV2.7: SystemRoleEnum.user does not have system.audit.view permission.
        The conftest test_user has role=UserRole.manager (SystemRoleEnum.manager)
        which DOES have system.audit.view, so we create a dedicated plain user.
        """
        _, plain_token = await _make_plain_user(db)
        resp = await client.get(
            "/api/v1/document-templates/",
            headers={"Authorization": f"Bearer {plain_token}"},
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# POST /document-templates/ (upload)
# ---------------------------------------------------------------------------


class TestUploadTemplate:
    """Test POST /api/v1/document-templates/"""

    @pytest.mark.asyncio
    async def test_upload_template_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can upload a .docx and get a DocumentTemplateRead back."""
        fake_docx = b"PK\x03\x04fake-docx-content"

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.document_templates.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.templates.TemplateService.convert_docx_to_html",
                new_callable=AsyncMock,
                return_value="<p>Hello {{company.name}}</p>",
            ),
        ):
            resp = await client.post(
                "/api/v1/document-templates/",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={
                    "file": (
                        "agreement.docx",
                        fake_docx,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                },
                data={"name": "My Agreement", "category": "employment"},
            )

        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "My Agreement"
        assert data["category"] == "employment"
        assert data["status"] == "active"
        assert "company.name" in (data["placeholders"] or [])
        assert data["created_by"] == admin_user.id

    @pytest.mark.asyncio
    async def test_upload_template_rejects_non_docx(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Only .docx files are accepted."""
        resp = await client.post(
            "/api/v1/document-templates/",
            headers={"Authorization": f"Bearer {admin_token}"},
            files={"file": ("report.pdf", b"%PDF-1.4 content", "application/pdf")},
            data={"name": "Bad Template", "category": "other"},
        )

        assert resp.status_code == 400
        assert "docx" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_upload_template_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user without system.audit.view is denied.

        RBV2.7: POST /document-templates/ requires system.audit.view.
        SystemRoleEnum.user does not have that permission.
        """
        _, plain_token = await _make_plain_user(db)
        resp = await client.post(
            "/api/v1/document-templates/",
            headers={"Authorization": f"Bearer {plain_token}"},
            files={
                "file": (
                    "t.docx",
                    b"fake",
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
            data={"name": "T", "category": "other"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_upload_template_rejects_file_over_10mb(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Templates exceeding 10 MB are rejected with 413."""
        oversized = b"PK\x03\x04" + b"x" * (
            10 * 1024 * 1024
        )  # >10 MB, starts with PK header

        resp = await client.post(
            "/api/v1/document-templates/",
            headers={"Authorization": f"Bearer {admin_token}"},
            files={
                "file": (
                    "huge.docx",
                    oversized,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
            data={"name": "Too Big", "category": "other"},
        )

        assert resp.status_code == 413
        assert "size" in resp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# GET /document-templates/{template_id}
# ---------------------------------------------------------------------------


class TestGetTemplate:
    """Test GET /api/v1/document-templates/{template_id}"""

    @pytest.mark.asyncio
    async def test_get_template_returns_details(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns template details for a valid ID."""
        t = await _make_template(db, name="Detail-Template")

        resp = await client.get(
            f"/api/v1/document-templates/{t.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == t.id
        assert data["name"] == "Detail-Template"
        assert data["s3_key"] == t.s3_key

    @pytest.mark.asyncio
    async def test_get_template_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 for an unknown template ID."""
        resp = await client.get(
            "/api/v1/document-templates/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# PATCH /document-templates/{template_id}
# ---------------------------------------------------------------------------


class TestUpdateTemplate:
    """Test PATCH /api/v1/document-templates/{template_id}"""

    @pytest.mark.asyncio
    async def test_update_template_name_and_description(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Partial update changes only the supplied fields."""
        t = await _make_template(db, name="Old Name")

        resp = await client.patch(
            f"/api/v1/document-templates/{t.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "New Name", "description": "Updated desc"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "New Name"
        assert data["description"] == "Updated desc"
        # category was not sent — should be unchanged
        assert data["category"] == t.category.value

    @pytest.mark.asyncio
    async def test_update_template_ignores_unknown_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unknown fields are silently ignored (extra=ignore)."""
        t = await _make_template(db, name="Ignore-Extra")

        resp = await client.patch(
            f"/api/v1/document-templates/{t.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Ignore-Extra-Updated", "bogus_field": "should_be_ignored"},
        )

        assert resp.status_code == 200
        assert resp.json()["name"] == "Ignore-Extra-Updated"

    @pytest.mark.asyncio
    async def test_update_template_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """User without system.audit.view is denied.

        RBV2.7: PATCH /document-templates/{id} requires system.audit.view.
        SystemRoleEnum.user does not have that permission.
        """
        t = await _make_template(db, name="Protected")
        _, plain_token = await _make_plain_user(db)

        resp = await client.patch(
            f"/api/v1/document-templates/{t.id}",
            headers={"Authorization": f"Bearer {plain_token}"},
            json={"name": "Hacked"},
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# DELETE /document-templates/{template_id}
# ---------------------------------------------------------------------------


class TestArchiveTemplate:
    """Test DELETE /api/v1/document-templates/{template_id}"""

    @pytest.mark.asyncio
    async def test_delete_template_soft_archives(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE sets status to archived rather than removing the record."""
        t = await _make_template(db, name="To-Archive")

        resp = await client.delete(
            f"/api/v1/document-templates/{t.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 204

        # Verify DB state
        from sqlmodel import select

        result = await db.exec(
            select(DocumentTemplate).where(DocumentTemplate.id == t.id)
        )
        updated = result.one()
        assert updated.status == DocumentTemplateStatus.archived

    @pytest.mark.asyncio
    async def test_delete_template_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Archiving a non-existent template returns 404."""
        resp = await client.delete(
            "/api/v1/document-templates/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_template_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """User without system.audit.view is denied.

        RBV2.7: DELETE /document-templates/{id} requires system.audit.view.
        SystemRoleEnum.user does not have that permission.
        """
        t = await _make_template(db, name="Delete-Protected")
        _, plain_token = await _make_plain_user(db)

        resp = await client.delete(
            f"/api/v1/document-templates/{t.id}",
            headers={"Authorization": f"Bearer {plain_token}"},
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# GET /document-templates/{template_id}/placeholders
# ---------------------------------------------------------------------------


class TestGetTemplatePlaceholders:
    """Test GET /api/v1/document-templates/{template_id}/placeholders"""

    @pytest.mark.asyncio
    async def test_get_placeholders_returns_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns the stored placeholder list."""
        t = await _make_template(db, name="Placeholder-Template")

        resp = await client.get(
            f"/api/v1/document-templates/{t.id}/placeholders",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert "company.name" in data
        assert "driver.fullName" in data

    @pytest.mark.asyncio
    async def test_get_placeholders_empty_when_none(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when template has no placeholders stored."""
        t = await _make_template(db, name="No-PH", content_html=None)

        resp = await client.get(
            f"/api/v1/document-templates/{t.id}/placeholders",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_get_placeholders_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 for an unknown template ID."""
        resp = await client.get(
            "/api/v1/document-templates/999999/placeholders",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /clients/{client_id}/documents/generate
# ---------------------------------------------------------------------------


class TestGenerateDocument:
    """Test POST /api/v1/carriers/{client_id}/documents/generate"""

    @pytest.mark.asyncio
    async def test_generate_document_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can generate a PDF document from a template."""
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        driver = Driver(
            client_id=carrier.id,
            first_name="John",
            last_name="Doe",
            status=DriverStatus.active,
        )
        await driver.save(db)

        t = await _make_template(db, name="Gen-Agreement", created_by=admin_user.id)

        fake_pdf = b"%PDF-1.4 fake content"
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.document_templates.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.templates.TemplateService.generate_pdf",
                new_callable=AsyncMock,
                return_value=fake_pdf,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/generate",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={
                    "template_id": t.id,
                    "driver_id": driver.id,
                },
            )

        assert resp.status_code == 201
        data = resp.json()
        assert data["client_id"] == carrier.id
        assert data["entity_type"] == "driver"
        assert data["entity_id"] == driver.id
        assert "Gen-Agreement" in data["notes"]

    @pytest.mark.asyncio
    async def test_generate_document_without_driver_or_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Generation works with no driver/vehicle (carrier entity type)."""
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        t = await _make_template(db, name="Carrier-Doc", created_by=admin_user.id)

        fake_pdf = b"%PDF-1.4 fake content"
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.document_templates.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.templates.TemplateService.generate_pdf",
                new_callable=AsyncMock,
                return_value=fake_pdf,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/generate",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"template_id": t.id},
            )

        assert resp.status_code == 201
        data = resp.json()
        assert data["entity_type"] == "carrier"
        assert data["entity_id"] is None

    @pytest.mark.asyncio
    async def test_generate_document_with_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Generation links to a vehicle when vehicle_id is provided."""
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="V-999",
        )
        await vehicle.save(db)

        t = await _make_template(db, name="Vehicle-Doc", created_by=admin_user.id)

        fake_pdf = b"%PDF-1.4 fake content"
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.document_templates.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.templates.TemplateService.generate_pdf",
                new_callable=AsyncMock,
                return_value=fake_pdf,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/generate",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"template_id": t.id, "vehicle_id": vehicle.id},
            )

        assert resp.status_code == 201
        data = resp.json()
        assert data["entity_type"] == "vehicle"
        assert data["entity_id"] == vehicle.id

    @pytest.mark.asyncio
    async def test_generate_document_template_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 422 when the template does not exist."""
        carrier = await _make_client_with_carrier_owner(db, admin_user)

        mock_s3 = MagicMock()
        with patch(
            "src.api.v1.endpoints.document_templates.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/generate",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"template_id": 999999},
            )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_generate_document_driver_wrong_client_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 422 when driver belongs to a different client."""
        carrier_a = await _make_client_with_carrier_owner(db, admin_user)
        carrier_b = Client(
            name="Other Carrier",
            usdot_number=_next_usdot(),
            driver_count=0,
            vehicle_count=0,
        )
        await carrier_b.save(db)

        driver = Driver(
            client_id=carrier_b.id,
            first_name="Other",
            last_name="Driver",
            status=DriverStatus.active,
        )
        await driver.save(db)

        t = await _make_template(db, name="Cross-Client-Doc")

        mock_s3 = MagicMock()
        with patch(
            "src.api.v1.endpoints.document_templates.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier_a.id}/documents/generate",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"template_id": t.id, "driver_id": driver.id},
            )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_generate_document_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """User without documents.upload is denied."""
        carrier = await _make_client_with_membership(db, test_user)
        t = await _make_template(db, name="Perm-Denied-Doc")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/generate",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"template_id": t.id},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_generate_document_with_custom_and_financial_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Custom and financial fields are accepted and passed through."""
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        t = await _make_template(
            db,
            name="Custom-Fields-Doc",
            content_html="<p>Rate: {{financial.leaseRate}} Ref: {{custom.ref}}</p>",
        )

        fake_pdf = b"%PDF-1.4 custom content"
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.document_templates.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.templates.TemplateService.generate_pdf",
                new_callable=AsyncMock,
                return_value=fake_pdf,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/generate",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={
                    "template_id": t.id,
                    "financial_fields": {"leaseRate": "3500.00"},
                    "custom_fields": {"ref": "PO-12345"},
                },
            )

        assert resp.status_code == 201
        data = resp.json()
        assert data["client_id"] == carrier.id


# ---------------------------------------------------------------------------
# GET /carriers/{client_id}/document-templates/  (agent-reachable discovery)
# ---------------------------------------------------------------------------


class TestListCarrierTemplates:
    """The only route that yields a ``template_id`` without a system role."""

    @pytest.mark.asyncio
    async def test_lists_own_and_global_but_not_another_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        other = Client(name="Rival", usdot_number=_next_usdot())
        await other.save(db)

        mine = await _make_template(db, name="Mine", client_id=carrier.id)
        shared = await _make_template(db, name="Shared", client_id=None)
        theirs = await _make_template(db, name="Theirs", client_id=other.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/document-templates/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        listed = {item["id"] for item in resp.json()["items"]}
        assert mine.id in listed
        assert shared.id in listed
        assert theirs.id not in listed

    @pytest.mark.asyncio
    async def test_archived_templates_are_not_offered(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        active = await _make_template(db, name="Current", client_id=carrier.id)
        archived = await _make_template(
            db,
            name="Retired",
            client_id=carrier.id,
            status=DocumentTemplateStatus.archived,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/document-templates/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        listed = {item["id"] for item in resp.json()["items"]}
        assert active.id in listed
        assert archived.id not in listed

    @pytest.mark.asyncio
    async def test_response_carries_no_template_body(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The whole point of the slim schema: this reaches a model's context."""
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        await _make_template(db, name="Slim", client_id=carrier.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/document-templates/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        item = resp.json()["items"][0]
        assert "content_html" not in item
        assert "s3_key" not in item
        # Placeholders must survive — they are why the listing is useful.
        assert item["placeholders"] == ["company.name", "driver.fullName"]

    @pytest.mark.asyncio
    async def test_requires_carrier_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier the caller holds no role on is not readable."""
        other = Client(name="Rival", usdot_number=_next_usdot())
        await other.save(db)
        await _make_template(db, name="Theirs", client_id=other.id)

        resp = await client.get(
            f"/api/v1/carriers/{other.id}/document-templates/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 403


class TestGenerateDocumentTenancy:
    """``template_id`` is caller-supplied; the model guesses when it cannot list."""

    @pytest.mark.asyncio
    async def test_another_carriers_template_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        other = Client(name="Rival", usdot_number=_next_usdot())
        await other.save(db)
        theirs = await _make_template(db, name="Private", client_id=other.id)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.document_templates.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.templates.TemplateService.generate_pdf",
                new_callable=AsyncMock,
                return_value=b"%PDF-1.4 fake",
            ) as mock_render,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/generate",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"template_id": theirs.id},
            )

        assert resp.status_code == 422
        # Nothing may have been rendered or stored on the way to the refusal.
        mock_render.assert_not_awaited()
        mock_s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_supplied_value_cannot_become_markup(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``custom_fields`` reaches WeasyPrint, which resolves URLs it is given."""
        carrier = await _make_client_with_carrier_owner(db, admin_user)
        t = await _make_template(
            db,
            name="WithCustom",
            client_id=carrier.id,
            content_html="<p>{{custom.note}}</p>",
        )

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.document_templates.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.templates.TemplateService.generate_pdf",
                new_callable=AsyncMock,
                return_value=b"%PDF-1.4 fake",
            ) as mock_render,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/generate",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={
                    "template_id": t.id,
                    "custom_fields": {
                        "note": '<img src="http://169.254.169.254/latest/meta-data/">'
                    },
                },
            )

        assert resp.status_code == 201
        rendered = mock_render.await_args.args[0]
        assert "<img" not in rendered
        assert "&lt;img" in rendered
