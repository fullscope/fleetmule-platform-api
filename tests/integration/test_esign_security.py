"""
Security regression tests for the eSign feature.

Covers vulnerabilities addressed in the security audit:
- Cross-tenant template access via create_agreement
- is_global privilege escalation via create_template
- Signature data size limit enforcement
- Signature data format validation
- Signer name case-insensitive matching
- Stale role assignment privilege escalation (ruzimboy bug)
- Global eSign template endpoints require ESIGN_GLOBAL_MANAGE permission
"""

from datetime import timedelta
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignPackage,
    EsignSigner,
    EsignStatus,
    EsignTemplate,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token


async def _give_carrier_access(
    db: AsyncSession, user: User, carrier: Client, role_name: str = "carrier_admin"
) -> None:
    """Give *user* legacy membership + a carrier-tier role on *carrier*.

    Required since the admin bypass has been removed — all users must have
    explicit carrier membership to access carrier-scoped endpoints.
    """
    membership_result = await db.exec(
        select(UserClientMembership).where(
            UserClientMembership.user_id == user.id,
            UserClientMembership.client_id == carrier.id,
        )
    )
    if membership_result.one_or_none() is None:
        db.add(
            UserClientMembership(
                user_id=user.id,
                client_id=carrier.id,
                access_scope="full",
            )
        )

    role_result = await db.exec(
        select(CarrierRole).where(CarrierRole.name == role_name)
    )
    role = role_result.one()
    ucr_result = await db.exec(
        select(UserCarrierRole).where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == carrier.id,
            UserCarrierRole.carrier_role_id == role.id,
        )
    )
    if ucr_result.one_or_none() is None:
        db.add(
            UserCarrierRole(
                user_id=user.id,
                carrier_id=carrier.id,
                carrier_role_id=role.id,
            )
        )
    await db.commit()


_MINIMAL_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R>>endobj\n"
    b"xref\n0 4\n"
    b"0000000000 65535 f\r\n"
    b"0000000009 00000 n\r\n"
    b"0000000058 00000 n\r\n"
    b"0000000115 00000 n\r\n"
    b"trailer<</Size 4/Root 1 0 R>>\n"
    b"startxref\n190\n%%EOF\n"
)


def _mock_s3():
    s3 = MagicMock()
    s3.object_exists.return_value = False
    s3.upload_file.return_value = True
    s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
    s3.download_file.return_value = _MINIMAL_PDF
    return s3


def _mock_pdf():
    pdf = MagicMock()
    pdf.generate_esign_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signed_document_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signatures_page_pdf.return_value = _MINIMAL_PDF
    return pdf


class TestCrossTenantTemplateAccess:
    """Regression tests for cross-tenant template isolation on agreement creation."""

    @pytest.mark.asyncio
    async def test_create_agreement_with_other_clients_template_returns_404(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """Creating an agreement using a template owned by a different client must return 404.

        This prevents a tenant from referencing and potentially leaking another
        tenant's template content by supplying its ID in the agreement payload.
        """
        # Client A owns the template
        client_a = Client(
            name="Client A Corp",
            usdot_number="1111001",
            driver_count=5,
            vehicle_count=5,
        )
        await client_a.save(db)

        template_a = EsignTemplate(
            client_id=client_a.id,
            name="Client A Contract",
            category="contract",
            s3_key="docs/client_a_contract.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template_a.save(db)

        # Client B tries to create an agreement using Client A's template
        client_b = Client(
            name="Client B Corp",
            usdot_number="1111002",
            driver_count=5,
            vehicle_count=5,
        )
        await client_b.save(db)

        # Admin must have explicit membership in client_b to reach the esign endpoint.
        await _give_carrier_access(db, admin_user, client_b)

        agreement_data = {
            "template_id": template_a.id,
            "entity_type": "driver",
            # No entity: this test is about the template, and a driver id
            # outside client B is refused before the template is looked at.
            "entity_id": 0,
            "signers": [
                {"name": "Test Signer", "email": "signer@example.com", "order": 1}
            ],
        }

        response = await client.post(
            f"/api/v1/carriers/{client_b.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "template not found" in response.json()["detail"].lower()


class TestIsGlobalPrivilegeEscalation:
    """Regression tests ensuring is_global cannot be set via the client-scoped endpoint."""

    @pytest.mark.asyncio
    async def test_create_template_with_is_global_true_is_ignored(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """Submitting is_global=True to the client-scoped create_template endpoint
        must be silently ignored; the resulting template must have is_global=False.
        """
        test_client = Client(
            name="Escalation Test Co",
            usdot_number="2222001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        # Admin must have explicit membership to access carrier-scoped endpoints.
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "Attempted Global Template",
                "s3_key": f"esign/attachments/{test_client.id}/u/test.pdf",
                "is_global": True,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["is_global"] is False, (
            "is_global must remain False even when the caller submits True"
        )


class TestSignatureDataValidation:
    """Regression tests for signature_data field validation on the signing endpoint."""

    @pytest.fixture
    async def _signing_setup(self, db):
        """Creates the minimal DB objects needed to reach the signature-validation layer."""
        test_client = Client(
            name="Validation Test Co",
            usdot_number="3333001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Validation Doc",
            category="contract",
            s3_key="docs/validation.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Validation Signer",
            email="validation@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        return agreement, signer

    @pytest.mark.asyncio
    async def test_sign_document_oversized_signature_data_returns_422(
        self, client: AsyncClient, db, _signing_setup
    ):
        """A signature_data value exceeding 500,000 characters must be rejected with 422."""
        agreement, signer = _signing_setup

        oversized_signature = "data:image/png;base64," + ("A" * 500_001)

        payload = {
            "signer_name": "Validation Signer",
            "signature_data": oversized_signature,
            "user_agent": "Mozilla/5.0",
        }

        response = await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
            json=payload,
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_sign_document_invalid_signature_format_returns_422(
        self, client: AsyncClient, db, _signing_setup
    ):
        """A signature_data value not starting with 'data:image/' must be rejected with 422."""
        agreement, signer = _signing_setup

        payload = {
            "signer_name": "Validation Signer",
            "signature_data": "not-a-data-uri",
            "user_agent": "Mozilla/5.0",
        }

        response = await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
            json=payload,
        )

        assert response.status_code == 422


class TestSignerNameCaseInsensitiveMatching:
    """Regression tests confirming signer name comparison is case-insensitive."""

    @pytest.mark.asyncio
    async def test_sign_document_lowercase_name_does_not_trigger_name_mismatch(
        self, client: AsyncClient, db
    ):
        """Submitting signer_name in lowercase when the stored name is title-case
        must NOT produce a name-mismatch rejection (the comparison is case-insensitive).
        """
        test_client = Client(
            name="Case Insensitive Co",
            usdot_number="4444001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Case Test Doc",
            category="contract",
            s3_key="docs/case_test.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        # Stored name uses title-case
        signer = EsignSigner(
            agreement_id=agreement.id,
            name="John Doe",
            email="john@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        # Submit with fully lowercase name
        payload = {
            "signer_name": "john doe",
            "signature_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA",
            "user_agent": "Mozilla/5.0",
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        # Must not be rejected with "mismatch" — either succeeds or fails for
        # another reason (e.g. S3/PDF), but name mismatch (400 + "mismatch") must
        # not occur.
        if response.status_code == 400:
            detail = response.json().get("detail", "")
            assert "mismatch" not in detail.lower(), (
                f"Expected no name-mismatch rejection for case-insensitive name, "
                f"but got: {detail}"
            )


class TestAgreementListTokenLeak:
    """Regression tests ensuring signer token is not exposed in agreement list responses."""

    @pytest.mark.asyncio
    async def test_list_agreements_signers_do_not_expose_token(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """GET /agreements must NOT include the secret signing token in any signer object."""
        test_client = Client(
            name="Token Leak Test Co",
            usdot_number="5555001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Token Leak Doc",
            category="contract",
            s3_key="docs/token-leak.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Token Leak Signer",
            email="tokenleak@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        page = response.json()
        agreements = page["items"]
        assert len(agreements) >= 1

        for agreement_data in agreements:
            for signer_data in agreement_data.get("signers", []):
                assert "token" not in signer_data, (
                    "Signer token must not appear in agreement list response"
                )


class TestPackageListTokenLeak:
    """Regression tests ensuring signer_token is not exposed in package list/detail responses."""

    @pytest.mark.asyncio
    async def test_list_packages_does_not_expose_signer_token(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """GET /packages must NOT include signer_token in any package object."""
        test_client = Client(
            name="Package Token Leak Co",
            usdot_number="6666001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Token Leak Doc",
            category="contract",
            s3_key="docs/pkg-token-leak.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        package = EsignPackage(
            client_id=test_client.id,
            name="Token Leak Package",
            entity_type="driver",
            entity_id=1,
            signer_name="Pkg Signer",
            signer_email="pkgsigner@example.com",
            status="pending",
        )
        await package.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            package_id=package.id,
            package_order=1,
        )
        await agreement.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/packages",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        page = response.json()
        packages = page["items"]
        assert len(packages) >= 1

        for package_data in packages:
            assert "signer_token" not in package_data, (
                "signer_token must not appear in package list response"
            )

    @pytest.mark.asyncio
    async def test_get_package_does_not_expose_signer_token(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """GET /packages/{package_id} must NOT include signer_token in the response."""
        test_client = Client(
            name="Package Detail Token Leak Co",
            usdot_number="6666002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Detail Token Leak Doc",
            category="contract",
            s3_key="docs/pkg-detail-token-leak.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        package = EsignPackage(
            client_id=test_client.id,
            name="Detail Token Leak Package",
            entity_type="driver",
            entity_id=1,
            signer_name="Detail Pkg Signer",
            signer_email="detailpkg@example.com",
            status="pending",
        )
        await package.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/packages/{package.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        package_data = response.json()
        assert "signer_token" not in package_data, (
            "signer_token must not appear in package detail response"
        )


# ---------------------------------------------------------------------------
# NON_ADMIN_ROLES used by TestGlobalEsignTemplatesAdminOnly
#
# RBV2.7: User.role is now typed to SystemRoleEnum. The legacy recruiter/client/
# dispatcher/compliance_officer values are carrier-tier roles stored in
# user_carrier_roles, not on User.role. Only SystemRoleEnum values are accepted.
#
# The global esign endpoints are gated by system.audit.view:
#   super_admin  → has it (200 ✓)
#   admin        → has it (200 ✓)
#   manager      → has it (200 — policy elevation in RBV2; no longer 403)
#   user         → does NOT have it (403 ✓)
#
# We parametrize with [SystemRoleEnum.user] which is the only non-admin
# system role that should be denied.
# ---------------------------------------------------------------------------
NON_ADMIN_ROLES = [
    SystemRoleEnum.user,
]


class TestStaleRoleAssignmentDoesNotEscalate:
    """
    Regression test for the ruzimboy privilege-escalation bug.

    Under RBAC v2 the authoritative system role is the denormalized
    ``users.system_role`` column (mapped to ``User.role``).  Admin bypass is
    decided purely from that column, so demoting a user by assigning a
    non-admin ``SystemRoleEnum`` value revokes privileges atomically without
    any junction-row cleanup.  This regression test pins that behaviour.
    """

    @pytest.mark.asyncio
    async def test_demoted_user_loses_admin_bypass(self, db, client: AsyncClient):
        # 1. Create user as super_admin.
        user = User(
            email="ruzimboy-regression@example.com",
            first_name="Ruzimboy",
            last_name="Regression",
            role=SystemRoleEnum.super_admin,
            is_active=True,
        )
        await user.save(db)

        # 2. Demote by setting the authoritative column directly.
        user.role = SystemRoleEnum.user
        await user.save(db)

        # 3. The demoted user must get 403 on an admin-only endpoint.
        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
        response = await client.get(
            "/api/v1/esign/global-templates",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 403, (
            f"Expected 403 for demoted user, got {response.status_code}. "
            "Admin bypass is still granted after system_role demotion."
        )


class TestGlobalEsignTemplatesAdminOnly:
    """
    Policy lock-in: every system.audit.view-gated endpoint must return 403
    for SystemRoleEnum.user, and 200 for admin/super_admin.

    RBV2.7: The gate is require_system_permission("system.audit.view").
    Roles that have this permission: super_admin, admin, manager.
    Roles that do NOT have this permission: user (SystemRoleEnum.user).
    We parametrize with NON_ADMIN_ROLES = [SystemRoleEnum.user].
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", NON_ADMIN_ROLES)
    async def test_non_admin_role_cannot_list_global_templates(
        self, db, client: AsyncClient, role: SystemRoleEnum
    ):
        user = User(
            email=f"nonadmin-{role.value}@example.com",
            first_name="NonAdmin",
            last_name=role.value,
            role=role,
            is_active=True,
        )
        await user.save(db)

        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
        headers = {"Authorization": f"Bearer {token}"}

        response = await client.get("/api/v1/esign/global-templates", headers=headers)
        assert response.status_code == 403, (
            f"GET /esign/global-templates returned {response.status_code} for role={role.value}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", NON_ADMIN_ROLES)
    async def test_non_admin_role_cannot_get_global_template_by_id(
        self, db, client: AsyncClient, role: SystemRoleEnum
    ):
        user = User(
            email=f"nonadmin-get-{role.value}@example.com",
            first_name="NonAdmin",
            last_name=role.value,
            role=role,
            is_active=True,
        )
        await user.save(db)

        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
        headers = {"Authorization": f"Bearer {token}"}

        # 999999 is non-existent; 403 must fire before the DB lookup.
        response = await client.get(
            "/api/v1/esign/global-templates/999999", headers=headers
        )
        assert response.status_code == 403, (
            f"GET /esign/global-templates/999999 returned {response.status_code} for role={role.value}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", NON_ADMIN_ROLES)
    async def test_non_admin_role_cannot_create_global_template(
        self, db, client: AsyncClient, role: SystemRoleEnum
    ):
        user = User(
            email=f"nonadmin-post-{role.value}@example.com",
            first_name="NonAdmin",
            last_name=role.value,
            role=role,
            is_active=True,
        )
        await user.save(db)

        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
        headers = {"Authorization": f"Bearer {token}"}

        response = await client.post(
            "/api/v1/esign/global-templates",
            json={"name": "X", "category": "other", "content_html": "<p>x</p>"},
            headers=headers,
        )
        assert response.status_code == 403, (
            f"POST /esign/global-templates returned {response.status_code} for role={role.value}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", NON_ADMIN_ROLES)
    async def test_non_admin_role_cannot_patch_global_template(
        self, db, client: AsyncClient, role: SystemRoleEnum
    ):
        user = User(
            email=f"nonadmin-patch-{role.value}@example.com",
            first_name="NonAdmin",
            last_name=role.value,
            role=role,
            is_active=True,
        )
        await user.save(db)

        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
        headers = {"Authorization": f"Bearer {token}"}

        response = await client.patch(
            "/api/v1/esign/global-templates/999999",
            json={"name": "Y"},
            headers=headers,
        )
        assert response.status_code == 403, (
            f"PATCH /esign/global-templates/999999 returned {response.status_code} for role={role.value}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", NON_ADMIN_ROLES)
    async def test_non_admin_role_cannot_delete_global_template(
        self, db, client: AsyncClient, role: SystemRoleEnum
    ):
        user = User(
            email=f"nonadmin-delete-{role.value}@example.com",
            first_name="NonAdmin",
            last_name=role.value,
            role=role,
            is_active=True,
        )
        await user.save(db)

        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
        headers = {"Authorization": f"Bearer {token}"}

        response = await client.delete(
            "/api/v1/esign/global-templates/999999",
            headers=headers,
        )
        assert response.status_code == 403, (
            f"DELETE /esign/global-templates/999999 returned {response.status_code} for role={role.value}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", NON_ADMIN_ROLES)
    async def test_non_admin_role_cannot_upload_global_template(
        self, db, client: AsyncClient, role: SystemRoleEnum
    ):
        user = User(
            email=f"nonadmin-upload-{role.value}@example.com",
            first_name="NonAdmin",
            last_name=role.value,
            role=role,
            is_active=True,
        )
        await user.save(db)

        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
        headers = {"Authorization": f"Bearer {token}"}

        response = await client.post(
            "/api/v1/esign/global-templates/upload",
            files={"file": ("test.pdf", _MINIMAL_PDF, "application/pdf")},
            data={"name": "Test Upload"},
            headers=headers,
        )
        assert response.status_code == 403, (
            f"POST /esign/global-templates/upload returned {response.status_code} for role={role.value}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", NON_ADMIN_ROLES)
    async def test_non_admin_role_cannot_preview_pdf(
        self, db, client: AsyncClient, role: SystemRoleEnum
    ):
        user = User(
            email=f"nonadmin-preview-{role.value}@example.com",
            first_name="NonAdmin",
            last_name=role.value,
            role=role,
            is_active=True,
        )
        await user.save(db)

        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
        headers = {"Authorization": f"Bearer {token}"}

        response = await client.post(
            "/api/v1/esign/preview-pdf",
            json={
                "template_name": "x",
                "html": "<p>x</p>",
                "fields_definition": {"sections": []},
            },
            headers=headers,
        )
        assert response.status_code == 403, (
            f"POST /esign/preview-pdf returned {response.status_code} for role={role.value}"
        )

    @pytest.mark.asyncio
    async def test_admin_can_list_global_templates(
        self, client: AsyncClient, admin_token: str
    ):
        response = await client.get(
            "/api/v1/esign/global-templates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200, (
            f"Expected 200 for admin on GET /esign/global-templates, got {response.status_code}"
        )

    @pytest.mark.asyncio
    async def test_super_admin_can_list_global_templates(
        self, client: AsyncClient, super_admin_token: str
    ):
        response = await client.get(
            "/api/v1/esign/global-templates",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200, (
            f"Expected 200 for super_admin on GET /esign/global-templates, got {response.status_code}"
        )


class TestAgreementEntityBelongsToCarrier:
    """Signing names the agreement's driver in the carrier's notification, so
    another carrier's driver id leaked that driver's name (ENG-993)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["agreements", "packages"])
    async def test_another_carriers_driver_is_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        route: str,
    ):
        from fleetmule_core.models.driver import Driver

        ours = Client(name="Ours", usdot_number=f"ESE{route[:4]}1")
        theirs = Client(name="Theirs", usdot_number=f"ESE{route[:4]}2")
        await ours.save(db)
        await theirs.save(db)
        await _give_carrier_access(db, admin_user, ours)
        foreign = Driver(client_id=theirs.id, first_name="Foreign", last_name="Driver")
        await foreign.save(db)
        template = EsignTemplate(
            client_id=ours.id,
            name="T",
            content_html="<p>x</p>",
            status=EsignStatus.active,
        )
        await template.save(db)
        body = {
            "entity_type": "candidate",
            "entity_id": foreign.id,
            "signers": [{"name": "S", "email": "s@example.com", "order": 1}],
        }
        body.update(
            {"template_id": template.id}
            if route == "agreements"
            else {"template_ids": [template.id], "name": "P"}
        )

        response = await client.post(
            f"/api/v1/carriers/{ours.id}/esign/{route}",
            json=body,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404, response.text
        assert "Foreign" not in response.text
