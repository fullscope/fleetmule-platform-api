"""
Integration tests for the parallel signing mode in the eSign feature.

Covers the following scenarios:
1. Agreement creation with signer_order_mode="parallel" via the API.
2. Turn validation is skipped in parallel mode (signer B can sign before signer A).
3. Turn validation is still enforced in sequential mode (regression guard).
4. Full completion in parallel mode (both signers sign, agreement becomes completed).
5. Template default_signer_order_mode is inherited when no mode is specified on the agreement.
6. Backward compatibility: agreements without signer_order_mode default to "sequential".
7. Single signer in parallel mode works identically to sequential (normal completion).
"""

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementStatus,
    EsignSigner,
    EsignSignerStatus,
    EsignStatus,
    EsignTemplate,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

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

_VALID_SIGNATURE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA"


def _mock_s3():
    s3 = MagicMock()
    s3.object_exists.return_value = False
    s3.upload_file.return_value = True
    s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
    s3.download_file.return_value = _MINIMAL_PDF
    return s3


@pytest.fixture(autouse=True)
def _no_real_s3():
    """``sign_esign_document`` builds the S3 service before it knows whether the
    signature completes the agreement, and the real one probes the bucket in its
    constructor. Partial-signing tests never reach an upload, but still need a
    stand-in or they fail with ``NoCredentialsError`` wherever AWS credentials
    are absent (CI). Tests that assert on the upload patch it again themselves.
    """
    with patch(
        "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
    ):
        yield


def _mock_pdf():
    pdf = MagicMock()
    pdf.generate_esign_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signed_document_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signatures_page_pdf.return_value = _MINIMAL_PDF
    return pdf


async def _make_carrier(db: AsyncSession, *, usdot: str, name: str) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=5,
    )
    await carrier.save(db)
    return carrier


async def _make_template(
    db: AsyncSession,
    *,
    client_id: int,
    name: str = "Test Doc",
    default_signer_order_mode: str = "sequential",
) -> EsignTemplate:
    template = EsignTemplate(
        client_id=client_id,
        name=name,
        category="contract",
        # No s3_key → uses legacy PDF-certificate flow on completion
        fields_definition={},
        status=EsignStatus.active,
        default_signer_order_mode=default_signer_order_mode,
    )
    await template.save(db)
    return template


async def _make_agreement(
    db: AsyncSession,
    *,
    client_id: int,
    template_id: int,
    signer_order_mode: str = "sequential",
) -> EsignAgreement:
    agreement = EsignAgreement(
        client_id=client_id,
        template_id=template_id,
        entity_type="driver",
        entity_id=1,
        status="pending",
        signer_order_mode=signer_order_mode,
    )
    await agreement.save(db)
    return agreement


async def _make_signer(
    db: AsyncSession,
    *,
    agreement_id: int,
    name: str,
    email: str,
    order: int,
) -> EsignSigner:
    signer = EsignSigner(
        agreement_id=agreement_id,
        name=name,
        email=email,
        status="pending",
        order=order,
    )
    await signer.save(db)
    return signer


async def _sign(
    client: AsyncClient,
    *,
    agreement: EsignAgreement,
    signer: EsignSigner,
    name: str | None = None,
) -> int:
    """Submit a signature and return the HTTP status code."""
    payload = {
        "signer_name": name or signer.name,
        "signature_data": _VALID_SIGNATURE,
        "user_agent": "pytest",
    }
    response = await client.post(
        f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
        json=payload,
    )
    return response.status_code


# ---------------------------------------------------------------------------
# Test 1: Agreement creation with signer_order_mode="parallel"
# ---------------------------------------------------------------------------


class TestParallelAgreementCreation:
    """Verify that an agreement can be created with signer_order_mode=parallel."""

    @pytest.mark.asyncio
    async def test_create_agreement_with_parallel_mode_returns_correct_mode(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /esign/agreements with signer_order_mode=parallel must return parallel
        in the response body.
        """
        carrier = await _make_carrier(db, usdot="P1000001", name="Parallel Create Co")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        template = await _make_template(db, client_id=carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements",
            json={
                "template_id": template.id,
                "entity_type": "driver",
                "entity_id": 0,
                "signer_order_mode": "parallel",
                "signers": [
                    {"name": "Alice", "email": "alice@example.com", "order": 1},
                    {"name": "Bob", "email": "bob@example.com", "order": 2},
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["signer_order_mode"] == "parallel"


# ---------------------------------------------------------------------------
# Test 2: Turn validation skipped in parallel mode
# ---------------------------------------------------------------------------


class TestParallelSigningTurnValidation:
    """Verify that turn order enforcement is skipped in parallel mode."""

    @pytest.mark.asyncio
    async def test_parallel_mode_signer_b_can_sign_before_signer_a(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """In parallel mode, the second signer (order=2) must be able to sign
        without waiting for the first signer (order=1) to sign first.

        The response must NOT be a 400 "Not your turn to sign". After signing,
        signer B's status must be 'signed' and the agreement status 'partially_signed'.
        """
        carrier = await _make_carrier(db, usdot="P2000001", name="Parallel Turn Co")
        template = await _make_template(db, client_id=carrier.id)
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            signer_order_mode="parallel",
        )
        signer_a = await _make_signer(
            db,
            agreement_id=agreement.id,
            name="Alice",
            email="alice@parallel.com",
            order=1,
        )
        signer_b = await _make_signer(
            db,
            agreement_id=agreement.id,
            name="Bob",
            email="bob@parallel.com",
            order=2,
        )

        # Signer B signs first — no mocking needed (partial signing avoids S3/PDF)
        status_code = await _sign(client, agreement=agreement, signer=signer_b)

        # Must not be "Not your turn"
        assert status_code != 400, (
            "Parallel mode must not reject signer B with 400 turn-order error"
        )
        assert status_code == 200

        # Re-fetch signer B and agreement to check DB state
        result = await db.exec(select(EsignSigner).where(EsignSigner.id == signer_b.id))
        signer_b_refreshed = result.one()
        assert signer_b_refreshed.status == EsignSignerStatus.signed, (
            f"Expected signer B status=signed, got {signer_b_refreshed.status}"
        )

        result = await db.exec(
            select(EsignAgreement).where(EsignAgreement.id == agreement.id)
        )
        agreement_refreshed = result.one()
        assert agreement_refreshed.status == EsignAgreementStatus.partially_signed, (
            f"Expected agreement status=partially_signed after signer B, "
            f"got {agreement_refreshed.status}"
        )

        # Signer A is still pending
        result = await db.exec(select(EsignSigner).where(EsignSigner.id == signer_a.id))
        signer_a_refreshed = result.one()
        assert signer_a_refreshed.status == EsignSignerStatus.pending

    @pytest.mark.asyncio
    async def test_sequential_mode_enforces_turn_order_regression(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """In sequential mode, the second signer (order=2) must NOT be able to sign
        before the first signer (order=1).  Returns 400 'Not your turn to sign'.

        This is a regression guard to confirm the turn check is not accidentally
        removed for the sequential code path while adding parallel support.
        """
        carrier = await _make_carrier(db, usdot="P2000002", name="Sequential Turn Co")
        template = await _make_template(db, client_id=carrier.id)
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            signer_order_mode="sequential",
        )
        await _make_signer(
            db,
            agreement_id=agreement.id,
            name="Alice",
            email="alice@sequential.com",
            order=1,
        )
        signer_b = await _make_signer(
            db,
            agreement_id=agreement.id,
            name="Bob",
            email="bob@sequential.com",
            order=2,
        )

        payload = {
            "signer_name": "Bob",
            "signature_data": _VALID_SIGNATURE,
            "user_agent": "pytest",
        }
        response = await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer_b.token}",
            json=payload,
        )

        assert response.status_code == 400
        assert "not your turn" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Test 4: Full completion in parallel mode
# ---------------------------------------------------------------------------


class TestParallelSigningFullCompletion:
    """Verify that a parallel-mode agreement reaches 'completed' when both signers sign."""

    @pytest.mark.asyncio
    async def test_parallel_agreement_completes_when_all_signers_sign(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Sign signer B first, then signer A.  After both have signed the agreement
        status must be 'completed'.

        S3 and PDF services are mocked because the completion path generates and
        uploads the final signed PDF certificate.
        """
        carrier = await _make_carrier(db, usdot="P4000001", name="Parallel Complete Co")
        template = await _make_template(db, client_id=carrier.id)
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            signer_order_mode="parallel",
        )
        signer_a = await _make_signer(
            db,
            agreement_id=agreement.id,
            name="Alice",
            email="alice@complete.com",
            order=1,
        )
        signer_b = await _make_signer(
            db,
            agreement_id=agreement.id,
            name="Bob",
            email="bob@complete.com",
            order=2,
        )

        # Step 1: signer B signs (agreement becomes partially_signed — no S3/PDF needed)
        status_code = await _sign(client, agreement=agreement, signer=signer_b)
        assert status_code == 200

        # Step 2: signer A signs (agreement completes — S3/PDF mocked)
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=_mock_s3(),
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            status_code = await _sign(client, agreement=agreement, signer=signer_a)

        assert status_code == 200

        # Both signers should be signed
        result = await db.exec(
            select(EsignSigner).where(EsignSigner.agreement_id == agreement.id)
        )
        all_signers = result.all()
        for s in all_signers:
            assert s.status == EsignSignerStatus.signed, (
                f"Signer {s.name} (order={s.order}) should be signed but is {s.status}"
            )

        # Agreement must be completed
        result = await db.exec(
            select(EsignAgreement).where(EsignAgreement.id == agreement.id)
        )
        agreement_refreshed = result.one()
        assert agreement_refreshed.status == EsignAgreementStatus.completed, (
            f"Expected agreement status=completed, got {agreement_refreshed.status}"
        )


# ---------------------------------------------------------------------------
# Test 5: Template default_signer_order_mode inheritance
# ---------------------------------------------------------------------------


class TestTemplateDefaultSignerOrderModeInheritance:
    """Verify that agreements inherit the template's default_signer_order_mode."""

    @pytest.mark.asyncio
    async def test_agreement_inherits_parallel_from_template_default(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When a template has default_signer_order_mode=parallel and the agreement
        creation request does NOT specify signer_order_mode, the agreement must
        inherit parallel from the template.
        """
        carrier = await _make_carrier(
            db, usdot="P5000001", name="Template Default Inherit Co"
        )
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        # Template with parallel as default
        template = await _make_template(
            db,
            client_id=carrier.id,
            name="Parallel Default Template",
            default_signer_order_mode="parallel",
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements",
            json={
                "template_id": template.id,
                "entity_type": "driver",
                "entity_id": 0,
                # signer_order_mode intentionally omitted to test inheritance
                "signers": [
                    {"name": "Alice", "email": "alice@inherit.com", "order": 1},
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["signer_order_mode"] == "parallel", (
            f"Expected signer_order_mode=parallel (inherited from template), "
            f"got {data['signer_order_mode']!r}"
        )


# ---------------------------------------------------------------------------
# Test 6: Backward compatibility — default is sequential
# ---------------------------------------------------------------------------


class TestBackwardCompatibilitySequentialDefault:
    """Verify that omitting signer_order_mode defaults to sequential."""

    @pytest.mark.asyncio
    async def test_agreement_without_signer_order_mode_defaults_to_sequential(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When neither the request nor the template specify signer_order_mode,
        the agreement must default to 'sequential' to preserve backward
        compatibility with existing integrations.
        """
        carrier = await _make_carrier(
            db, usdot="P6000001", name="Sequential Default Co"
        )
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        # Template without explicit default (uses field default "sequential")
        template = await _make_template(
            db,
            client_id=carrier.id,
            name="Sequential Default Template",
            # default_signer_order_mode omitted → defaults to "sequential"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements",
            json={
                "template_id": template.id,
                "entity_type": "driver",
                "entity_id": 0,
                # signer_order_mode intentionally omitted
                "signers": [
                    {"name": "Alice", "email": "alice@default.com", "order": 1},
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["signer_order_mode"] == "sequential", (
            f"Expected default signer_order_mode=sequential, "
            f"got {data['signer_order_mode']!r}"
        )


# ---------------------------------------------------------------------------
# Test 7: Single signer in parallel mode
# ---------------------------------------------------------------------------


class TestSingleSignerParallelMode:
    """Verify that parallel mode with a single signer completes normally."""

    @pytest.mark.asyncio
    async def test_single_signer_parallel_mode_completes_agreement(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A parallel agreement with only one signer must complete successfully
        when that signer signs.  No 'Not your turn' error must occur, and the
        agreement status must become 'completed'.

        S3 and PDF services are mocked because single-signer signing triggers the
        completion path which generates and uploads the final PDF.
        """
        carrier = await _make_carrier(
            db, usdot="P7000001", name="Parallel Single Signer Co"
        )
        template = await _make_template(db, client_id=carrier.id)
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            signer_order_mode="parallel",
        )
        signer = await _make_signer(
            db,
            agreement_id=agreement.id,
            name="Alice",
            email="alice@single.com",
            order=1,
        )

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=_mock_s3(),
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            status_code = await _sign(client, agreement=agreement, signer=signer)

        assert status_code == 200

        # Signer must be signed
        result = await db.exec(select(EsignSigner).where(EsignSigner.id == signer.id))
        signer_refreshed = result.one()
        assert signer_refreshed.status == EsignSignerStatus.signed

        # Agreement must be completed (single signer → no remaining signers)
        result = await db.exec(
            select(EsignAgreement).where(EsignAgreement.id == agreement.id)
        )
        agreement_refreshed = result.one()
        assert agreement_refreshed.status == EsignAgreementStatus.completed, (
            f"Expected agreement status=completed for single-signer parallel, "
            f"got {agreement_refreshed.status}"
        )
