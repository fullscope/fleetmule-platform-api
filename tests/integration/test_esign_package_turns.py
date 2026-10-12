"""Sequential multi-recipient packages hand over one recipient at a time.

The next recipient gets one email with their own package link once the one
before them has signed every document — not one email per document — and every
door that reaches "the package's signer" (the public package page, Notify
Again, the copy-link route) means whoever the package is waiting on.
"""

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignPackage,
    EsignSigner,
    EsignSignerStatus,
    EsignStatus,
    EsignTemplate,
)
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.conftest import give_carrier_access

_PATCH_EMAIL = "fleetmule_core.integrations.email.get_email_service"


@pytest.fixture(autouse=True)
def _no_real_s3():
    """Signing opens an S3 client; keep these tests off the network."""
    with patch("fleetmule_core.integrations.s3.get_s3_service"):
        yield


_VALID_SIGNATURE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA"

_usdot_counter = 0


def _mock_email_service() -> MagicMock:
    svc = MagicMock()
    svc.send_esign_request.return_value = None
    svc.send_esign_package_request.return_value = None
    return svc


async def _make_carrier(db: AsyncSession) -> Client:
    global _usdot_counter
    _usdot_counter += 1
    carrier = Client(
        name="Package Turns Co",
        usdot_number=f"PKGTURN{_usdot_counter:05d}",
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


async def _make_sequential_package(
    db: AsyncSession, carrier: Client, *, documents: int = 2
) -> tuple[EsignPackage, list[EsignAgreement], dict[str, list[EsignSigner]]]:
    """A package of *documents* agreements, each signed by Alice then Bob."""
    package = EsignPackage(
        client_id=carrier.id,
        name="Onboarding",
        entity_type="driver",
        entity_id=1,
        signer_name="Alice",
        signer_email="alice@example.com",
    )
    await package.save(db)

    agreements: list[EsignAgreement] = []
    signers: dict[str, list[EsignSigner]] = {"alice": [], "bob": []}
    for idx in range(documents):
        template = EsignTemplate(
            client_id=carrier.id,
            name=f"Doc {idx + 1}",
            category="contract",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)
        agreement = EsignAgreement(
            client_id=carrier.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            package_id=package.id,
            package_order=idx + 1,
            signer_order_mode="sequential",
        )
        await agreement.save(db)
        for key, name, order in (("alice", "Alice", 1), ("bob", "Bob", 2)):
            signer = EsignSigner(
                agreement_id=agreement.id,
                name=name,
                email=f"{key}@example.com",
                order=order,
            )
            await signer.save(db)
            signers[key].append(signer)
        db.expire(agreement, ["signers"])
        agreements.append(agreement)
    db.expire(package, ["agreements"])
    return package, agreements, signers


async def _sign(
    client: AsyncClient, agreement: EsignAgreement, signer: EsignSigner
) -> None:
    response = await client.post(
        f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
        json={
            "signer_name": signer.name,
            "signature_data": _VALID_SIGNATURE,
            "user_agent": "pytest",
        },
    )
    assert response.status_code == 200, response.text


async def _mark_signed(db: AsyncSession, *signers: EsignSigner) -> None:
    for signer in signers:
        signer.status = EsignSignerStatus.signed
        await signer.save(db)


class TestSigningHandsOverThePackage:
    @pytest.mark.asyncio
    async def test_next_recipient_is_emailed_once_after_the_first_signs_everything(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db)
        package, agreements, signers = await _make_sequential_package(db, carrier)
        mock_svc = _mock_email_service()

        with patch(_PATCH_EMAIL, return_value=mock_svc):
            await _sign(client, agreements[0], signers["alice"][0])

            # Alice still has a document left: nobody is emailed yet, and in
            # particular Bob gets no per-document email for Doc 1.
            mock_svc.send_esign_request.assert_not_called()
            mock_svc.send_esign_package_request.assert_not_called()

            await _sign(client, agreements[1], signers["alice"][1])

        mock_svc.send_esign_request.assert_not_called()
        mock_svc.send_esign_package_request.assert_called_once()
        kwargs = mock_svc.send_esign_package_request.call_args.kwargs
        assert kwargs["signer_email"] == "bob@example.com"
        assert kwargs["document_count"] == 2
        assert kwargs["document_names"] == ["Doc 1", "Doc 2"]
        assert kwargs["signing_url"].endswith(
            f"/sign/package/{package.uuid}/{signers['bob'][0].token}"
        )

    @pytest.mark.asyncio
    async def test_last_recipient_signing_emails_nobody(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db)
        _, agreements, signers = await _make_sequential_package(db, carrier)
        await _mark_signed(db, *signers["alice"])

        mock_svc = _mock_email_service()
        with patch(_PATCH_EMAIL, return_value=mock_svc):
            # Bob's first document completes Doc 1; Doc 2 still waits on him.
            with (
                patch("fleetmule_core.integrations.s3.get_s3_service"),
                patch("fleetmule_core.services.docs.pdf.pdf_service"),
            ):
                await _sign(client, agreements[0], signers["bob"][0])

        mock_svc.send_esign_request.assert_not_called()
        mock_svc.send_esign_package_request.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_single_sequential_agreement_still_emails_the_next_signer(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Regression guard: only package documents changed hands-over."""
        carrier = await _make_carrier(db)
        template = EsignTemplate(
            client_id=carrier.id,
            name="Standalone",
            category="contract",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)
        agreement = EsignAgreement(
            client_id=carrier.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            signer_order_mode="sequential",
        )
        await agreement.save(db)
        alice = EsignSigner(
            agreement_id=agreement.id, name="Alice", email="alice@example.com", order=1
        )
        await alice.save(db)
        bob = EsignSigner(
            agreement_id=agreement.id, name="Bob", email="bob@example.com", order=2
        )
        await bob.save(db)
        db.expire(agreement, ["signers"])

        mock_svc = _mock_email_service()
        with patch(_PATCH_EMAIL, return_value=mock_svc):
            await _sign(client, agreement, alice)

        mock_svc.send_esign_package_request.assert_not_called()
        mock_svc.send_esign_request.assert_called_once()
        kwargs = mock_svc.send_esign_request.call_args.kwargs
        assert kwargs["signer_email"] == "bob@example.com"
        assert kwargs["signing_url"].endswith(f"/sign/{agreement.uuid}/{bob.token}")


class TestPublicPackagePage:
    @pytest.mark.asyncio
    async def test_the_package_token_opens_the_first_recipients_documents(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db)
        package, _, signers = await _make_sequential_package(db, carrier)
        # Read before the request: its commit expires the shared session's rows.
        alice_tokens = [str(s.token) for s in signers["alice"]]

        response = await client.get(
            f"/api/v1/public/sign/package/{package.uuid}/{package.signer_token}"
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["signer_email"] == "alice@example.com"
        assert [d["signer_token"] for d in body["documents"]] == alice_tokens
        assert body["current_document_index"] == 0
        assert body["total_documents"] == 2

    @pytest.mark.asyncio
    async def test_a_later_recipients_link_opens_their_own_documents(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db)
        package, _, signers = await _make_sequential_package(db, carrier)
        await _mark_signed(db, *signers["alice"])
        bob_tokens = [str(s.token) for s in signers["bob"]]

        response = await client.get(
            f"/api/v1/public/sign/package/{package.uuid}/{bob_tokens[0]}"
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["signer_name"] == "Bob"
        assert body["signer_email"] == "bob@example.com"
        assert [d["signer_token"] for d in body["documents"]] == bob_tokens
        assert body["completed_documents"] == 0
        assert body["current_document_index"] == 0

    @pytest.mark.asyncio
    async def test_a_token_from_outside_the_package_is_not_found(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db)
        package, _, _ = await _make_sequential_package(db, carrier)
        other_package, _, other_signers = await _make_sequential_package(db, carrier)

        for token in (
            uuid4(),
            other_package.signer_token,
            other_signers["bob"][0].token,
        ):
            response = await client.get(
                f"/api/v1/public/sign/package/{package.uuid}/{token}"
            )
            assert response.status_code == 404, token
            assert response.json()["detail"] == "Package not found"


class TestManagerDoorsFollowTheTurn:
    @pytest.mark.asyncio
    async def test_notify_reminds_the_recipient_whose_turn_it_is(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        package, _, signers = await _make_sequential_package(db, carrier)
        await _mark_signed(db, *signers["alice"])
        expected_url_tail = f"/sign/package/{package.uuid}/{signers['bob'][0].token}"

        mock_svc = _mock_email_service()
        with patch(_PATCH_EMAIL, return_value=mock_svc):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text
        mock_svc.send_esign_package_request.assert_called_once()
        kwargs = mock_svc.send_esign_package_request.call_args.kwargs
        assert kwargs["signer_email"] == "bob@example.com"
        assert kwargs["signing_url"].endswith(expected_url_tail)

    @pytest.mark.asyncio
    async def test_signing_link_is_for_the_recipient_whose_turn_it_is(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        package, _, signers = await _make_sequential_package(db, carrier)
        url = f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/signing-link"
        headers = {"Authorization": f"Bearer {admin_token}"}
        package_token = str(package.signer_token)
        bob_token = str(signers["bob"][0].token)

        before = await client.get(url, headers=headers)
        assert before.status_code == 200, before.text
        assert before.json()["signer_token"] == package_token

        await _mark_signed(db, *signers["alice"])
        after = await client.get(url, headers=headers)
        assert after.status_code == 200, after.text
        assert after.json()["signer_token"] == bob_token
