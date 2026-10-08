"""A document file may only point at its own carrier's objects (ENG-1000).

``POST .../documents/{id}/files`` records an ``s3_key`` the client supplies,
and ``GET .../files/{fid}/download`` presigns whatever key the row holds, so a
key from another carrier's prefix was a read of that carrier's file.
"""

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.esign import EsignAgreement, EsignStatus, EsignTemplate
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.utils.s3_keys import (
    is_agreement_key_of_carrier,
    is_carrier_s3_key,
    is_server_filed_document_key,
)
from tests.conftest import give_carrier_access


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name=f"Keys {usdot}", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _document(db: AsyncSession, carrier: Client) -> EntityDocument:
    document = EntityDocument(
        client_id=carrier.id,
        entity_type=EntityType.carrier,
        entity_id=carrier.id,
        document_type="Insurance",
    )
    await document.save(db)
    return document


async def _agreement(db: AsyncSession, carrier: Client) -> EsignAgreement:
    template = EsignTemplate(
        client_id=carrier.id,
        name="Keys Doc",
        category="contract",
        s3_key=f"esign/{carrier.id}/keys.pdf",
        fields_definition={},
        status=EsignStatus.active,
    )
    await template.save(db)
    agreement = EsignAgreement(
        client_id=carrier.id,
        template_id=template.id,
        entity_type="driver",
        entity_id=1,
        status="completed",
    )
    await agreement.save(db)
    return agreement


def _files_url(carrier_id: int, document_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/documents/{document_id}/files"


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def s3():
    service = MagicMock()
    service.object_exists.return_value = True
    service.get_presigned_download_url.return_value = "https://signed.example/x"
    with patch("src.api.v1.endpoints.documents.get_s3_service", return_value=service):
        yield service


class TestIsCarrierS3Key:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("clients/7/driver/1/CDL/cdl.pdf", True),
            ("clients/8/driver/1/CDL/cdl.pdf", False),
            # A carrier id that is a prefix of another's.
            ("clients/71/driver/1/CDL/cdl.pdf", False),
            ("clients/7/../8/driver/1/cdl.pdf", False),
            ("clients/7/x\x00.pdf", False),
            ("esign/attachments/7/a.pdf", False),
            ("", False),
            (None, False),
        ],
    )
    def test_only_the_carriers_own_prefix(self, key, expected):
        assert is_carrier_s3_key(key, 7) is expected


class TestIsServerFiledDocumentKey:
    """Every prefix a writer of ``EntityDocumentFile`` files under, per carrier.

    ``clients/{id}/`` is the upload layout (also core's screening, clearinghouse
    and generated system documents). ``documents/generated/{id}/`` is core's
    template rendering, ``permits/{id}/`` the permit document service.
    """

    @pytest.mark.parametrize(
        "key",
        [
            "clients/7/driver/1/CDL/cdl.pdf",
            "documents/generated/7/offer_20261001.pdf",
            "permits/7/3/9/permit.pdf",
        ],
    )
    def test_own_prefix_is_allowed_and_a_neighbours_is_not(self, key):
        assert is_server_filed_document_key(key, 7) is True
        other = key.replace("/7/", "/8/", 1)
        assert other != key
        assert is_server_filed_document_key(other, 7) is False
        # A carrier id that is a prefix of another's.
        assert is_server_filed_document_key(key.replace("/7/", "/71/", 1), 7) is False

    @pytest.mark.parametrize(
        "key",
        [
            "documents/generated/7/../8/x.pdf",
            "permits/7/x\x00.pdf",
            "esign/agreements/00000000-0000-0000-0000-000000000000/signed.pdf",
            "documents/7/x.pdf",
            "",
            None,
        ],
    )
    def test_nothing_else_is_allowed(self, key):
        assert is_server_filed_document_key(key, 7) is False


class TestIsAgreementKeyOfCarrier:
    @pytest.mark.asyncio
    async def test_the_owner_is_the_agreements_client(self, db: AsyncSession):
        mine = await _carrier(db, "KEYS020")
        theirs = await _carrier(db, "KEYS021")
        agreement = await _agreement(db, mine)
        key = f"esign/agreements/{agreement.uuid}/signed.pdf"

        assert await is_agreement_key_of_carrier(db, key, mine.id) is True
        assert await is_agreement_key_of_carrier(db, key, theirs.id) is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "suffix",
        [
            "00000000-0000-0000-0000-000000000000/signed.pdf",  # no such agreement
            "not-a-uuid-not-a-uuid-not-a-uuid-not-a-u/signed.pdf",
            "{uuid}/nested/signed.pdf",
            "{uuid}/../{uuid}/signed.pdf",
            "{uuid}/",
        ],
    )
    async def test_anything_but_one_file_of_a_real_agreement_is_refused(
        self, db: AsyncSession, suffix: str
    ):
        mine = await _carrier(db, "KEYS022")
        agreement = await _agreement(db, mine)
        key = "esign/agreements/" + suffix.replace("{uuid}", str(agreement.uuid))

        assert await is_agreement_key_of_carrier(db, key, mine.id) is False


class TestRecordDocumentFile:
    @pytest.mark.asyncio
    async def test_another_carriers_key_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _carrier(db, "KEYS001")
        theirs = await _carrier(db, "KEYS002")
        await give_carrier_access(db, admin_user, mine)
        document = await _document(db, mine)

        resp = await client.post(
            _files_url(mine.id, document.id),
            json={
                "s3_key": f"clients/{theirs.id}/driver/1/CDL/cdl.pdf",
                "filename": "cdl.pdf",
                "mime_type": "application/pdf",
            },
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400, resp.text
        assert resp.json()["detail"] == "Invalid file reference."

    @pytest.mark.asyncio
    async def test_the_carriers_own_key_is_recorded(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _carrier(db, "KEYS003")
        await give_carrier_access(db, admin_user, mine)
        document = await _document(db, mine)
        key = f"clients/{mine.id}/carrier/{mine.id}/Insurance/coi.pdf"

        resp = await client.post(
            _files_url(mine.id, document.id),
            json={"s3_key": key, "filename": "coi.pdf", "mime_type": "application/pdf"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 201, resp.text
        assert resp.json()["s3_key"] == key


class TestDownloadDocumentFile:
    @pytest.mark.asyncio
    async def test_a_stored_foreign_key_answers_like_a_missing_file(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        s3: MagicMock,
    ):
        """Rows written before the check still hold whatever key was sent."""
        mine = await _carrier(db, "KEYS004")
        theirs = await _carrier(db, "KEYS005")
        await give_carrier_access(db, admin_user, mine)
        document = await _document(db, mine)
        row = EntityDocumentFile(
            document_id=document.id,
            s3_key=f"clients/{theirs.id}/driver/1/CDL/cdl.pdf",
            filename="cdl.pdf",
            mime_type="application/pdf",
        )
        await row.save(db)

        resp = await client.get(
            f"{_files_url(mine.id, document.id)}/{row.id}/download",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 404, resp.text
        # Refused before the existence check, which would say whether the
        # other carrier's object exists.
        s3.object_exists.assert_not_called()
        s3.get_presigned_download_url.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_carriers_own_file_is_signed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        s3: MagicMock,
    ):
        mine = await _carrier(db, "KEYS006")
        await give_carrier_access(db, admin_user, mine)
        document = await _document(db, mine)
        key = f"clients/{mine.id}/carrier/{mine.id}/Insurance/coi.pdf"
        row = EntityDocumentFile(
            document_id=document.id,
            s3_key=key,
            filename="coi.pdf",
            mime_type="application/pdf",
        )
        await row.save(db)

        resp = await client.get(
            f"{_files_url(mine.id, document.id)}/{row.id}/download",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert s3.get_presigned_download_url.call_args.args[0] == key


class TestDownloadServerFiledFiles:
    """Rows the server files itself download for their own carrier only.

    Each key below is one a real writer produces: a linked eSign agreement
    artifact (``esign.py`` ``_create_linked_document``), a template-generated
    PDF (core ``docs/templates.py``) and a permit document
    (``permit_document_service``).
    """

    @staticmethod
    async def _key(db: AsyncSession, kind: str, owner: Client) -> str:
        if kind == "agreement":
            agreement = await _agreement(db, owner)
            return f"esign/agreements/{agreement.uuid}/signed.pdf"
        if kind == "generated":
            return f"documents/generated/{owner.id}/Offer_20261001.pdf"
        if kind == "permit":
            return f"permits/{owner.id}/3/9/permit.pdf"
        return f"clients/{owner.id}/carrier/{owner.id}/Insurance/coi.pdf"

    @staticmethod
    async def _get(client, db, token, carrier, key):
        document = await _document(db, carrier)
        row = EntityDocumentFile(
            document_id=document.id,
            s3_key=key,
            filename="f.pdf",
            mime_type="application/pdf",
        )
        await row.save(db)
        return await client.get(
            f"{_files_url(carrier.id, document.id)}/{row.id}/download",
            headers=_auth(token),
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["agreement", "generated", "permit", "upload"])
    async def test_the_carriers_own_is_signed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        s3: MagicMock,
        kind: str,
    ):
        mine = await _carrier(db, f"KEYS1{kind[:3].upper()}")
        await give_carrier_access(db, admin_user, mine)
        key = await self._key(db, kind, mine)

        resp = await self._get(client, db, admin_token, mine, key)

        assert resp.status_code == 200, resp.text
        assert s3.get_presigned_download_url.call_args.args[0] == key

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["agreement", "generated", "permit", "upload"])
    async def test_another_carriers_is_refused_before_s3_is_asked(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        s3: MagicMock,
        kind: str,
    ):
        mine = await _carrier(db, f"KEYS2{kind[:3].upper()}")
        theirs = await _carrier(db, f"KEYS3{kind[:3].upper()}")
        await give_carrier_access(db, admin_user, mine)
        key = await self._key(db, kind, theirs)

        resp = await self._get(client, db, admin_token, mine, key)

        assert resp.status_code == 404, resp.text
        s3.object_exists.assert_not_called()
        s3.get_presigned_download_url.assert_not_called()
