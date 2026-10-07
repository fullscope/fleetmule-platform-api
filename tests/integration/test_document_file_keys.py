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
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.utils.s3_keys import is_carrier_s3_key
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
