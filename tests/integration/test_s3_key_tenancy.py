"""A carrier may only reference S3 objects that are its own (ENG-993).

Every carrier's files share one bucket and a presigned URL is minted for any
key it is handed, so each route that takes a key from a request body checks it
before storing it, and the routes that hand a stored key back check it again.
"""

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.esign import EsignTemplate
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.binder_service import fetch_document_file
from src.utils.s3_keys import (
    GLOBAL_TEMPLATE_PREFIX,
    is_carrier_key,
    names_other_carrier,
)


async def _carrier(db: AsyncSession, usdot: str, owner: User | None = None) -> Client:
    carrier = Client(name=f"Carrier {usdot}", usdot_number=usdot)
    await carrier.save(db)
    if owner is not None:
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    return carrier


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestKeyRules:
    @pytest.mark.parametrize(
        "key",
        [
            "clients/7/driver/1/CDL/cdl.pdf",
            "esign/7/x.pdf",
            "esign/attachments/7/u/x.pdf",
        ],
    )
    def test_own_upload_prefixes_are_the_carriers(self, key: str):
        assert is_carrier_key(key, 7)
        assert not names_other_carrier(key, 7)

    @pytest.mark.parametrize(
        "key",
        [
            "clients/70/driver/1/CDL/cdl.pdf",
            "clients/8/x.pdf",
            "esign/attachments/8/u/x.pdf",
            "permits/8/1/2/permit.pdf",
            "documents/generated/8/x.pdf",
            "clients/7/../8/x.pdf",
        ],
    )
    def test_another_carriers_key_is_neither(self, key: str):
        assert not is_carrier_key(key, 7)
        assert names_other_carrier(key, 7)

    @pytest.mark.parametrize(
        "key",
        [
            "esign/agreements/0b8e/signed.pdf",
            "pev/consent-docs/12/x.pdf",
            "permits/7/1/2/permit.pdf",
            GLOBAL_TEMPLATE_PREFIX + "u/x.pdf",
        ],
    )
    def test_server_written_layouts_are_not_refused_on_read(self, key: str):
        """Read-time refusal must not hide files the platform itself filed."""
        assert not names_other_carrier(key, 7)
        assert not is_carrier_key(key, 7)

    def test_shared_prefix_is_only_admitted_where_asked(self):
        key = GLOBAL_TEMPLATE_PREFIX + "u/x.pdf"
        assert is_carrier_key(key, 7, shared=(GLOBAL_TEMPLATE_PREFIX,))
        assert not is_carrier_key(key, 7)


class TestDocumentFileKeys:
    async def _document(self, db: AsyncSession, carrier: Client) -> EntityDocument:
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.carrier,
            entity_id=carrier.id,
            document_type="Insurance",
            status=DocumentStatus.valid,
        )
        await doc.save(db)
        return doc

    def _file(self, key: str) -> dict:
        return {"s3_key": key, "filename": "x.pdf", "mime_type": "application/pdf"}

    @pytest.mark.asyncio
    async def test_create_with_own_key_succeeds(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "S3K0001", admin_user)
        doc = await self._document(db, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/{doc.id}/files",
            json=self._file(f"clients/{carrier.id}/carrier/{carrier.id}/x.pdf"),
            headers=_auth(admin_token),
        )

        assert resp.status_code == 201, resp.text

    @pytest.mark.asyncio
    async def test_create_with_another_carriers_key_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "S3K0002", admin_user)
        other = await _carrier(db, "S3K0003")
        doc = await self._document(db, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/{doc.id}/files",
            json=self._file(f"clients/{other.id}/binders/cover-logo.png"),
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422, resp.text
        stored = await db.exec(
            select(EntityDocumentFile).where(EntityDocumentFile.document_id == doc.id)
        )
        assert stored.all() == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("key_for", "expected"),
        [("other", 410), ("agreement", 200), ("own", 200)],
    )
    async def test_download_of_a_stored_key(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        key_for: str,
        expected: int,
    ):
        """A foreign key stored before the check is answered as missing;
        the platform's own layouts outside ``clients/`` still download."""
        carrier = await _carrier(db, "S3K0004", admin_user)
        other = await _carrier(db, "S3K0005")
        doc = await self._document(db, carrier)
        key = {
            "other": f"clients/{other.id}/driver/1/CDL/cdl.pdf",
            "agreement": "esign/agreements/0b8e/signed.pdf",
            "own": f"clients/{carrier.id}/carrier/{carrier.id}/x.pdf",
        }[key_for]
        row = EntityDocumentFile(document_id=doc.id, **self._file(key))
        await row.save(db)
        s3 = MagicMock()
        s3.object_exists.return_value = True
        s3.get_presigned_download_url.return_value = "https://s3.test/signed"

        with patch("src.api.v1.endpoints.documents.get_s3_service", return_value=s3):
            resp = await client.get(
                f"/api/v1/carriers/{carrier.id}/documents/{doc.id}/files/{row.id}/download",
                headers=_auth(admin_token),
            )

        assert resp.status_code == expected, resp.text
        presigned = [c.args[0] for c in s3.get_presigned_download_url.call_args_list]
        assert presigned == ([] if expected == 410 else [key])


class TestBinderFileKeys:
    @pytest.mark.asyncio
    async def test_a_foreign_key_is_not_fetched(self):
        binder_file = MagicMock(s3_key="clients/8/vehicle/1/Permit/p.pdf")
        with patch(
            "src.services.binder_service.fetch_binder_file", return_value=b"%PDF"
        ) as fetch:
            assert await fetch_document_file(binder_file, 7) is None
            assert await fetch_document_file(binder_file, 8) == b"%PDF"
        assert fetch.call_count == 1


class TestEsignTemplateKeys:
    def _url(self, carrier: Client, suffix: str = "") -> str:
        return f"/api/v1/carriers/{carrier.id}/esign/templates{suffix}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("key_for", "expected"),
        [("own", 201), ("global", 201), ("other", 422)],
    )
    async def test_create_template_pdf_key(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        key_for: str,
        expected: int,
    ):
        carrier = await _carrier(db, "S3K0101", admin_user)
        other = await _carrier(db, "S3K0102")
        key = {
            "own": f"esign/attachments/{carrier.id}/u/t.pdf",
            "global": GLOBAL_TEMPLATE_PREFIX + "u/t.pdf",
            "other": f"clients/{other.id}/driver/1/CDL/cdl.pdf",
        }[key_for]

        resp = await client.post(
            self._url(carrier),
            json={"name": "T", "s3_key": key},
            headers=_auth(admin_token),
        )

        assert resp.status_code == expected, resp.text

    @pytest.mark.asyncio
    async def test_create_with_another_carriers_attachment_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Agreements copy template attachments as trusted, and signing presigns them."""
        carrier = await _carrier(db, "S3K0103", admin_user)
        other = await _carrier(db, "S3K0104")

        resp = await client.post(
            self._url(carrier),
            json={
                "name": "T",
                "content_html": "<p>x</p>",
                "attachments": [
                    {
                        "s3_key": f"esign/attachments/{other.id}/u/a.pdf",
                        "filename": "a.pdf",
                        "content_type": "application/pdf",
                    }
                ],
            },
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422, resp.text

    @pytest.mark.asyncio
    async def test_update_resending_the_held_key_passes_and_a_new_foreign_one_does_not(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The editor re-sends the stored key on every save — including a
        legacy key no current rule would admit."""
        carrier = await _carrier(db, "S3K0105", admin_user)
        other = await _carrier(db, "S3K0106")
        legacy = "esign/templates/legacy-import/t.pdf"
        template = EsignTemplate(client_id=carrier.id, name="T", s3_key=legacy)
        await template.save(db)

        same = await client.patch(
            self._url(carrier, f"/{template.id}"),
            json={"name": "T2", "s3_key": legacy},
            headers=_auth(admin_token),
        )
        foreign = await client.patch(
            self._url(carrier, f"/{template.id}"),
            json={"s3_key": f"clients/{other.id}/x.pdf"},
            headers=_auth(admin_token),
        )

        assert same.status_code == 200, same.text
        assert foreign.status_code == 422, foreign.text
        await db.refresh(template)
        assert template.s3_key == legacy

    @pytest.mark.asyncio
    async def test_download_of_a_stored_foreign_key_is_not_presigned(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "S3K0107", admin_user)
        other = await _carrier(db, "S3K0108")
        template = EsignTemplate(
            client_id=carrier.id, name="T", s3_key=f"clients/{other.id}/x.pdf"
        )
        await template.save(db)
        s3 = MagicMock()
        s3.object_exists.return_value = True

        with patch("fleetmule_core.integrations.s3.get_s3_service", return_value=s3):
            resp = await client.get(
                self._url(carrier, f"/{template.id}/download"),
                headers=_auth(admin_token),
            )

        assert resp.status_code == 404, resp.text
        s3.get_presigned_download_url.assert_not_called()


class TestExportAndSigningReaders:
    @pytest.mark.asyncio
    async def test_export_drops_foreign_keys_and_off_prefix_claim_files(self):
        from src.services import document_export as de

        def item(key: str, source: str) -> de.ExportItem:
            return de.ExportItem(
                category=de.ExportCategory.incident,
                s3_key=key,
                filename=key.rsplit("/", 1)[-1],
                entity_label=None,
                document_type="",
                source=source,
            )

        entity = [
            item("clients/7/driver/1/CDL/own.pdf", "entity_document_file:1"),
            item("clients/8/driver/1/CDL/foreign.pdf", "entity_document_file:2"),
            item("esign/agreements/u/signed.pdf", "entity_document_file:3"),
        ]
        incidents = [
            item(
                "clients/7/incidents/1/attachments/claim/own.pdf",
                "claim_event_attachment:1",
            ),
            item("esign/agreements/u/claim.pdf", "claim_event_attachment:2"),
        ]
        carrier = MagicMock(id=7)
        with (
            patch.object(de, "_entity_types_for", return_value=[EntityType.driver]),
            patch.object(de, "_collect_entity_documents", return_value=entity),
            patch.object(de, "_collect_incidents", return_value=incidents),
        ):
            items = await de.collect_items(
                MagicMock(), carrier, MagicMock(), {de.ExportCategory.incident}
            )

        assert [i.filename for i in items] == ["own.pdf", "signed.pdf", "own.pdf"]

    @pytest.mark.parametrize(
        ("client_id", "key", "served"),
        [
            (7, "clients/8/x.pdf", False),
            (7, "esign/attachments/7/u/t.pdf", True),
            (7, GLOBAL_TEMPLATE_PREFIX + "u/t.pdf", True),
            (None, "clients/8/x.pdf", True),
        ],
    )
    def test_signing_serves_a_template_pdf_only_from_its_own_carrier(
        self, client_id, key, served
    ):
        from src.api.v1.endpoints.public import _template_pdf_key

        template = MagicMock(client_id=client_id, s3_key=key, id=1)
        assert _template_pdf_key(template) == (key if served else None)
