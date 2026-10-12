"""Unit tests for permit_document_service."""

from unittest.mock import MagicMock

import pytest
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit


def _make_permit(
    *,
    id: int = 1,
    client_id: int = 10,
    vehicle_id: int = 20,
    permit_type: PermitType = PermitType.oregon,
    status: PermitStatus = PermitStatus.completed,
) -> VehiclePermit:
    """Build a VehiclePermit without persisting it."""
    permit = VehiclePermit(
        client_id=client_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        status=status,
    )
    permit.id = id
    return permit


@pytest.fixture(autouse=True)
def _mock_s3(monkeypatch):
    """Mock S3 service for all permit document tests."""
    mock_s3 = MagicMock()
    monkeypatch.setattr(
        "src.services.permit_document_service.get_s3_service",
        lambda: mock_s3,
    )
    return mock_s3


class TestAttachPermitDocument:
    """Unit tests for attach_permit_document."""

    async def test_attach_permit_document_creates_entity_document(self, db):
        """attach_permit_document must create an EntityDocument with correct fields."""
        from fleetmule_core.models.document import EntityDocument, EntityType

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit()
        doc_bytes = b"PDF content here"

        result = await attach_permit_document(db, permit, doc_bytes)

        assert result.id is not None
        assert result.client_id == permit.client_id
        assert result.entity_type == EntityType.vehicle
        assert result.entity_id == permit.vehicle_id
        assert "oregon" in result.document_type.lower()

    async def test_attach_permit_document_creates_entity_document_file(self, db):
        """attach_permit_document must create an EntityDocumentFile linked to the document."""
        from fleetmule_core.models.document import EntityDocumentFile
        from sqlmodel import select

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit()
        doc_bytes = b"Some PDF bytes"
        filename = "my_permit.pdf"

        doc = await attach_permit_document(db, permit, doc_bytes, filename=filename)

        stmt = select(EntityDocumentFile).where(
            EntityDocumentFile.document_id == doc.id
        )
        result = await db.execute(stmt)
        files = list(result.scalars().all())

        assert len(files) == 1
        file_record = files[0]
        assert file_record.filename == filename
        assert file_record.mime_type == "application/pdf"
        assert file_record.size_bytes == len(doc_bytes)
        assert "permits/" in file_record.s3_key

    async def test_attach_permit_document_links_document_id_to_permit(self, db):
        """attach_permit_document must set permit.document_id to the new document's id."""
        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit()
        doc_bytes = b"permit pdf"

        doc = await attach_permit_document(db, permit, doc_bytes)

        assert permit.document_id == doc.id

    async def test_attach_permit_document_s3_key_includes_permit_path(self, db):
        """S3 key must encode client_id / vehicle_id / permit_id."""
        from fleetmule_core.models.document import EntityDocumentFile
        from sqlmodel import select

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(client_id=99, vehicle_id=88, id=77)
        doc_bytes = b"pdf"

        doc = await attach_permit_document(db, permit, doc_bytes)

        stmt = select(EntityDocumentFile).where(
            EntityDocumentFile.document_id == doc.id
        )
        result = await db.execute(stmt)
        file_record = result.scalars().first()

        assert "99" in file_record.s3_key
        assert "88" in file_record.s3_key
        assert "77" in file_record.s3_key

    async def test_attach_permit_document_respects_custom_content_type(self, db):
        """attach_permit_document must honour the content_type argument."""
        from fleetmule_core.models.document import EntityDocumentFile
        from sqlmodel import select

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit()
        doc_bytes = b"image data"

        doc = await attach_permit_document(
            db, permit, doc_bytes, content_type="image/png"
        )

        stmt = select(EntityDocumentFile).where(
            EntityDocumentFile.document_id == doc.id
        )
        result = await db.execute(stmt)
        file_record = result.scalars().first()

        assert file_record.mime_type == "image/png"

    async def test_attach_permit_document_calls_s3_upload(self, db, _mock_s3):
        """attach_permit_document must call S3 upload with correct params."""
        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit()
        doc_bytes = b"PDF content"

        await attach_permit_document(db, permit, doc_bytes)

        _mock_s3.upload_file.assert_called_once()
        call_kwargs = _mock_s3.upload_file.call_args
        assert call_kwargs[1]["file_content"] == doc_bytes
        assert "permits/" in call_kwargs[1]["object_name"]
        assert call_kwargs[1]["content_type"] == "application/pdf"

    async def test_each_attach_writes_its_own_object(self, db, _mock_s3):
        """B7-02: a second attach for the same permit and filename must not
        overwrite the first document's object — the superseded copy keeps its
        own bytes."""
        from fleetmule_core.models.document import EntityDocumentFile
        from sqlmodel import select

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(client_id=99, vehicle_id=88, id=77)

        first = await attach_permit_document(db, permit, b"first", filename="p.pdf")
        second = await attach_permit_document(db, permit, b"second", filename="p.pdf")

        written = [c.kwargs["object_name"] for c in _mock_s3.upload_file.call_args_list]
        assert len(written) == 2
        assert written[0] != written[1]
        for key in written:
            assert key.startswith("permits/99/88/77/")
            assert key.endswith("/p.pdf")

        keys = {}
        for doc in (first, second):
            row = (
                await db.execute(
                    select(EntityDocumentFile).where(
                        EntityDocumentFile.document_id == doc.id
                    )
                )
            ).scalar_one()
            keys[doc.id] = row.s3_key
        assert keys[first.id] == written[0]
        assert keys[second.id] == written[1]

    async def test_attach_permit_document_uses_canonical_document_type(self, db):
        """A mapped permit_type must produce the exact canonical document_type,
        not the raw snake_case ``"{permit_type} Permit"`` form.
        """
        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.new_york)

        doc = await attach_permit_document(db, permit, b"pdf")

        assert doc.document_type == "New York highway use tax permit"

    async def test_attach_permit_document_humanizes_unmapped_permit_type(self, db):
        """A permit_type with no canonical entry falls back to a humanized
        title-case form, e.g. "Lease Agreement Permit" — not the raw
        snake_case "lease_agreement Permit".
        """
        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.lease_agreement)

        doc = await attach_permit_document(db, permit, b"pdf")

        assert doc.document_type == "Lease Agreement Permit"


class TestSupersedeExistingPermitDocuments:
    """Unit tests for the dedup/supersede behaviour of attach_permit_document."""

    async def test_reattaching_same_permit_type_supersedes_old_document(self, db):
        """Attaching a second permit document of the same type to the same
        vehicle must mark the first one as expired (superseded) rather than
        leaving two active pending_review rows.
        """
        from fleetmule_core.models.document import DocumentStatus

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)

        first_doc = await attach_permit_document(db, permit, b"first pdf")
        second_doc = await attach_permit_document(db, permit, b"second pdf")

        await db.refresh(first_doc)
        assert first_doc.id != second_doc.id
        assert first_doc.status == DocumentStatus.expired
        assert "superseded" in (first_doc.notes or "").lower()
        assert second_doc.status == DocumentStatus.pending_review

    async def test_supersede_matches_legacy_document_type_form(self, db):
        """A pre-existing document stored under the legacy ``"{permit_type}
        Permit"`` form must also be superseded when a fresh canonical
        document is attached for the same vehicle + permit_type.
        """
        from fleetmule_core.models.document import (
            DocumentStatus,
            EntityDocument,
            EntityType,
        )

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.kentucky)
        legacy_doc = EntityDocument(
            client_id=permit.client_id,
            entity_type=EntityType.vehicle,
            entity_id=permit.vehicle_id,
            document_type="kentucky Permit",
        )
        await legacy_doc.save(db)

        new_doc = await attach_permit_document(db, permit, b"fresh pdf")

        await db.refresh(legacy_doc)
        assert legacy_doc.status == DocumentStatus.expired
        assert new_doc.document_type == "Kentucky weight-distance tax permit"

    async def test_supersede_does_not_touch_alias_documents(self, db):
        """ "Clean air emissions certificate" COUNTS as the CA CTC permit, but
        it is an operator's own upload under a different required-document
        card — fetching a fresh CTC certificate must not expire it.
        """
        from fleetmule_core.models.document import (
            DocumentStatus,
            EntityDocument,
            EntityType,
        )

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.california_ctc)
        alias_doc = EntityDocument(
            client_id=permit.client_id,
            entity_type=EntityType.vehicle,
            entity_id=permit.vehicle_id,
            document_type="Clean air emissions certificate",
        )
        await alias_doc.save(db)

        await attach_permit_document(db, permit, b"fresh pdf")

        await db.refresh(alias_doc)
        assert alias_doc.status == DocumentStatus.pending_review

    async def test_supersede_does_not_touch_rejected_documents(self, db):
        """A rejected document keeps its status — supersede must not
        overwrite an explicit human review decision.
        """
        from fleetmule_core.models.document import (
            DocumentStatus,
            EntityDocument,
            EntityType,
        )

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)
        rejected_doc = EntityDocument(
            client_id=permit.client_id,
            entity_type=EntityType.vehicle,
            entity_id=permit.vehicle_id,
            document_type="Oregon weight-mile tax permit",
            status=DocumentStatus.rejected,
        )
        await rejected_doc.save(db)

        await attach_permit_document(db, permit, b"fresh pdf")

        await db.refresh(rejected_doc)
        assert rejected_doc.status == DocumentStatus.rejected

    async def test_supersede_does_not_affect_other_vehicles(self, db):
        """A permit document for a different vehicle must never be touched."""
        from fleetmule_core.models.document import DocumentStatus

        from src.services.permit_document_service import attach_permit_document

        permit_v1 = _make_permit(vehicle_id=20, permit_type=PermitType.oregon)
        permit_v2 = _make_permit(id=2, vehicle_id=21, permit_type=PermitType.oregon)

        doc_v1 = await attach_permit_document(db, permit_v1, b"v1 pdf")
        await attach_permit_document(db, permit_v2, b"v2 pdf")

        await db.refresh(doc_v1)
        assert doc_v1.status == DocumentStatus.pending_review

    async def test_supersede_does_not_affect_different_permit_type(self, db):
        """A document for a different permit_type on the same vehicle must
        not be superseded.
        """
        from fleetmule_core.models.document import DocumentStatus

        from src.services.permit_document_service import attach_permit_document

        oregon_permit = _make_permit(permit_type=PermitType.oregon)
        kentucky_permit = _make_permit(id=2, permit_type=PermitType.kentucky)

        oregon_doc = await attach_permit_document(db, oregon_permit, b"oregon pdf")
        await attach_permit_document(db, kentucky_permit, b"kentucky pdf")

        await db.refresh(oregon_doc)
        assert oregon_doc.status == DocumentStatus.pending_review

    async def test_supersede_existing_permit_documents_returns_count(self, db):
        """The helper reports how many documents it superseded."""
        from fleetmule_core.models.document import EntityDocument, EntityType

        from src.services.permit_document_service import (
            supersede_existing_permit_documents,
        )

        client_id, vehicle_id = 10, 20
        for doc_type in ("Oregon weight-mile tax permit", "oregon Permit"):
            doc = EntityDocument(
                client_id=client_id,
                entity_type=EntityType.vehicle,
                entity_id=vehicle_id,
                document_type=doc_type,
            )
            await doc.save(db)

        count = await supersede_existing_permit_documents(
            db, client_id=client_id, vehicle_id=vehicle_id, permit_type="oregon"
        )

        assert count == 2


class TestRefreshCurrentPermitDocument:
    """``refresh_current=True`` — the re-fetch path (ENG-756).

    A carrier re-running "Fetch Inventory" re-reads the permit the vehicle
    already has, so the download must refresh that document instead of leaving
    one more superseded copy behind on every run.
    """

    @staticmethod
    async def _docs_for(db, permit):
        from fleetmule_core.models.document import EntityDocument, EntityType
        from sqlmodel import select

        result = await db.execute(
            select(EntityDocument).where(
                EntityDocument.client_id == permit.client_id,
                EntityDocument.entity_type == EntityType.vehicle,
                EntityDocument.entity_id == permit.vehicle_id,
            )
        )
        return list(result.scalars().all())

    @staticmethod
    async def _files_for(db, document_id):
        from fleetmule_core.models.document import EntityDocumentFile
        from sqlmodel import select

        result = await db.execute(
            select(EntityDocumentFile).where(
                EntityDocumentFile.document_id == document_id
            )
        )
        return list(result.scalars().all())

    async def test_refetch_reuses_the_live_document(self, db):
        """A second fetch returns the same document — one document, one file."""
        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.kentucky)

        first = await attach_permit_document(
            db, permit, b"first pdf", filename="ky.pdf", refresh_current=True
        )
        second = await attach_permit_document(
            db, permit, b"second pdf is longer", filename="ky.pdf", refresh_current=True
        )

        assert first.id == second.id
        assert len(await self._docs_for(db, permit)) == 1
        files = await self._files_for(db, second.id)
        assert len(files) == 1
        assert files[0].size_bytes == len(b"second pdf is longer")

    async def test_refresh_keeps_the_document_out_of_review_again(self, db):
        """Refreshing must not reset a reviewer's verdict on the document.

        The old behaviour queued a fresh ``pending_review`` row per fetch; the
        point of refreshing in place is that a reviewed permit stays reviewed.
        """
        from fleetmule_core.models.document import DocumentStatus

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)
        doc = await attach_permit_document(db, permit, b"pdf", refresh_current=True)
        doc.status = DocumentStatus.valid
        await doc.save(db)

        refreshed = await attach_permit_document(
            db, permit, b"pdf v2", refresh_current=True
        )

        assert refreshed.id == doc.id
        assert refreshed.status == DocumentStatus.valid

    async def test_refresh_links_the_permit_to_the_reused_document(self, db):
        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)

        first = await attach_permit_document(db, permit, b"pdf", refresh_current=True)
        permit.document_id = None
        second = await attach_permit_document(
            db, permit, b"pdf v2", refresh_current=True
        )

        assert second.id == first.id
        assert permit.document_id == first.id

    async def test_refresh_collapses_copies_left_by_earlier_runs(self, db):
        """Documents already accumulated stay, but as superseded copies.

        The refreshed one is the newest live document; every other live copy
        is expired, so the vehicle ends with exactly one current permit.
        """
        from fleetmule_core.models.document import (
            DocumentStatus,
            EntityDocument,
            EntityType,
        )

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)
        # A live copy from before the supersede behaviour existed, plus the
        # document a recent fetch left behind.
        older = EntityDocument(
            client_id=permit.client_id,
            entity_type=EntityType.vehicle,
            entity_id=permit.vehicle_id,
            document_type="oregon Permit",
        )
        await older.save(db)
        newer = await attach_permit_document(db, permit, b"run 2")
        await db.refresh(older)
        older.status = DocumentStatus.pending_review
        await older.save(db)

        refreshed = await attach_permit_document(
            db, permit, b"run 3", refresh_current=True
        )

        assert refreshed.id == newer.id
        await db.refresh(older)
        assert older.status == DocumentStatus.expired
        live = [
            d
            for d in await self._docs_for(db, permit)
            if d.status != DocumentStatus.expired
        ]
        assert [d.id for d in live] == [newer.id]

    async def test_refresh_with_no_existing_document_creates_one(self, db):
        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.new_mexico)

        doc = await attach_permit_document(db, permit, b"pdf", refresh_current=True)

        assert doc.id is not None
        assert len(await self._files_for(db, doc.id)) == 1

    async def test_refresh_does_not_revive_a_rejected_document(self, db):
        """A reviewer rejected that copy — the fresh fetch is its own document."""
        from fleetmule_core.models.document import (
            DocumentStatus,
            EntityDocument,
            EntityType,
        )

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)
        rejected = EntityDocument(
            client_id=permit.client_id,
            entity_type=EntityType.vehicle,
            entity_id=permit.vehicle_id,
            document_type="Oregon weight-mile tax permit",
            status=DocumentStatus.rejected,
        )
        await rejected.save(db)

        doc = await attach_permit_document(db, permit, b"pdf", refresh_current=True)

        assert doc.id != rejected.id
        await db.refresh(rejected)
        assert rejected.status == DocumentStatus.rejected

    async def test_refresh_leaves_an_operators_own_files_alone(self, db):
        """Files an operator added to the permit document are not overwritten."""
        from fleetmule_core.models.document import EntityDocumentFile

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)
        doc = await attach_permit_document(db, permit, b"pdf", refresh_current=True)
        operator_file = EntityDocumentFile(
            document_id=doc.id,
            s3_key="clients/10/vehicle/20/Permit/operator-scan.pdf",
            filename="operator-scan.pdf",
            mime_type="application/pdf",
            size_bytes=11,
        )
        await operator_file.save(db)

        await attach_permit_document(db, permit, b"fresh pdf", refresh_current=True)

        await db.refresh(operator_file)
        assert operator_file.filename == "operator-scan.pdf"
        assert operator_file.size_bytes == 11
        assert len(await self._files_for(db, doc.id)) == 2

    async def test_refresh_appends_beside_an_operators_own_upload(self, db):
        """An operator's permit scan is their file, not one to overwrite.

        Filing a permit by hand puts a single file on the document under the
        upload endpoint's own S3 namespace (``…/{document_type}/…``). A fetch
        adds the portal's PDF alongside it rather than rewriting that row out
        from under them.
        """
        from fleetmule_core.models.document import (
            EntityDocument,
            EntityDocumentFile,
            EntityType,
        )

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)
        doc = EntityDocument(
            client_id=permit.client_id,
            entity_type=EntityType.vehicle,
            entity_id=permit.vehicle_id,
            document_type="Oregon weight-mile tax permit",
        )
        await doc.save(db)
        operator_file = EntityDocumentFile(
            document_id=doc.id,
            s3_key="clients/10/vehicle/20/Oregon weight-mile tax permit/scan.pdf",
            filename="scan.pdf",
            mime_type="application/pdf",
            size_bytes=7,
            uploaded_by_id="42",
        )
        await operator_file.save(db)

        refreshed = await attach_permit_document(
            db, permit, b"portal pdf", refresh_current=True
        )

        assert refreshed.id == doc.id
        await db.refresh(operator_file)
        assert operator_file.filename == "scan.pdf"
        assert operator_file.size_bytes == 7
        files = await self._files_for(db, doc.id)
        assert len(files) == 2
        assert any(f.s3_key.startswith("permits/") for f in files)

    async def test_appending_beside_an_operators_primary_keeps_one_primary(self, db):
        """The appended portal file must not become a second primary."""
        from fleetmule_core.models.document import (
            EntityDocument,
            EntityDocumentFile,
            EntityType,
        )

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)
        doc = EntityDocument(
            client_id=permit.client_id,
            entity_type=EntityType.vehicle,
            entity_id=permit.vehicle_id,
            document_type="Oregon weight-mile tax permit",
        )
        await doc.save(db)
        operator_file = EntityDocumentFile(
            document_id=doc.id,
            s3_key="clients/10/vehicle/20/Oregon weight-mile tax permit/scan.pdf",
            filename="scan.pdf",
            mime_type="application/pdf",
            size_bytes=7,
            is_primary=True,
            uploaded_by_id="42",
        )
        await operator_file.save(db)

        await attach_permit_document(db, permit, b"portal pdf", refresh_current=True)

        files = await self._files_for(db, doc.id)
        assert len(files) == 2
        assert [f.s3_key for f in files if f.is_primary] == [operator_file.s3_key]

    async def test_refresh_reuses_a_document_written_by_the_browser_path(self, db):
        """The browser/portal paths write one file under ``…/Permit/…`` and no
        primary flag — a later fetch refreshes that file rather than adding to
        it.
        """
        from fleetmule_core.models.document import (
            EntityDocument,
            EntityDocumentFile,
            EntityType,
        )

        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)
        doc = EntityDocument(
            client_id=permit.client_id,
            entity_type=EntityType.vehicle,
            entity_id=permit.vehicle_id,
            document_type="Oregon weight-mile tax permit",
        )
        await doc.save(db)
        portal_file = EntityDocumentFile(
            document_id=doc.id,
            s3_key="clients/10/vehicle/20/Permit/oregon_permit_2026-09-09.pdf",
            filename="oregon_permit_2026-09-09.pdf",
            mime_type="application/pdf",
            size_bytes=7,
            uploaded_by_id="42",
        )
        await portal_file.save(db)

        await attach_permit_document(db, permit, b"portal pdf", refresh_current=True)

        assert len(await self._files_for(db, doc.id)) == 1
        await db.refresh(portal_file)
        assert portal_file.s3_key.startswith("permits/")
        assert portal_file.size_bytes == len(b"portal pdf")

    async def test_default_still_creates_a_new_document(self, db):
        """Acquisition paths are untouched: a new permit is a new document."""
        from src.services.permit_document_service import attach_permit_document

        permit = _make_permit(permit_type=PermitType.oregon)

        first = await attach_permit_document(db, permit, b"pdf")
        second = await attach_permit_document(db, permit, b"pdf v2")

        assert first.id != second.id
