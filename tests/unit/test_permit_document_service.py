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
