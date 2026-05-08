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

        doc = await attach_permit_document(
            db, permit, doc_bytes, filename=filename
        )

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
