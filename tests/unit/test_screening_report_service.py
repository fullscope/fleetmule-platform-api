"""
Unit tests for screening_report_service.attach_screening_report.

Covers:
  - S3 key uses "candidates/" prefix for candidate-stage drivers
  - S3 key uses "drivers/" prefix for active/post-hire drivers
  - EntityDocument.entity_type matches lifecycle stage
  - Return value is (str, int)
  - EntityDocumentFile links back to the EntityDocument
"""

from unittest.mock import MagicMock

import pytest

from src.db.models.client import Client
from src.db.models.document import EntityDocumentFile, EntityType
from src.db.models.driver import Driver, DriverStatus, LifecycleStage
from src.services.screening_report_service import attach_screening_report

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client(db) -> Client:
    c = Client(
        name="Test Carrier", usdot_number="999001", driver_count=0, vehicle_count=0
    )
    await c.save(db)
    return c


async def _make_driver(db, client_id: int, lifecycle_stage: LifecycleStage) -> Driver:
    d = Driver(
        client_id=client_id,
        first_name="Test",
        last_name="Driver",
        status=DriverStatus.active,
        lifecycle_stage=lifecycle_stage,
    )
    await d.save(db)
    return d


def _noop_upload(file_content: bytes, object_name: str, content_type: str) -> bool:
    """No-op spy for S3 upload_file — returns True without hitting AWS."""
    return True


# ---------------------------------------------------------------------------
# TestAttachScreeningReport
# ---------------------------------------------------------------------------


class TestAttachScreeningReport:
    """Tests for attach_screening_report helper."""

    async def test_candidate_stage_uses_candidates_s3_prefix(self, db, monkeypatch):
        """Driver in screening stage → S3 key contains 'candidates/'."""
        spy = MagicMock(side_effect=_noop_upload)
        mock_s3 = MagicMock()
        mock_s3.upload_file = spy
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        driver = await _make_driver(db, c.id, LifecycleStage.screening)

        pdf_bytes = b"%PDF-1.4 fake pdf content"
        s3_key, doc_id = await attach_screening_report(
            db,
            driver,
            pdf_bytes,
            document_type="psp_report",
            filename="psp_report.pdf",
            uploaded_by_id=None,
        )

        assert "candidates/" in s3_key
        assert "drivers/" not in s3_key
        assert s3_key == (
            f"clients/{c.id}/candidates/{driver.id}/psp_report/psp_report.pdf"
        )

    async def test_active_stage_uses_drivers_s3_prefix(self, db, monkeypatch):
        """Driver in active stage → S3 key contains 'drivers/'."""
        spy = MagicMock(side_effect=_noop_upload)
        mock_s3 = MagicMock()
        mock_s3.upload_file = spy
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        driver = await _make_driver(db, c.id, LifecycleStage.active)

        pdf_bytes = b"%PDF-1.4 fake pdf content"
        s3_key, doc_id = await attach_screening_report(
            db,
            driver,
            pdf_bytes,
            document_type="mvr_report",
            filename="mvr_report.pdf",
            uploaded_by_id=None,
        )

        assert "drivers/" in s3_key
        assert "candidates/" not in s3_key
        assert s3_key == (
            f"clients/{c.id}/drivers/{driver.id}/mvr_report/mvr_report.pdf"
        )

    async def test_candidate_stage_entity_type_is_candidate(self, db, monkeypatch):
        """EntityDocument.entity_type must be 'candidate' for candidate-stage drivers."""
        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        driver = await _make_driver(db, c.id, LifecycleStage.background_check)

        pdf_bytes = b"%PDF-1.4 fake"
        _, doc_id = await attach_screening_report(
            db,
            driver,
            pdf_bytes,
            document_type="psp_report",
            filename="psp.pdf",
            uploaded_by_id=None,
        )

        from src.db.models.document import EntityDocument

        doc = await EntityDocument.find(db, doc_id)
        assert doc is not None
        assert doc.entity_type == EntityType.candidate

    async def test_active_stage_entity_type_is_driver(self, db, monkeypatch):
        """EntityDocument.entity_type must be 'driver' for active drivers."""
        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        driver = await _make_driver(db, c.id, LifecycleStage.active)

        pdf_bytes = b"%PDF-1.4 fake"
        _, doc_id = await attach_screening_report(
            db,
            driver,
            pdf_bytes,
            document_type="mvr_report",
            filename="mvr.pdf",
            uploaded_by_id=None,
        )

        from src.db.models.document import EntityDocument

        doc = await EntityDocument.find(db, doc_id)
        assert doc is not None
        assert doc.entity_type == EntityType.driver

    async def test_return_tuple_types(self, db, monkeypatch):
        """Return value must be (str, int)."""
        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        driver = await _make_driver(db, c.id, LifecycleStage.active)

        result = await attach_screening_report(
            db,
            driver,
            b"%PDF-1.4 fake",
            document_type="psp_report",
            filename="psp.pdf",
            uploaded_by_id="42",
        )

        s3_key, doc_id = result
        assert isinstance(s3_key, str)
        assert isinstance(doc_id, int)

    async def test_document_file_links_to_document(self, db, monkeypatch):
        """EntityDocumentFile.document_id must equal the returned entity_document_id."""
        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        driver = await _make_driver(db, c.id, LifecycleStage.onboarding)

        pdf_bytes = b"%PDF-1.4 fake content bytes"
        s3_key, doc_id = await attach_screening_report(
            db,
            driver,
            pdf_bytes,
            document_type="psp_report",
            filename="psp_onboarding.pdf",
            uploaded_by_id=None,
        )

        from sqlmodel import select

        result = await db.exec(
            select(EntityDocumentFile).where(EntityDocumentFile.document_id == doc_id)
        )
        file_row = result.first()

        assert file_row is not None
        assert file_row.document_id == doc_id
        assert file_row.s3_key == s3_key
        assert file_row.filename == "psp_onboarding.pdf"
        assert file_row.mime_type == "application/pdf"
        assert file_row.size_bytes == len(pdf_bytes)
        assert file_row.is_primary is True

    async def test_s3_key_differs_between_candidate_and_driver(self, db, monkeypatch):
        """S3 key path segment differs between candidate-stage and active-stage drivers."""
        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        candidate_driver = await _make_driver(db, c.id, LifecycleStage.screening)
        active_driver = await _make_driver(db, c.id, LifecycleStage.active)

        pdf_bytes = b"%PDF-1.4 fake"

        candidate_key, candidate_doc_id = await attach_screening_report(
            db,
            candidate_driver,
            pdf_bytes,
            document_type="psp_report",
            filename="psp.pdf",
            uploaded_by_id=None,
        )
        active_key, active_doc_id = await attach_screening_report(
            db,
            active_driver,
            pdf_bytes,
            document_type="psp_report",
            filename="psp.pdf",
            uploaded_by_id=None,
        )

        # Keys must differ — different entity path segment
        assert candidate_key != active_key
        assert "/candidates/" in candidate_key
        assert "/drivers/" in active_key

        # Document IDs must differ
        assert candidate_doc_id != active_doc_id

    async def test_s3_upload_called_once_with_correct_args(self, db, monkeypatch):
        """get_s3_service().upload_file must be called exactly once with correct args."""
        spy = MagicMock(return_value=True)
        mock_s3 = MagicMock()
        mock_s3.upload_file = spy
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        driver = await _make_driver(db, c.id, LifecycleStage.active)
        pdf_bytes = b"%PDF-1.4 fake"

        s3_key, _ = await attach_screening_report(
            db,
            driver,
            pdf_bytes,
            document_type="mvr_report",
            filename="mvr.pdf",
            uploaded_by_id=None,
        )

        spy.assert_called_once_with(pdf_bytes, s3_key, "application/pdf")

    async def test_uploaded_by_id_stored_on_document_and_file(self, db, monkeypatch):
        """uploaded_by_id must be persisted on both EntityDocument and EntityDocumentFile."""
        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)
        monkeypatch.setattr(
            "src.services.s3_service.get_s3_service",
            lambda: mock_s3,
        )

        c = await _make_client(db)
        driver = await _make_driver(db, c.id, LifecycleStage.active)

        _, doc_id = await attach_screening_report(
            db,
            driver,
            b"%PDF-1.4 fake",
            document_type="psp_report",
            filename="psp.pdf",
            uploaded_by_id="user-99",
        )

        from sqlmodel import select

        from src.db.models.document import EntityDocument

        doc = await EntityDocument.find(db, doc_id)
        assert doc.reviewed_by_id == "user-99"

        result = await db.exec(
            select(EntityDocumentFile).where(EntityDocumentFile.document_id == doc_id)
        )
        file_row = result.first()
        assert file_row.uploaded_by_id == "user-99"
