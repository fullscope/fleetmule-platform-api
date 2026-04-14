"""
Unit tests for the _expire_document_if_due helper in compliance_service.py.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.services.compliance_service import _expire_document_if_due


def _make_doc(
    *,
    status: DocumentStatus = DocumentStatus.valid,
    expiry_date: datetime | None = None,
    client_id: int = 1,
    entity_id: int = 1,
) -> EntityDocument:
    """Build an EntityDocument without persisting it."""
    return EntityDocument(
        client_id=client_id,
        entity_type=EntityType.driver,
        entity_id=entity_id,
        document_type="Medical Card",
        status=status,
        expiry_date=expiry_date,
    )


def _make_db() -> AsyncMock:
    """Return a lightweight mock of AsyncSession (only .add is checked)."""
    db = MagicMock()
    db.add = MagicMock()
    return db


class TestExpireDocumentIfDue:
    """Unit tests for _expire_document_if_due helper."""

    async def test_expire_document_if_due_transitions_valid_to_expired(self):
        """Document with past expiry_date and status=valid must become expired."""
        db = _make_db()
        doc = _make_doc(
            status=DocumentStatus.valid,
            expiry_date=datetime.now(UTC) - timedelta(days=10),
        )

        await _expire_document_if_due(db, doc)

        assert doc.status == DocumentStatus.expired
        db.add.assert_called_once_with(doc)

    async def test_expire_document_if_due_transitions_pending_review_to_expired(self):
        """Document with past expiry_date and status=pending_review must become expired."""
        db = _make_db()
        doc = _make_doc(
            status=DocumentStatus.pending_review,
            expiry_date=datetime.now(UTC) - timedelta(days=5),
        )

        await _expire_document_if_due(db, doc)

        assert doc.status == DocumentStatus.expired
        db.add.assert_called_once_with(doc)

    async def test_expire_document_if_due_skips_none_expiry(self):
        """Document with expiry_date=None must not be touched."""
        db = _make_db()
        doc = _make_doc(
            status=DocumentStatus.valid,
            expiry_date=None,
        )

        await _expire_document_if_due(db, doc)

        assert doc.status == DocumentStatus.valid
        db.add.assert_not_called()

    async def test_expire_document_if_due_idempotent(self):
        """Document already expired with past expiry_date must stay expired without calling db.add."""
        db = _make_db()
        doc = _make_doc(
            status=DocumentStatus.expired,
            expiry_date=datetime.now(UTC) - timedelta(days=30),
        )

        await _expire_document_if_due(db, doc)

        assert doc.status == DocumentStatus.expired
        db.add.assert_not_called()

    async def test_expire_document_if_due_skips_future_expiry(self):
        """Document with future expiry_date must not be changed."""
        db = _make_db()
        doc = _make_doc(
            status=DocumentStatus.valid,
            expiry_date=datetime.now(UTC) + timedelta(days=30),
        )

        await _expire_document_if_due(db, doc)

        assert doc.status == DocumentStatus.valid
        db.add.assert_not_called()
