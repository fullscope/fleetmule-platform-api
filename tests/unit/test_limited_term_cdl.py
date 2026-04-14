"""
Unit tests for LIMITED TERM CDL detection logic.

Covers:
- ExtractedCDLData.is_limited_term field default and explicit values
- CDLScanResult.is_limited_term field default and propagation
- _handle_cdl() notes annotation and HiringFlag creation when is_limited_term=True
- _handle_cdl() no side-effects when is_limited_term=False
- _handle_cdl() duplicate-driver path skips flag creation even when is_limited_term=True
"""

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.candidate import FlagType, HiringFlag
from fleetmule_core.services.docs.documents import ExtractedCDLData

from src.schemas.driver import CDLScanResult

# ---------------------------------------------------------------------------
# ExtractedCDLData
# ---------------------------------------------------------------------------


class TestExtractedCDLDataIsLimitedTerm:
    """ExtractedCDLData.is_limited_term field behaviour."""

    def test_is_limited_term_defaults_to_false(self):
        data = ExtractedCDLData(
            first_name="John",
            middle_name=None,
            last_name="Doe",
            date_of_birth=date(1985, 6, 15),
            license_number="A1234567",
            state="CA",
            expiration_date=date(2027, 6, 15),
            cdl_class="A",
            endorsements=[],
            restrictions=[],
            confidence_score=0.95,
        )
        assert data.is_limited_term is False

    def test_is_limited_term_can_be_set_true(self):
        data = ExtractedCDLData(
            first_name="Maria",
            middle_name=None,
            last_name="Garcia",
            date_of_birth=date(1990, 3, 20),
            license_number="B9876543",
            state="TX",
            expiration_date=date(2025, 3, 20),
            cdl_class="A",
            endorsements=["H", "N"],
            restrictions=[],
            is_limited_term=True,
            confidence_score=0.92,
        )
        assert data.is_limited_term is True

    def test_is_limited_term_false_when_explicitly_false(self):
        data = ExtractedCDLData(
            first_name="Bob",
            middle_name=None,
            last_name="Smith",
            date_of_birth=None,
            license_number=None,
            state=None,
            expiration_date=None,
            cdl_class=None,
            endorsements=[],
            restrictions=[],
            is_limited_term=False,
            confidence_score=0.0,
        )
        assert data.is_limited_term is False


# ---------------------------------------------------------------------------
# CDLScanResult
# ---------------------------------------------------------------------------


class TestCDLScanResultIsLimitedTerm:
    """CDLScanResult.is_limited_term field behaviour."""

    def test_is_limited_term_defaults_to_false(self):
        result = CDLScanResult()
        assert result.is_limited_term is False

    def test_is_limited_term_propagated_when_true(self):
        result = CDLScanResult(
            first_name="Maria",
            last_name="Garcia",
            license_number="B9876543",
            license_state="TX",
            license_class="A",
            is_limited_term=True,
        )
        assert result.is_limited_term is True

    def test_is_limited_term_false_explicitly(self):
        result = CDLScanResult(is_limited_term=False)
        assert result.is_limited_term is False

    def test_cdl_scan_result_serialises_is_limited_term(self):
        result = CDLScanResult(is_limited_term=True)
        dumped = result.model_dump()
        assert "is_limited_term" in dumped
        assert dumped["is_limited_term"] is True


# ---------------------------------------------------------------------------
# _handle_cdl() – limited term side-effects
# ---------------------------------------------------------------------------


def _make_cdl_data(is_limited_term: bool = False) -> ExtractedCDLData:
    return ExtractedCDLData(
        first_name="Ana",
        middle_name=None,
        last_name="Lopez",
        date_of_birth=date(1992, 7, 4),
        license_number="C1111111",
        state="FL",
        expiration_date=date(2026, 7, 4),
        cdl_class="A",
        endorsements=[],
        restrictions=[],
        is_limited_term=is_limited_term,
        confidence_score=0.88,
    )


class TestHandleCdlLimitedTerm:
    """_handle_cdl() creates the correct notes and HiringFlag for LIMITED TERM CDLs."""

    @pytest.mark.asyncio
    async def test_limited_term_appends_to_notes(self):
        """When is_limited_term=True, driver notes include '| LIMITED TERM CDL'."""
        cdl_data = _make_cdl_data(is_limited_term=True)
        filename = "test_cdl.jpg"

        captured_drivers: list = []

        db = AsyncMock()
        db.add = MagicMock(side_effect=lambda obj: captured_drivers.append(obj))
        db.flush = AsyncMock()
        db.commit = AsyncMock()

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_cdl_data",
                new=AsyncMock(return_value=cdl_data),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._find_driver_by_license",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._upload_to_s3",
                return_value="s3://bucket/key",
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._create_document_record",
                new=AsyncMock(return_value=42),
            ),
        ):
            from fleetmule_core.services.bulk_intake.handlers_entity import _handle_cdl

            await _handle_cdl(
                index=0,
                filename=filename,
                processed_bytes=b"fake",
                raw_content=b"fake",
                content_type="image/jpeg",
                confidence=0.88,
                client_id=1,
                user_id=1,
                db=db,
                warnings=[],
            )

        drivers = [obj for obj in captured_drivers if hasattr(obj, "notes")]
        assert len(drivers) == 1
        assert "LIMITED TERM CDL" in drivers[0].notes

    @pytest.mark.asyncio
    async def test_limited_term_creates_hiring_flag(self):
        """When is_limited_term=True, a HiringFlag with compliance/warning is created."""
        cdl_data = _make_cdl_data(is_limited_term=True)

        captured_objects: list = []

        db = AsyncMock()
        db.add = MagicMock(side_effect=lambda obj: captured_objects.append(obj))
        db.flush = AsyncMock()
        db.commit = AsyncMock()

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_cdl_data",
                new=AsyncMock(return_value=cdl_data),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._find_driver_by_license",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._upload_to_s3",
                return_value="s3://bucket/key",
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._create_document_record",
                new=AsyncMock(return_value=42),
            ),
        ):
            from fleetmule_core.services.bulk_intake.handlers_entity import _handle_cdl

            await _handle_cdl(
                index=0,
                filename="cdl.jpg",
                processed_bytes=b"fake",
                raw_content=b"fake",
                content_type="image/jpeg",
                confidence=0.88,
                client_id=1,
                user_id=1,
                db=db,
                warnings=[],
            )

        flags = [obj for obj in captured_objects if isinstance(obj, HiringFlag)]
        assert len(flags) == 1
        flag = flags[0]
        assert flag.type == FlagType.compliance
        assert flag.severity == "warning"
        assert flag.message == "LIMITED TERM CDL detected"

    @pytest.mark.asyncio
    async def test_non_limited_term_no_flag_created(self):
        """When is_limited_term=False, no HiringFlag is created."""
        cdl_data = _make_cdl_data(is_limited_term=False)

        captured_objects: list = []

        db = AsyncMock()
        db.add = MagicMock(side_effect=lambda obj: captured_objects.append(obj))
        db.flush = AsyncMock()
        db.commit = AsyncMock()

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_cdl_data",
                new=AsyncMock(return_value=cdl_data),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._find_driver_by_license",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._upload_to_s3",
                return_value="s3://bucket/key",
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._create_document_record",
                new=AsyncMock(return_value=42),
            ),
        ):
            from fleetmule_core.services.bulk_intake.handlers_entity import _handle_cdl

            await _handle_cdl(
                index=0,
                filename="cdl.jpg",
                processed_bytes=b"fake",
                raw_content=b"fake",
                content_type="image/jpeg",
                confidence=0.88,
                client_id=1,
                user_id=1,
                db=db,
                warnings=[],
            )

        flags = [obj for obj in captured_objects if isinstance(obj, HiringFlag)]
        assert len(flags) == 0

    @pytest.mark.asyncio
    async def test_non_limited_term_notes_unchanged(self):
        """When is_limited_term=False, driver notes do not mention LIMITED TERM."""
        cdl_data = _make_cdl_data(is_limited_term=False)
        filename = "regular_cdl.jpg"

        captured_objects: list = []

        db = AsyncMock()
        db.add = MagicMock(side_effect=lambda obj: captured_objects.append(obj))
        db.flush = AsyncMock()
        db.commit = AsyncMock()

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_cdl_data",
                new=AsyncMock(return_value=cdl_data),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._find_driver_by_license",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._upload_to_s3",
                return_value="s3://bucket/key",
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._create_document_record",
                new=AsyncMock(return_value=42),
            ),
        ):
            from fleetmule_core.services.bulk_intake.handlers_entity import _handle_cdl

            await _handle_cdl(
                index=0,
                filename=filename,
                processed_bytes=b"fake",
                raw_content=b"fake",
                content_type="image/jpeg",
                confidence=0.88,
                client_id=1,
                user_id=1,
                db=db,
                warnings=[],
            )

        drivers = [obj for obj in captured_objects if hasattr(obj, "notes")]
        assert len(drivers) == 1
        assert "LIMITED TERM" not in drivers[0].notes

    @pytest.mark.asyncio
    async def test_duplicate_driver_no_flag_even_when_limited_term(self):
        """When a duplicate driver is found, no HiringFlag is created regardless of is_limited_term."""
        cdl_data = _make_cdl_data(is_limited_term=True)

        existing_driver = MagicMock()
        existing_driver.id = 99

        captured_objects: list = []

        db = AsyncMock()
        db.add = MagicMock(side_effect=lambda obj: captured_objects.append(obj))
        db.flush = AsyncMock()
        db.commit = AsyncMock()

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_cdl_data",
                new=AsyncMock(return_value=cdl_data),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._find_driver_by_license",
                new=AsyncMock(return_value=existing_driver),
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._upload_to_s3",
                return_value="s3://bucket/key",
            ),
            patch(
                "fleetmule_core.services.bulk_intake.handlers_entity._create_document_record",
                new=AsyncMock(return_value=42),
            ),
        ):
            from fleetmule_core.services.bulk_intake.handlers_entity import _handle_cdl

            result = await _handle_cdl(
                index=0,
                filename="dup_cdl.jpg",
                processed_bytes=b"fake",
                raw_content=b"fake",
                content_type="image/jpeg",
                confidence=0.88,
                client_id=1,
                user_id=1,
                db=db,
                warnings=[],
            )

        # No new Driver or HiringFlag should have been added
        flags = [obj for obj in captured_objects if isinstance(obj, HiringFlag)]
        assert len(flags) == 0
        # The result should reference the existing driver id
        assert result.entity_id == 99
