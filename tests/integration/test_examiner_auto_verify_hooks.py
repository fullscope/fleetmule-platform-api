"""The four places a read medical card queues its National Registry check.

Upload with ``use_ai``, ``POST /{id}/extract``, the Document AI backfill and
the public application scan. The Celery task itself is covered in
``tests/workers/test_examiner_verification_task.py``; here ``.delay`` is
patched, so nothing reaches a broker or the registry.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    EntityDocument,
    EntityType,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.services.docs.documents import (
    DocumentValidation,
    ExtractedMedicalCardData,
)

from src.services import examiner_verification as service
from src.workers.tasks import examiner_verification as task_module
from tests.conftest import give_carrier_access, requires_registry_correction_core
from tests.integration.test_document_examiner_verification import (  # noqa: F401
    NR,
    _document,
    s3,
)

DOCS = "fleetmule_core.services.docs.documents"
PUBLIC = "src.api.v1.endpoints.public"


@pytest.fixture(autouse=True)
def capsolver(monkeypatch):
    monkeypatch.setattr(service, "capsolver_configured", lambda: True)


@pytest.fixture
def delay():
    with patch.object(task_module.verify_medical_card_examiner, "delay") as fake:
        yield fake


async def _carrier_and_candidate(db, owner, usdot: str):
    carrier = Client(
        name="Hook Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await give_carrier_access(db, owner, carrier)
    candidate = Driver(
        client_id=carrier.id,
        first_name="Kevin",
        last_name="Erhart",
        status=DriverStatus.lead,
    )
    await candidate.save(db)
    return carrier, candidate


def _extracting(extracted: dict):
    """A stand-in for ``extract_document_data`` that stores ``extracted``."""

    async def fake(db, document_id, usage_out=None):
        doc = await EntityDocument.find(db, document_id)
        doc.extracted_data = extracted
        await doc.save(db)
        return extracted

    return AsyncMock(side_effect=fake)


class TestUploadHook:
    async def _upload(self, client, token, carrier, candidate, document_type):
        with patch(
            "src.api.v1.endpoints.documents.get_s3_service",
            return_value=MagicMock(upload_file=MagicMock(return_value=True)),
        ):
            return await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/upload",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": ("card.jpg", b"fakejpeg", "image/jpeg")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(candidate.id),
                    "document_type": document_type,
                    "use_ai": "true",
                },
            )

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_use_ai_medical_card_with_number_is_queued(
        self, client, db, admin_user, admin_token, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540001")
        extracted = {"registry_number": NR, "exam_date": "2026-03-01"}
        with patch(f"{DOCS}.extract_document_data", new=_extracting(extracted)):
            resp = await self._upload(
                client, admin_token, carrier, candidate, "Medical Card"
            )

        assert resp.status_code == 201, resp.text
        delay.assert_called_once_with(resp.json()["id"], carrier.id, "upload")

    @pytest.mark.usefixtures("broker_dispatch_inline")
    @pytest.mark.parametrize(
        ("document_type", "extracted"),
        [
            ("Medical Card", {"exam_date": "2026-03-01"}),
            ("Medical Card", {"registry_number": "12345"}),
            ("CDL Front", {"registry_number": NR}),
        ],
        ids=["no-number", "invalid-number", "cdl"],
    )
    async def test_ineligible_documents_are_not_queued(
        self, client, db, admin_user, admin_token, delay, document_type, extracted
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540002")
        with patch(f"{DOCS}.extract_document_data", new=_extracting(extracted)):
            resp = await self._upload(
                client, admin_token, carrier, candidate, document_type
            )

        assert resp.status_code == 201, resp.text
        delay.assert_not_called()

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_no_capsolver_key_is_not_queued(
        self, client, db, admin_user, admin_token, delay, monkeypatch
    ):
        monkeypatch.setattr(service, "capsolver_configured", lambda: False)
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540003")
        with patch(
            f"{DOCS}.extract_document_data", new=_extracting({"registry_number": NR})
        ):
            resp = await self._upload(
                client, admin_token, carrier, candidate, "Medical Card"
            )

        assert resp.status_code == 201, resp.text
        delay.assert_not_called()

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_failed_extraction_is_not_queued(
        self, client, db, admin_user, admin_token, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540004")
        with patch(
            f"{DOCS}.extract_document_data", new=AsyncMock(side_effect=ValueError("x"))
        ):
            resp = await self._upload(
                client, admin_token, carrier, candidate, "Medical Card"
            )

        assert resp.status_code == 201, resp.text
        delay.assert_not_called()

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_broker_failure_does_not_fail_the_upload(
        self, client, db, admin_user, admin_token, delay
    ):
        delay.side_effect = ConnectionError("broker down")
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540005")
        with patch(
            f"{DOCS}.extract_document_data", new=_extracting({"registry_number": NR})
        ):
            resp = await self._upload(
                client, admin_token, carrier, candidate, "Medical Card"
            )

        assert resp.status_code == 201, resp.text


class TestExtractHook:
    async def _extract(self, client, token, carrier, doc, extracted):
        with (
            patch(f"{DOCS}.extract_document_data", new=_extracting(extracted)),
            patch(
                "src.services.screening_document_link_service."
                "link_and_dispatch_screening_review",
                new=AsyncMock(),
            ),
        ):
            return await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/{doc.id}/extract",
                headers={"Authorization": f"Bearer {token}"},
            )

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_extracted_medical_card_is_queued(
        self, client, db, admin_user, admin_token, s3, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540101")
        doc = await _document(db, carrier, candidate, s3)

        resp = await self._extract(
            client, admin_token, carrier, doc, {"registry_number": NR}
        )

        assert resp.status_code == 200, resp.text
        delay.assert_called_once_with(doc.id, carrier.id, "upload")

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_cdl_and_numberless_cards_are_not_queued(
        self, client, db, admin_user, admin_token, s3, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540102")
        cdl = await _document(db, carrier, candidate, s3, document_type="CDL Front")
        card = await _document(db, carrier, candidate, s3)

        r1 = await self._extract(
            client, admin_token, carrier, cdl, {"registry_number": NR}
        )
        r2 = await self._extract(client, admin_token, carrier, card, {})

        assert r1.status_code == r2.status_code == 200
        delay.assert_not_called()


class TestBackfillHook:
    async def _run(self, db, carrier, doc, extracted):
        from src.workers.tasks.automation_runner import _process_backfill_document

        with (
            patch(f"{DOCS}.extract_document_data", new=_extracting(extracted)),
            patch(
                "src.services.screening_document_link_service."
                "link_and_dispatch_screening_review",
                new=AsyncMock(),
            ),
        ):
            return await _process_backfill_document(
                db, doc.id, carrier.id, trigger="backfill"
            )

    async def test_backfilled_medical_card_is_queued_as_backfill(
        self, db, admin_user, s3, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540201")
        doc = await _document(db, carrier, candidate, s3)

        result = await self._run(db, carrier, doc, {"registry_number": NR})

        assert result["status"] == "success"
        delay.assert_called_once_with(doc.id, carrier.id, "backfill")

    async def test_already_expired_card_is_not_queued(self, db, admin_user, s3, delay):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540204")
        doc = await _document(
            db,
            carrier,
            candidate,
            s3,
            expiry_date=datetime(2020, 1, 1, tzinfo=UTC),
        )

        result = await self._run(db, carrier, doc, {"registry_number": NR})

        assert result["status"] == "success"
        delay.assert_not_called()

    async def test_card_expiring_today_is_still_queued(self, db, admin_user, s3, delay):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540205")
        today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        doc = await _document(db, carrier, candidate, s3, expiry_date=today)

        await self._run(db, carrier, doc, {"registry_number": NR})

        delay.assert_called_once_with(doc.id, carrier.id, "backfill")

    async def test_cdl_and_numberless_cards_are_not_queued(
        self, db, admin_user, s3, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540202")
        cdl = await _document(db, carrier, candidate, s3, document_type="CDL Front")
        card = await _document(db, carrier, candidate, s3)

        await self._run(db, carrier, cdl, {"registry_number": NR})
        await self._run(db, carrier, card, {"registry_number": "bad"})

        delay.assert_not_called()

    async def test_broker_failure_does_not_fail_the_backfill(
        self, db, admin_user, s3, delay
    ):
        delay.side_effect = ConnectionError("broker down")
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540203")
        doc = await _document(db, carrier, candidate, s3)

        result = await self._run(db, carrier, doc, {"registry_number": NR})

        assert result["status"] == "success"


class TestApplicationScanHook:
    async def _scan(self, client, db, driver, doc_kind, med):
        with (
            patch(f"{DOCS}.preprocess_image", side_effect=lambda b: b),
            patch(
                f"{DOCS}.detect_document_type",
                new=AsyncMock(
                    return_value=DocumentValidation(
                        document_type="Medical Card",
                        confidence_score=0.9,
                        issuing_authority=None,
                        quality_issues=[],
                    )
                ),
            ),
            patch(f"{DOCS}.extract_medical_card_data", new=AsyncMock(return_value=med)),
            patch(
                f"{PUBLIC}.get_s3_service",
                return_value=MagicMock(upload_file=MagicMock(return_value=True)),
            ),
        ):
            return await client.post(
                f"/api/v1/public/apply/{driver.application_token}/scan/{doc_kind}",
                files={"file": ("card.jpg", b"\xff\xd8fakejpeg", "image/jpeg")},
            )

    def _med(self, registry_number, **extra):
        return ExtractedMedicalCardData(
            driver_name="Kevin Erhart",
            exam_date=date(2026, 1, 1),
            expiration_date=date(2028, 1, 1),
            registry_number=registry_number,
            confidence_score=0.9,
            **extra,
        )

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_scanned_medical_card_with_number_is_queued(
        self, client, db, admin_user, delay
    ):
        _carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540301")

        resp = await self._scan(client, db, candidate, "medical_card", self._med(NR))

        assert resp.status_code == 201, resp.text
        delay.assert_called_once_with(
            resp.json()["document_id"], candidate.client_id, "upload"
        )

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_scanned_card_without_number_is_not_queued(
        self, client, db, admin_user, delay
    ):
        _carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540302")

        resp = await self._scan(client, db, candidate, "medical_card", self._med(None))

        assert resp.status_code == 201, resp.text
        delay.assert_not_called()

    @requires_registry_correction_core
    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_low_confidence_scan_is_not_queued(
        self, client, db, admin_user, delay
    ):
        _carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540304")
        med = self._med(NR, registry_number_confidence=0.3)

        resp = await self._scan(client, db, candidate, "medical_card", med)

        assert resp.status_code == 201, resp.text
        delay.assert_not_called()

    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_broker_failure_does_not_fail_the_scan(
        self, client, db, admin_user, delay
    ):
        delay.side_effect = ConnectionError("broker down")
        _carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540303")

        resp = await self._scan(client, db, candidate, "medical_card", self._med(NR))

        assert resp.status_code == 201, resp.text


class TestLowConfidenceGate:
    """A number read with confidence under 0.7 is never looked up on its own."""

    @requires_registry_correction_core
    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_low_confidence_upload_is_not_queued(
        self, client, db, admin_user, admin_token, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540301")
        extracted = {"registry_number": NR, "registry_number_confidence": 0.69}
        with (
            patch(f"{DOCS}.extract_document_data", new=_extracting(extracted)),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=MagicMock(upload_file=MagicMock(return_value=True)),
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("card.jpg", b"fakejpeg", "image/jpeg")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(candidate.id),
                    "document_type": "Medical Card",
                    "use_ai": "true",
                },
            )

        assert resp.status_code == 201, resp.text
        delay.assert_not_called()

    @requires_registry_correction_core
    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_low_confidence_extract_is_not_queued(
        self, client, db, admin_user, admin_token, s3, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540302")
        doc = await _document(db, carrier, candidate, s3)

        resp = await TestExtractHook()._extract(
            client,
            admin_token,
            carrier,
            doc,
            {"registry_number": NR, "registry_number_confidence": 0.3},
        )

        assert resp.status_code == 200, resp.text
        delay.assert_not_called()

    @requires_registry_correction_core
    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_low_overall_confidence_without_field_is_not_queued(
        self, client, db, admin_user, admin_token, s3, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540303")
        doc = await _document(db, carrier, candidate, s3)

        resp = await TestExtractHook()._extract(
            client,
            admin_token,
            carrier,
            doc,
            {"registry_number": NR, "confidence_score": 0.5},
        )

        assert resp.status_code == 200, resp.text
        delay.assert_not_called()

    @requires_registry_correction_core
    async def test_low_confidence_backfill_is_not_queued(
        self, db, admin_user, s3, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540304")
        doc = await _document(db, carrier, candidate, s3)

        result = await TestBackfillHook()._run(
            db, carrier, doc, {"registry_number": NR, "registry_number_confidence": 0.1}
        )

        assert result["status"] == "success"
        delay.assert_not_called()

    @requires_registry_correction_core
    async def test_corrected_card_is_queued(self, db, admin_user, s3, delay):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540305")
        doc = await _document(db, carrier, candidate, s3)
        extracted = {
            "registry_number": NR,
            "registry_number_confidence": 0.2,
            "registry_number_corrected": {
                "previous": None,
                "previous_exam_date": None,
                "by_user_id": admin_user.id,
                "at": "2026-03-02T00:00:00+00:00",
            },
        }

        await TestBackfillHook()._run(db, carrier, doc, extracted)

        delay.assert_called_once_with(doc.id, carrier.id, "backfill")

    async def test_card_without_any_confidence_is_still_queued(
        self, db, admin_user, s3, delay
    ):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540306")
        doc = await _document(db, carrier, candidate, s3)

        await TestBackfillHook()._run(db, carrier, doc, {"registry_number": NR})

        delay.assert_called_once_with(doc.id, carrier.id, "backfill")


class TestEligibility:
    async def test_vehicle_document_is_not_eligible(self, db, admin_user, s3):
        carrier, candidate = await _carrier_and_candidate(db, admin_user, "9540401")
        doc = await _document(
            db,
            carrier,
            candidate,
            s3,
            extracted_data={"registry_number": NR},
        )
        doc.entity_type = EntityType.vehicle

        assert service.should_auto_verify(doc) is False
        doc.entity_type = EntityType.driver
        assert service.should_auto_verify(doc) is True
