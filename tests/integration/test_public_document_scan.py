"""Integration tests for the public CDL / Medical Card scan endpoint.

POST /apply/{token}/scan/{doc_kind} stores the uploaded file as a candidate
document and returns extracted fields for the applicant to review. Extraction
and S3 are patched so no real LLM or network calls happen.
"""

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import EntityDocument, EntityType
from fleetmule_core.models.driver import Driver
from fleetmule_core.services.docs.documents import (
    DocumentValidation,
    ExtractedCDLData,
    ExtractedMedicalCardData,
)
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

DOCS = "fleetmule_core.services.docs.documents"
PUBLIC = "src.api.v1.endpoints.public"


async def _make_driver(db: AsyncSession) -> Driver:
    carrier = Client(
        name="Scan Test Co",
        usdot_number="9991234",
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)
    driver = Driver(client_id=carrier.id, first_name="Scan", last_name="Tester")
    await driver.save(db)
    return driver


def _cdl_stub() -> ExtractedCDLData:
    """Minimal fully-populated extraction result (every field is required)."""
    return ExtractedCDLData(
        first_name="Html",
        middle_name=None,
        last_name="Upload",
        date_of_birth=date(1985, 6, 1),
        license_number="DL999",
        state="TX",
        expiration_date=date(2030, 1, 1),
        cdl_class="A",
        endorsements=[],
        restrictions=[],
        confidence_score=0.8,
    )


def _mock_s3() -> MagicMock:
    s3 = MagicMock()
    s3.upload_file.return_value = True
    return s3


class TestPublicDocumentScan:
    async def test_scan_cdl_returns_mapped_fields_and_stores_document(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver(db)
        cdl = ExtractedCDLData(
            first_name="John",
            middle_name="Q",
            last_name="Driver",
            date_of_birth=date(1985, 6, 1),
            license_number="DL12345678",
            state="TX",
            expiration_date=date(2030, 1, 1),
            cdl_class="A",
            endorsements=["H", "N"],
            restrictions=[],
            confidence_score=0.95,
        )
        with (
            patch(f"{DOCS}.preprocess_image", side_effect=lambda b: b),
            patch(
                f"{DOCS}.detect_document_type",
                new=AsyncMock(
                    return_value=DocumentValidation(
                        document_type="CDL",
                        confidence_score=0.9,
                        issuing_authority="TX",
                        quality_issues=[],
                    )
                ),
            ),
            patch(f"{DOCS}.extract_cdl_data", new=AsyncMock(return_value=cdl)),
            patch(f"{PUBLIC}.get_s3_service", return_value=_mock_s3()),
        ):
            resp = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/scan/cdl",
                files={"file": ("cdl.jpg", b"\xff\xd8fakejpeg", "image/jpeg")},
            )

        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["document_type"] == "CDL Front"
        fields = body["fields"]
        assert fields["license_number"] == "DL12345678"
        assert fields["license_state"] == "TX"
        assert fields["license_class"] == "A"
        assert fields["license_expiration"] == "2030-01-01"
        assert fields["first_name"] == "John"
        assert fields["is_commercial_license"] is True
        # H -> HazMat, N -> Tanker (mapped to the form's checkbox labels)
        endorsements = set(fields["endorsements"].split(","))
        assert endorsements == {"HazMat", "Tanker"}

        # The file is stored under the canonical "CDL Front" document type.
        stored = (
            (
                await db.execute(
                    select(EntityDocument).where(
                        EntityDocument.entity_type == EntityType.candidate,
                        EntityDocument.entity_id == driver.id,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(stored) == 1
        assert stored[0].document_type == "CDL Front"

    async def test_scan_cdl_with_back_stores_both_front_and_back(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver(db)
        front = ExtractedCDLData(
            first_name="John",
            middle_name=None,
            last_name="Driver",
            date_of_birth=None,
            license_number="DL1",
            state="TX",
            expiration_date=None,
            cdl_class="A",
            endorsements=["N"],
            confidence_score=0.9,
        )
        back = ExtractedCDLData(
            first_name=None,
            middle_name=None,
            last_name=None,
            date_of_birth=None,
            license_number=None,
            state=None,
            expiration_date=None,
            cdl_class=None,
            endorsements=["H"],
            confidence_score=0.8,
        )
        with (
            patch(f"{DOCS}.preprocess_image", side_effect=lambda b: b),
            patch(
                f"{DOCS}.detect_document_type",
                new=AsyncMock(
                    return_value=DocumentValidation(
                        document_type="CDL",
                        confidence_score=0.9,
                        issuing_authority="TX",
                        quality_issues=[],
                    )
                ),
            ),
            patch(
                f"{DOCS}.extract_cdl_data",
                new=AsyncMock(side_effect=[front, back]),
            ),
            patch(f"{PUBLIC}.get_s3_service", return_value=_mock_s3()),
        ):
            resp = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/scan/cdl",
                files={
                    "file": ("front.jpg", b"\xff\xd8front", "image/jpeg"),
                    "back": ("back.jpg", b"\xff\xd8back", "image/jpeg"),
                },
            )

        assert resp.status_code == 201, resp.text
        # Endorsements from front + back are merged.
        assert set(resp.json()["fields"]["endorsements"].split(",")) == {
            "Tanker",
            "HazMat",
        }

        stored = (
            (
                await db.execute(
                    select(EntityDocument).where(
                        EntityDocument.entity_type == EntityType.candidate,
                        EntityDocument.entity_id == driver.id,
                    )
                )
            )
            .scalars()
            .all()
        )
        types = {d.document_type for d in stored}
        assert types == {"CDL Front", "CDL Back"}

    async def test_scan_medical_card_returns_mapped_fields(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver(db)
        med = ExtractedMedicalCardData(
            driver_name="John Driver",
            date_of_birth=date(1985, 6, 1),
            examiner_name="Dr. Jane Doe",
            exam_date=date(2026, 1, 1),
            expiration_date=date(2028, 1, 1),
            determination="qualified",
            confidence_score=0.9,
        )
        with (
            patch(f"{DOCS}.preprocess_image", side_effect=lambda b: b),
            patch(
                f"{DOCS}.detect_document_type",
                new=AsyncMock(
                    return_value=DocumentValidation(
                        document_type="Medical Card",
                        confidence_score=0.9,
                        issuing_authority=None,
                        quality_issues=["glare"],
                    )
                ),
            ),
            patch(f"{DOCS}.extract_medical_card_data", new=AsyncMock(return_value=med)),
            patch(f"{PUBLIC}.get_s3_service", return_value=_mock_s3()),
        ):
            resp = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/scan/medical_card",
                files={"file": ("med.jpg", b"\xff\xd8fakejpeg", "image/jpeg")},
            )

        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["document_type"] == "Medical card"
        assert body["quality_issues"] == ["glare"]
        fields = body["fields"]
        assert fields["dot_medical_expiration"] == "2028-01-01"
        assert fields["medical_examiner_name"] == "Dr. Jane Doe"

    async def test_scan_accepts_html_by_rendering_it_to_pdf(
        self, client: AsyncClient, db: AsyncSession
    ):
        """An .html print-out is rendered to PDF before vision extraction.

        Vision reads PDFs and images only, so handing ``preprocess_image`` raw
        markup raises outside any handler and the applicant gets a 500 — on an
        upload surface the feature advertises as accepting HTML. The driver-api
        twin of this endpoint coerces first; this one has to as well.
        """
        driver = await _make_driver(db)
        seen: list[bytes] = []
        cdl = _cdl_stub()
        html = (
            b"<html><body><h1>Texas MVR</h1>"
            b"<table><tr><td>DL999</td></tr></table></body></html>"
        )

        def _capture(content: bytes) -> bytes:
            seen.append(content)
            return content

        with (
            patch(f"{DOCS}.preprocess_image", side_effect=_capture),
            patch(
                f"{DOCS}.detect_document_type",
                new=AsyncMock(
                    return_value=DocumentValidation(
                        document_type="CDL",
                        confidence_score=0.9,
                        issuing_authority="TX",
                        quality_issues=[],
                    )
                ),
            ),
            patch(f"{DOCS}.extract_cdl_data", new=AsyncMock(return_value=cdl)),
            patch(f"{PUBLIC}.get_s3_service", return_value=_mock_s3()),
        ):
            resp = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/scan/cdl",
                files={"file": ("mvr.html", html, "text/html")},
            )

        assert resp.status_code == 201, resp.text
        # Extraction saw a PDF, not the markup.
        assert seen and seen[0].startswith(b"%PDF")

    async def test_scan_stores_html_upload_inert(
        self, client: AsyncClient, db: AsyncSession
    ):
        """The *original* markup is what gets stored — and stored unrenderable."""
        driver = await _make_driver(db)
        s3 = _mock_s3()
        cdl = _cdl_stub()
        html = b"<html><body><p>MVR</p></body></html>"

        with (
            patch(f"{DOCS}.preprocess_image", side_effect=lambda b: b),
            patch(
                f"{DOCS}.detect_document_type",
                new=AsyncMock(
                    return_value=DocumentValidation(
                        document_type="CDL",
                        confidence_score=0.9,
                        issuing_authority="TX",
                        quality_issues=[],
                    )
                ),
            ),
            patch(f"{DOCS}.extract_cdl_data", new=AsyncMock(return_value=cdl)),
            patch(f"{PUBLIC}.get_s3_service", return_value=s3),
        ):
            resp = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/scan/cdl",
                files={"file": ("mvr.html", html, "text/html")},
            )

        assert resp.status_code == 201, resp.text
        upload_kwargs = s3.upload_file.call_args.kwargs
        assert upload_kwargs["file_content"] == html
        assert upload_kwargs["content_type"] == "text/plain; charset=utf-8"
        assert upload_kwargs["content_disposition"] == "attachment"

    async def test_scan_types_an_html_fragment_from_its_extension(
        self, client: AsyncClient, db: AsyncSession
    ):
        """``<table>``-first markup has no document tag to sniff — the name does it."""
        driver = await _make_driver(db)
        s3 = _mock_s3()
        cdl = _cdl_stub()

        with (
            patch(f"{DOCS}.preprocess_image", side_effect=lambda b: b),
            patch(
                f"{DOCS}.detect_document_type",
                new=AsyncMock(
                    return_value=DocumentValidation(
                        document_type="CDL",
                        confidence_score=0.9,
                        issuing_authority="TX",
                        quality_issues=[],
                    )
                ),
            ),
            patch(f"{DOCS}.extract_cdl_data", new=AsyncMock(return_value=cdl)),
            patch(f"{PUBLIC}.get_s3_service", return_value=s3),
        ):
            resp = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/scan/cdl",
                files={
                    "file": (
                        "mvr.html",
                        b"<table><tr><td>DL999</td></tr></table>",
                        "application/octet-stream",
                    )
                },
            )

        assert resp.status_code == 201, resp.text
        upload_kwargs = s3.upload_file.call_args.kwargs
        assert upload_kwargs["content_type"] == "text/plain; charset=utf-8"
        assert upload_kwargs["content_disposition"] == "attachment"

    async def test_scan_invalid_doc_kind_returns_400(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver(db)
        resp = await client.post(
            f"/api/v1/public/apply/{driver.application_token}/scan/passport",
            files={"file": ("x.jpg", b"data", "image/jpeg")},
        )
        assert resp.status_code == 400

    async def test_scan_unknown_token_returns_404(
        self, client: AsyncClient, db: AsyncSession
    ):
        resp = await client.post(
            "/api/v1/public/apply/does-not-exist/scan/cdl",
            files={"file": ("x.jpg", b"data", "image/jpeg")},
        )
        assert resp.status_code == 404

    @pytest.mark.parametrize("doc_kind", ["cdl", "medical_card"])
    async def test_scan_empty_file_returns_400(
        self, client: AsyncClient, db: AsyncSession, doc_kind: str
    ):
        driver = await _make_driver(db)
        with patch(f"{PUBLIC}.get_s3_service", return_value=_mock_s3()):
            resp = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/scan/{doc_kind}",
                files={"file": ("empty.jpg", b"", "image/jpeg")},
            )
        assert resp.status_code == 400
