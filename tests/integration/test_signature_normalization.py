"""Integration tests for signature image normalization (ENG-387 / fleetmule-core#122).

Verifies that signature_data captured at retina-canvas resolution is
normalized (trimmed, downscaled to <=1000x350, re-encoded as a grayscale PNG)
before being persisted, at the ingestion points identified in the root-cause
analysis:

  - ``POST /api/v1/public/sign/{uuid}/{token}`` -> ``EsignSigner.signature_data``
  - ``POST /api/v1/public/apply/{token}/sign`` -> ``ApplicationSignature.signature_data``
    and ``DriverApplication.signature_data``
  - ``PATCH /api/v1/public/apply/{token}/consents`` -> ``DriverApplication.signature_data``
    (the only ingestion path that previously skipped normalization — see the
    backend code review that flagged it as a fix-up on top of ENG-387)

Also covers the 500_000-char size validator added to the driver-application
sign schema (``ApplicationSignatureCreate``) mirroring the existing esign
validator.
"""

from __future__ import annotations

import base64
import math
import random
from datetime import UTC, datetime, timedelta
from io import BytesIO
from unittest.mock import MagicMock, patch

from fleetmule_core.models.application import ApplicationSignature
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignSigner,
    EsignStatus,
    EsignTemplate,
)
from httpx import AsyncClient
from PIL import Image, ImageDraw
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_FORM_TEMPLATE_HTML = (
    "<h1>Agreement</h1><p>Driver: {{driver_name}}</p><p>Date: {{sign_date}}</p>"
)

_FORM_FIELDS_SINGLE_SIGNER = {
    "sections": [
        {
            "id": "driver_info",
            "title": "Driver Information",
            "order": 1,
            "fields": [
                {
                    "id": "driver_name",
                    "label": "Full Name",
                    "type": "text",
                    "required": True,
                    "signer_role": "driver",
                    "order": 1,
                },
                {
                    "id": "sign_date",
                    "label": "Date",
                    "type": "date",
                    "required": True,
                    "signer_role": "driver",
                    "order": 2,
                },
            ],
        },
    ],
    "signer_roles": [
        {"role": "driver", "label": "Driver", "order": 1},
    ],
}

# Minimal valid single-page PDF used by mocked S3/pdf_service calls.
_MINIMAL_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R>>endobj\n"
    b"xref\n0 4\n"
    b"0000000000 65535 f\r\n"
    b"0000000009 00000 n\r\n"
    b"0000000058 00000 n\r\n"
    b"0000000115 00000 n\r\n"
    b"trailer<</Size 4/Root 1 0 R>>\n"
    b"startxref\n190\n%%EOF\n"
)


def _mock_s3():
    """Return a MagicMock that satisfies all S3 calls made by the signing endpoint."""
    s3 = MagicMock()
    s3.object_exists.return_value = False
    s3.upload_file.return_value = True
    s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
    s3.download_file.return_value = _MINIMAL_PDF
    return s3


def _mock_pdf_service():
    """Return a MagicMock for pdf_service covering esign/signed-document methods."""
    pdf = MagicMock()
    pdf.generate_esign_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signed_document_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signatures_page_pdf.return_value = _MINIMAL_PDF
    pdf.generate_weasyprint_pdf.return_value = _MINIMAL_PDF
    return pdf


def _build_large_signature_data_uri(
    width: int = 1600, height: int = 500, supersample: int = 2
) -> str:
    """Build a synthetic retina-resolution signature PNG data-URI for tests.

    Draws an anti-aliased cursive-like stroke at ``supersample``x resolution
    then downscales with LANCZOS, mimicking a real signature-pad capture
    (gray-level noise at stroke edges rather than perfectly flat black/white)
    so the raw PNG is realistically poorly compressible — like
    ``fleetmule-core``'s own ``_large_signature`` helper. Saved *without*
    ``optimize=True`` to mirror an unoptimized browser canvas export. Stays
    comfortably under the 500_000-char schema validator cap while the source
    dimensions exceed the 1000x350 normalization ceiling, exercising the
    trim/downscale path.
    """
    sw, sh = width * supersample, height * supersample
    img = Image.new("RGBA", (sw, sh), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)

    rng = random.Random(42)
    n = 300
    x0, x1 = int(sw * 0.15), int(sw * 0.85)
    points = []
    for i in range(n):
        t = i / (n - 1)
        x = x0 + t * (x1 - x0)
        y = (
            sh / 2
            + math.sin(t * 18) * (sh * 0.18)
            + math.sin(t * 47) * (sh * 0.04)
            + rng.uniform(-sh * 0.01, sh * 0.01)
        )
        points.append((x, y))

    for i in range(len(points) - 1):
        stroke_width = max(2, int(supersample * 6 + 3 * math.sin(i * 0.3)))
        draw.line(
            [points[i], points[i + 1]], fill=(10, 10, 10, 255), width=stroke_width
        )

    img = img.resize((width, height), Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"


def _decode_data_uri(data_uri: str) -> Image.Image:
    b64_str = data_uri.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_str)
    return Image.open(BytesIO(img_bytes))


async def _make_driver_with_app(db: AsyncSession, *, usdot: str) -> Driver:
    carrier = Client(
        name=f"Signature Normalization Carrier {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Big",
        last_name="Signature",
        application_status=ApplicationStatus.in_progress,
    )
    await driver.save(db)
    await driver.get_application(db)
    return driver


def _complete_app_patch():
    return patch(
        "fleetmule_core.models.driver_application.DriverApplication.get_progress",
        return_value=(100, [], []),
    )


class TestEsignSignatureNormalization:
    """POST /api/v1/public/sign/{uuid}/{token} normalizes EsignSigner.signature_data."""

    async def test_sign_with_large_png_normalizes_stored_signature(
        self, client: AsyncClient, db: AsyncSession
    ):
        large_sig = _build_large_signature_data_uri()
        # Stays well under the 500_000-char schema validator cap.
        assert len(large_sig) < 500_000
        source_img = _decode_data_uri(large_sig)
        assert source_img.width > 1000 or source_img.height > 350

        test_client = Client(
            name="Signature Normalization Co",
            usdot_number="9911111",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Normalization Agreement",
            content_html=_FORM_TEMPLATE_HTML,
            fields_definition=_FORM_FIELDS_SINGLE_SIGNER,
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Big Signature Driver",
            email="big-sig@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "Big Signature Driver",
            "signature_data": large_sig,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "driver_name": "Big Signature",
                "sign_date": "03/07/2026",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200

        await db.refresh(signer)
        stored = signer.signature_data
        assert stored is not None
        assert stored.startswith("data:image/png;base64,")
        assert len(stored) < len(large_sig)

        normalized_img = _decode_data_uri(stored)
        assert normalized_img.width <= 1000
        assert normalized_img.height <= 350


class TestDriverApplicationSignatureNormalization:
    """POST /api/v1/public/apply/{token}/sign normalizes signature_data."""

    async def test_sign_with_large_png_normalizes_stored_signature(
        self, client: AsyncClient, db: AsyncSession
    ):
        large_sig = _build_large_signature_data_uri()
        assert len(large_sig) < 500_000
        source_img = _decode_data_uri(large_sig)
        assert source_img.width > 1000 or source_img.height > 350

        driver = await _make_driver_with_app(db, usdot="B3700001")
        token = driver.application_token

        payload = {
            "signer_name": "Big Signature",
            "signature_data": large_sig,
        }

        with _complete_app_patch():
            response = await client.post(
                f"/api/v1/public/apply/{token}/sign",
                json=payload,
            )

        assert response.status_code == 200

        await db.refresh(driver)
        app_obj = await driver.get_application(db)
        assert app_obj.signature_data is not None
        assert app_obj.signature_data.startswith("data:image/png;base64,")
        assert len(app_obj.signature_data) < len(large_sig)

        app_img = _decode_data_uri(app_obj.signature_data)
        assert app_img.width <= 1000
        assert app_img.height <= 350

        result = await db.exec(
            select(ApplicationSignature).where(
                ApplicationSignature.driver_id == driver.id
            )
        )
        signature_row = result.first()
        assert signature_row is not None
        assert signature_row.signature_data == app_obj.signature_data

    async def test_sign_with_oversized_signature_data_returns_422(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="B3700002")
        token = driver.application_token

        oversized_signature_data = "data:image/png;base64," + ("A" * 500_100)
        assert len(oversized_signature_data) > 500_000

        payload = {
            "signer_name": "Oversized Signature",
            "signature_data": oversized_signature_data,
        }

        with _complete_app_patch():
            response = await client.post(
                f"/api/v1/public/apply/{token}/sign",
                json=payload,
            )

        assert response.status_code == 422


def _naive_utc_now() -> datetime:
    """Return the current UTC time as a naive datetime (SQLite-safe)."""
    return datetime.now(UTC).replace(tzinfo=None)


async def _make_driver_with_consent_link(db: AsyncSession, *, usdot: str) -> Driver:
    """Create a Carrier + Driver with an active consent link and a DriverApplication row.

    ``application_consent_last_sent_at`` must be set for the consents
    endpoints to pass their 404 gate (see ``patch_consents``).
    """
    carrier = Client(
        name=f"Consent Signature Co {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Consent",
        last_name="Signature",
        application_status=ApplicationStatus.in_progress,
        application_consent_last_sent_at=_naive_utc_now() - timedelta(hours=1),
    )
    await driver.save(db)
    await driver.get_application(db)
    return driver


class TestConsentsSignatureNormalization:
    """PATCH /api/v1/public/apply/{token}/consents normalizes signature_data.

    ``ConsentSubmission.signature_data`` was persisted onto the driver
    application via a plain ``setattr`` loop without normalization — the
    only ingestion path that skipped ``normalize_signature_image``.
    """

    async def test_patch_consents_with_large_png_normalizes_stored_signature(
        self, client: AsyncClient, db: AsyncSession
    ):
        large_sig = _build_large_signature_data_uri()
        assert len(large_sig) < 500_000
        source_img = _decode_data_uri(large_sig)
        assert source_img.width > 1000 or source_img.height > 350

        driver = await _make_driver_with_consent_link(db, usdot="B3800001")
        token = driver.application_token

        response = await client.patch(
            f"/api/v1/public/apply/{token}/consents",
            json={"signature_data": large_sig},
        )

        assert response.status_code == 200

        app_obj = await driver.get_application(db)
        await db.refresh(app_obj)
        assert app_obj.signature_data is not None
        assert app_obj.signature_data.startswith("data:image/png;base64,")
        assert len(app_obj.signature_data) < len(large_sig)

        normalized_img = _decode_data_uri(app_obj.signature_data)
        assert normalized_img.width <= 1000
        assert normalized_img.height <= 350

    async def test_patch_consents_without_signature_data_leaves_it_unset(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_consent_link(db, usdot="B3800002")
        token = driver.application_token

        response = await client.patch(
            f"/api/v1/public/apply/{token}/consents",
            json={"sms_consent": True},
        )

        assert response.status_code == 200

        app_obj = await driver.get_application(db)
        await db.refresh(app_obj)
        assert app_obj.signature_data is None
