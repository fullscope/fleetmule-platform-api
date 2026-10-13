"""Integration tests for adopted initials on POST /api/v1/public/sign/{uuid}/{token}.

The guided signing flows capture a typed name *and* typed initials, but only
``signature_data`` used to reach the API, so every ``initials`` field on the
signed PDF was stamped with the full signature. ``initials_data`` now carries
the initials image, which the endpoint writes into the signer's initials
fields in ``agreement.field_values``.
"""

from __future__ import annotations

import base64
from io import BytesIO
from unittest.mock import MagicMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignSigner,
    EsignStatus,
    EsignTemplate,
    RendererType,
)
from httpx import AsyncClient
from PIL import Image, ImageDraw
from sqlalchemy.ext.asyncio import AsyncSession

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

_PLACEMENT = {"x": 50, "y": 600, "page": 0, "width": 100, "height": 28}

_FIELDS = {
    "signer_roles": [{"role": "driver", "label": "Driver", "order": 1}],
    "sections": [
        {
            "id": "overlay_fields",
            "title": "",
            "order": 0,
            "fields": [
                {
                    "id": "sig_1",
                    "label": "Signature",
                    "type": "signature",
                    "required": False,
                    "signer_role": "driver",
                    "order": 0,
                },
                {
                    "id": "initials_1",
                    "label": "Initials",
                    "type": "initials",
                    "required": False,
                    "signer_role": "driver",
                    "order": 1,
                },
                {
                    "id": "initials_2",
                    "label": "Initials",
                    "type": "initials",
                    "required": False,
                    "signer_role": "driver",
                    "order": 2,
                },
            ],
        }
    ],
}

_OVERLAY = {
    "fields": {},
    "checkboxes": {},
    "signatures": {
        "sig_1": {**_PLACEMENT, "width": 200, "signer_role": "driver"},
        "initials_1": {**_PLACEMENT, "signer_role": "driver"},
        "initials_2": {**_PLACEMENT, "y": 560, "signer_role": "driver"},
    },
}


def _image_data_uri(width: int, height: int) -> str:
    img = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    ImageDraw.Draw(img).line(
        [(5, height // 2), (width - 5, height // 2)], fill=(0, 0, 0, 255), width=4
    )
    buf = BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_SIGNATURE = _image_data_uri(400, 80)
_INITIALS = _image_data_uri(90, 60)


def _mock_s3():
    s3 = MagicMock()
    s3.object_exists.return_value = False
    s3.upload_file.return_value = True
    s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
    s3.download_file.return_value = _MINIMAL_PDF
    return s3


def _mock_pdf_service():
    pdf = MagicMock()
    pdf.generate_esign_pdf.return_value = _MINIMAL_PDF
    pdf.generate_overlay_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signed_document_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signatures_page_pdf.return_value = _MINIMAL_PDF
    pdf.generate_weasyprint_pdf.return_value = _MINIMAL_PDF
    return pdf


async def _setup(
    db: AsyncSession,
    *,
    usdot: str,
    renderer_type: RendererType = RendererType.pdf_overlay,
) -> tuple[EsignAgreement, EsignSigner]:
    carrier = Client(
        name=f"Initials Carrier {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    template = EsignTemplate(
        client_id=carrier.id,
        name="Initials Agreement",
        content_html=(
            None
            if renderer_type == RendererType.pdf_overlay
            else "<p>{{initials_1}} {{initials_2}} {{sig_1}}</p>"
        ),
        s3_key="templates/initials.pdf"
        if renderer_type == RendererType.pdf_overlay
        else None,
        fields_definition=_FIELDS,
        overlay_config=_OVERLAY if renderer_type == RendererType.pdf_overlay else None,
        renderer_type=renderer_type,
        status=EsignStatus.active,
    )
    await template.save(db)

    agreement = EsignAgreement(
        client_id=carrier.id,
        template_id=template.id,
        entity_type="driver",
        entity_id=1,
        status="pending",
    )
    await agreement.save(db)

    signer = EsignSigner(
        agreement_id=agreement.id,
        name="Cherry Rose Solayao",
        email="crs@example.com",
        status="pending",
        order=1,
    )
    await signer.save(db)
    return agreement, signer


async def _sign(
    client: AsyncClient,
    agreement: EsignAgreement,
    signer: EsignSigner,
    **extra,
):
    payload = {
        "signer_name": signer.name,
        "signature_data": _SIGNATURE,
        "user_agent": "Mozilla/5.0",
        **extra,
    }
    with (
        patch("fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()),
        patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf_service()),
        patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=MagicMock(),
        ),
    ):
        return await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}", json=payload
        )


class TestAdoptedInitials:
    async def test_initials_data_fills_initials_fields_not_signature(
        self, client: AsyncClient, db: AsyncSession
    ):
        agreement, signer = await _setup(db, usdot="IN100001")

        response = await _sign(client, agreement, signer, initials_data=_INITIALS)

        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        await db.refresh(signer)
        values = agreement.field_values or {}
        initials_1 = values.get("initials_1")
        assert initials_1 and initials_1.startswith("data:image/png;base64,")
        assert values.get("initials_2") == initials_1
        assert initials_1 != signer.signature_data
        # The signature placement still comes from signer.signature_data.
        assert "sig_1" not in values

    async def test_without_initials_data_initials_fields_stay_empty(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Older clients: nothing stored, so rendering falls back to the signature."""
        agreement, signer = await _setup(db, usdot="IN100002")

        response = await _sign(client, agreement, signer)

        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        values = agreement.field_values or {}
        assert "initials_1" not in values
        assert "initials_2" not in values

    async def test_per_field_initials_are_not_overwritten(
        self, client: AsyncClient, db: AsyncSession
    ):
        """An initials box drawn inline keeps its own image."""
        agreement, signer = await _setup(db, usdot="IN100003")
        drawn = _image_data_uri(70, 50)

        response = await _sign(
            client,
            agreement,
            signer,
            initials_data=_INITIALS,
            field_values={"initials_1": drawn},
        )

        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        values = agreement.field_values or {}
        # The drawn box keeps its own (normalized) image; the other gets the
        # adopted initials.
        assert values["initials_1"].startswith("data:image/png;base64,")
        assert values["initials_2"].startswith("data:image/png;base64,")
        assert values["initials_1"] != values["initials_2"]

    async def test_html_renderer_does_not_store_initials_images(
        self, client: AsyncClient, db: AsyncSession
    ):
        """html templates render fields as text, so an image would print as base64."""
        agreement, signer = await _setup(
            db, usdot="IN100004", renderer_type=RendererType.html
        )

        response = await _sign(client, agreement, signer, initials_data=_INITIALS)

        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        assert "initials_1" not in (agreement.field_values or {})

    async def test_rejects_non_image_initials_data(
        self, client: AsyncClient, db: AsyncSession
    ):
        agreement, signer = await _setup(db, usdot="IN100005")

        response = await _sign(
            client, agreement, signer, initials_data="javascript:alert(1)"
        )

        assert response.status_code == 422


_UNSCOPED_FIELDS = {
    "sections": [
        {
            "id": "overlay_fields",
            "fields": [
                {"id": "sig_1", "label": "Signature", "type": "signature"},
                {"id": "initials_1", "label": "Initials", "type": "initials"},
            ],
        }
    ],
}

_UNSCOPED_OVERLAY = {
    "fields": {},
    "checkboxes": {},
    "signatures": {"sig_1": {**_PLACEMENT}, "initials_1": {**_PLACEMENT}},
}


class TestUnscopedInitials:
    """A role-less initials field belongs to the first signer, as at render time."""

    async def _two_signer_agreement(
        self, db: AsyncSession, usdot: str
    ) -> tuple[EsignAgreement, EsignSigner, EsignSigner]:
        carrier = Client(
            name=f"Initials Carrier {usdot}",
            usdot_number=usdot,
            driver_count=1,
            vehicle_count=0,
        )
        await carrier.save(db)
        template = EsignTemplate(
            client_id=carrier.id,
            name="Unscoped Initials",
            s3_key="templates/initials.pdf",
            fields_definition=_UNSCOPED_FIELDS,
            overlay_config=_UNSCOPED_OVERLAY,
            renderer_type=RendererType.pdf_overlay,
            status=EsignStatus.active,
        )
        await template.save(db)
        agreement = EsignAgreement(
            client_id=carrier.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            signer_order_mode="parallel",
        )
        await agreement.save(db)
        first = EsignSigner(
            agreement_id=agreement.id,
            name="First Signer",
            email="first@example.com",
            status="pending",
            order=1,
        )
        await first.save(db)
        second = EsignSigner(
            agreement_id=agreement.id,
            name="Second Signer",
            email="second@example.com",
            status="pending",
            order=2,
        )
        await second.save(db)
        return agreement, first, second

    async def test_later_signer_signing_first_does_not_claim_unscoped_initials(
        self, client: AsyncClient, db: AsyncSession
    ):
        agreement, first, second = await self._two_signer_agreement(db, "IN100006")

        response = await _sign(client, agreement, second, initials_data=_INITIALS)
        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        assert "initials_1" not in (agreement.field_values or {})

        response = await _sign(client, agreement, first, initials_data=_INITIALS)
        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        assert (
            (agreement.field_values or {})
            .get("initials_1", "")
            .startswith("data:image/png;base64,")
        )


_TWO_ROLE_FIELDS = {
    "signer_roles": [
        {"role": "driver", "label": "Driver", "order": 1},
        {"role": "carrier", "label": "Carrier", "order": 2},
    ],
    "sections": [
        {
            "id": "s",
            "fields": [
                {"id": "driver_sig", "type": "signature", "signer_role": "driver"},
                {"id": "driver_ini", "type": "initials", "signer_role": "driver"},
                {"id": "carrier_sig", "type": "signature", "signer_role": "carrier"},
                {"id": "carrier_ini", "type": "initials", "signer_role": "carrier"},
                {"id": "note", "type": "text", "signer_role": "driver"},
            ],
        }
    ],
}


class TestSignatureKeysAreScopedToTheSigner:
    """A signer cannot write another signer's signature or initials."""

    async def _two_role_agreement(
        self, db: AsyncSession, usdot: str, renderer_type: RendererType
    ) -> tuple[EsignAgreement, EsignSigner, EsignSigner]:
        carrier = Client(
            name=f"Initials Carrier {usdot}",
            usdot_number=usdot,
            driver_count=1,
            vehicle_count=0,
        )
        await carrier.save(db)
        overlay = renderer_type == RendererType.pdf_overlay
        template = EsignTemplate(
            client_id=carrier.id,
            name="Two Role",
            content_html=None
            if overlay
            else "<p>{{driver_sig}} {{driver_ini}} {{carrier_sig}} {{carrier_ini}}</p>",
            s3_key="templates/two.pdf" if overlay else None,
            fields_definition=_TWO_ROLE_FIELDS,
            overlay_config={
                "fields": {},
                "checkboxes": {},
                "signatures": {
                    "driver_sig": {**_PLACEMENT, "signer_role": "driver"},
                    "driver_ini": {**_PLACEMENT, "signer_role": "driver"},
                    "carrier_sig": {**_PLACEMENT, "signer_role": "carrier"},
                    "carrier_ini": {**_PLACEMENT, "signer_role": "carrier"},
                },
            }
            if overlay
            else None,
            renderer_type=renderer_type,
            status=EsignStatus.active,
        )
        await template.save(db)
        agreement = EsignAgreement(
            client_id=carrier.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)
        driver = EsignSigner(
            agreement_id=agreement.id,
            name="Driver Signer",
            email="driver@example.com",
            status="pending",
            order=1,
        )
        await driver.save(db)
        carrier_signer = EsignSigner(
            agreement_id=agreement.id,
            name="Carrier Signer",
            email="carrier@example.com",
            status="pending",
            order=2,
        )
        await carrier_signer.save(db)
        return agreement, driver, carrier_signer

    async def test_weasyprint_driver_cannot_forge_carrier_fields(
        self, client: AsyncClient, db: AsyncSession
    ):
        agreement, driver, carrier_signer = await self._two_role_agreement(
            db, "IN100007", RendererType.weasyprint
        )
        forged = _image_data_uri(30, 30)

        response = await _sign(
            client,
            agreement,
            driver,
            initials_data=_INITIALS,
            field_values={
                "note": "hello",
                "carrier_sig": forged,
                "carrier_ini": forged,
            },
        )

        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        await db.refresh(driver)
        values = agreement.field_values or {}
        assert "carrier_sig" not in values
        assert "carrier_ini" not in values
        assert values["note"] == "hello"
        assert values["driver_ini"].startswith("data:image/png;base64,")
        assert "carrier_sig" not in (driver.filled_fields or {})

        # The carrier's own adopted initials still land in their field.
        response = await _sign(
            client, agreement, carrier_signer, initials_data=_INITIALS
        )
        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        assert agreement.field_values["carrier_ini"].startswith(
            "data:image/png;base64,"
        )

    async def test_overlay_later_signer_cannot_overwrite_earlier_signature(
        self, client: AsyncClient, db: AsyncSession
    ):
        agreement, driver, carrier_signer = await self._two_role_agreement(
            db, "IN100008", RendererType.pdf_overlay
        )
        drawn = _image_data_uri(120, 40)
        response = await _sign(
            client, agreement, driver, field_values={"driver_sig": drawn}
        )
        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        driver_sig = agreement.field_values["driver_sig"]

        # Clients echo existing_values back; a changed value must not stick.
        response = await _sign(
            client,
            agreement,
            carrier_signer,
            field_values={
                **agreement.field_values,
                "driver_sig": _image_data_uri(30, 30),
            },
        )

        assert response.status_code == 200, response.text
        await db.refresh(agreement)
        assert agreement.field_values["driver_sig"] == driver_sig

    async def test_oversized_inline_capture_is_rejected(
        self, client: AsyncClient, db: AsyncSession
    ):
        agreement, driver, _ = await self._two_role_agreement(
            db, "IN100009", RendererType.pdf_overlay
        )
        huge = "data:image/png;base64," + "A" * 500_001

        response = await _sign(
            client, agreement, driver, field_values={"driver_sig": huge}
        )

        assert response.status_code == 400
