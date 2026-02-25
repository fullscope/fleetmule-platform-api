"""Mixin for generating electronic signature PDFs."""

import base64
from io import BytesIO

from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, Spacer

from src.db.models.esign import EsignSigner

from .base import PDFBase
from .utils import format_value


class EsignPDFMixin(PDFBase):
    """Mixin for electronic signature PDF generation."""

    def generate_esign_pdf(
        self, agreement_title: str, client_name: str, signers: list[EsignSigner]
    ) -> bytes:
        """
        Generate a digital signature certificate PDF.

        Args:
            agreement_title: Title of the agreement
            client_name: Name of the client/company
            signers: List of EsignSigner objects

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()

        # Build document with metadata
        doc = self._build_doc(
            buffer,
            title="Digital Signature Certificate",
            author=self.BRAND_NAME,
        )

        styles = self._get_styles()
        Story = []

        # Header
        Story.append(Paragraph("Digital Signature Certificate", styles["title"]))
        Story.append(Spacer(1, 0.2 * inch))

        # Agreement and client info
        Story.append(
            Paragraph(f"Agreement: {agreement_title}", styles["section_header"])
        )
        Story.append(Paragraph(f"Client: {client_name}", styles["value"]))
        Story.append(Spacer(1, 0.4 * inch))

        # Render each signer
        for signer in signers:
            Story.append(Paragraph(f"Signer: {signer.name}", styles["section_header"]))

            if signer.email:
                Story.append(Paragraph(f"Email: {signer.email}", styles["value"]))

            if signer.signed_at:
                signed_at_str = format_value(signer.signed_at)
                Story.append(Paragraph(f"Date: {signed_at_str}", styles["value"]))

            if signer.ip_address:
                Story.append(
                    Paragraph(f"IP Address: {signer.ip_address}", styles["value"])
                )

            # Render signature image if available
            if getattr(signer, "signature_data", None):
                try:
                    b64_str = signer.signature_data
                    # Handle data URI format (e.g., "data:image/png;base64,...")
                    if "," in b64_str:
                        b64_str = b64_str.split(",")[1]

                    # Decode and load image
                    img_data = base64.b64decode(b64_str)
                    img_buffer = BytesIO(img_data)
                    img = Image(img_buffer)

                    # Scale image keeping aspect ratio
                    img.drawWidth = 2 * inch
                    if img.imageWidth:
                        img.drawHeight = img.drawWidth * (
                            img.imageHeight / img.imageWidth
                        )
                    else:
                        img.drawHeight = inch

                    Story.append(Spacer(1, 0.1 * inch))
                    Story.append(img)
                except Exception as e:
                    Story.append(
                        Paragraph(
                            f"(Signature Image Failed to Load: {str(e)})",
                            styles["muted"],
                        )
                    )

            Story.append(Spacer(1, 0.3 * inch))

        # Footer
        Story.append(Spacer(1, 0.3 * inch))
        Story.append(
            Paragraph(
                "This document was electronically signed via Fleetmule Platform",
                styles["footer"],
            )
        )

        # Build PDF with header and footer on all pages
        def page_hook(canvas, doc):
            """Combined hook for header and footer."""
            self._draw_universal_header(canvas, doc)
            self._draw_universal_footer(canvas, doc)

        doc.build(
            Story,
            onFirstPage=page_hook,
            onLaterPages=page_hook,
        )

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes
