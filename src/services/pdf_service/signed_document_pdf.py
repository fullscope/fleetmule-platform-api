"""Mixin for generating signed eSign document PDFs using ReportLab."""

import base64
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Image, Paragraph, Spacer, Table, TableStyle

from src.db.models.esign import EsignSigner

from .base import PDFBase
from .html_to_flowables import html_to_flowables
from .utils import format_value

# Load example signature image for preview PDF generation
_EXAMPLE_SIG_PATH = Path(__file__).parent / "assets" / "example_signature.png"
if _EXAMPLE_SIG_PATH.exists():
    EXAMPLE_SIGNATURE_B64 = (
        "data:image/png;base64,"
        + base64.b64encode(_EXAMPLE_SIG_PATH.read_bytes()).decode()
    )
else:
    EXAMPLE_SIGNATURE_B64 = None


class SignedDocumentPDFMixin(PDFBase):
    """Mixin for generating signed eSign document PDFs."""

    # Signature layout: "side" = info left + signature right (compact)
    #                   "stacked" = info on top, signature below (traditional)
    SIGNATURE_LAYOUT = "side"

    def generate_signed_document_pdf(
        self,
        compiled_html: str,
        template_name: str,
        signers: list[EsignSigner],
    ) -> bytes:
        """Generate the final signed document PDF from compiled template HTML.

        Converts the compiled HTML (with field placeholders already replaced)
        into ReportLab flowables, then appends a signatures section with each
        signer's name, email, signed date, and signature image.

        Args:
            compiled_html: Template HTML with all {{field}} placeholders replaced.
            template_name: Name of the eSign template (used as document title).
            signers: List of EsignSigner objects (all signers for this agreement).

        Returns:
            PDF as bytes.
        """
        buffer = BytesIO()

        doc = self._build_doc(
            buffer,
            title=template_name,
            author=self.BRAND_NAME,
        )

        styles = self._get_styles()
        Story = []

        # Convert template body HTML to flowables
        body_flowables = html_to_flowables(
            compiled_html, styles, available_width=doc.width
        )
        Story.extend(body_flowables)

        # Signature section separator
        Story.append(Spacer(1, 0.4 * inch))
        Story.append(
            HRFlowable(
                width="100%",
                thickness=1,
                color=self.BORDER_COLOR,
                spaceAfter=12,
                spaceBefore=4,
            )
        )
        Story.append(Paragraph("Signatures", styles["section_header"]))
        Story.append(Spacer(1, 0.1 * inch))

        # Render each signer
        for signer in signers:
            sig_img = self._decode_signature_image(signer)

            if self.SIGNATURE_LAYOUT == "side":
                self._render_signer_side(Story, signer, sig_img, styles, doc.width)
            else:
                self._render_signer_stacked(Story, signer, sig_img, styles)

            Story.append(Spacer(1, 0.25 * inch))

        # Footer notice
        Story.append(Spacer(1, 0.2 * inch))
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

    def generate_signatures_page_pdf(
        self,
        template_name: str,
        signers: list[EsignSigner],
    ) -> bytes:
        """Generate a standalone signatures page PDF to append to uploaded PDFs.

        Produces a page containing only the "Signatures" header and each
        signer block (rendered with ``_render_signer_side``), without any
        HTML body.  Intended to be merged after the original uploaded PDF for
        PDF-type templates.

        Args:
            template_name: Name of the eSign template (used as document title).
            signers: List of EsignSigner objects for the agreement.

        Returns:
            PDF as bytes.
        """
        buffer = BytesIO()
        doc = self._build_doc(buffer, title=template_name, author=self.BRAND_NAME)
        styles = self._get_styles()
        Story = []

        Story.append(Paragraph("Signatures", styles["section_header"]))
        Story.append(Spacer(1, 0.1 * inch))

        for signer in signers:
            sig_img = self._decode_signature_image(signer)
            if self.SIGNATURE_LAYOUT == "side":
                self._render_signer_side(Story, signer, sig_img, styles, doc.width)
            else:
                self._render_signer_stacked(Story, signer, sig_img, styles)
            Story.append(Spacer(1, 0.25 * inch))

        Story.append(Spacer(1, 0.2 * inch))
        Story.append(
            Paragraph(
                "This document was electronically signed via Fleetmule Platform",
                styles["footer"],
            )
        )

        def page_hook(canvas, doc):
            self._draw_universal_header(canvas, doc)
            self._draw_universal_footer(canvas, doc)

        doc.build(Story, onFirstPage=page_hook, onLaterPages=page_hook)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    def generate_preview_pdf(
        self,
        compiled_html: str,
        template_name: str,
        signer_roles: list[dict] | None = None,
    ) -> bytes:
        """Generate a preview PDF by delegating to generate_signed_document_pdf.

        Builds mock signers from ``signer_roles`` (with example signature
        image) and delegates to the production PDF method so preview and
        production output are always identical in layout.

        Args:
            compiled_html: Template HTML with ``{{field}}`` placeholders replaced.
            template_name: Name of the eSign template (used as document title).
            signer_roles: Optional list of signer role dicts from fields_definition.
                Each dict may contain ``name``, ``email``, ``label``, ``role``,
                and ``order`` keys. When provided, mock signers are built from
                these roles; otherwise a single default mock signer is used.

        Returns:
            PDF as bytes.
        """
        from datetime import UTC, datetime

        mock_signers = []
        if signer_roles:
            for role in signer_roles:
                mock_signers.append(
                    SimpleNamespace(
                        name=role.get("name", f"{role.get('label', 'Signer')}"),
                        email=role.get(
                            "email", f"{role.get('role', 'signer')}@example.com"
                        ),
                        signed_at=datetime.now(UTC),
                        ip_address="192.168.1.1",
                        signature_data=EXAMPLE_SIGNATURE_B64,
                    )
                )

        # Fall back to a single default mock signer when no roles are defined
        if not mock_signers:
            mock_signers.append(
                SimpleNamespace(
                    name="Signer Name",
                    email="signer@example.com",
                    signed_at=datetime.now(UTC),
                    ip_address="192.168.1.1",
                    signature_data=EXAMPLE_SIGNATURE_B64,
                )
            )

        return self.generate_signed_document_pdf(
            compiled_html, template_name, mock_signers
        )

    # ------------------------------------------------------------------
    # Signature layout helpers
    # ------------------------------------------------------------------

    def _decode_signature_image(self, signer: EsignSigner) -> Image | None:
        """Decode a signer's base64 signature data into a ReportLab Image."""
        if not getattr(signer, "signature_data", None):
            return None
        try:
            b64_str = signer.signature_data
            if "," in b64_str:
                b64_str = b64_str.split(",")[1]

            img_data = base64.b64decode(b64_str)
            img_buffer = BytesIO(img_data)
            img = Image(img_buffer)

            img.drawWidth = 2 * inch
            if img.imageWidth:
                img.drawHeight = img.drawWidth * (img.imageHeight / img.imageWidth)
            else:
                img.drawHeight = inch
            return img
        except Exception:
            return None

    def _render_signer_side(
        self,
        story: list,
        signer: EsignSigner,
        sig_img: Image | None,
        styles: dict,
        available_width: float,
    ) -> None:
        """Render signer info (left) alongside signature image (right)."""
        info_parts = [Paragraph(f"<b>{signer.name}</b>", styles["label"])]
        if signer.email:
            info_parts.append(Paragraph(signer.email, styles["value"]))
        if signer.signed_at:
            info_parts.append(
                Paragraph(f"Signed: {format_value(signer.signed_at)}", styles["muted"])
            )

        right_cell: list = []
        if sig_img:
            right_cell.append(sig_img)
        else:
            right_cell.append(Paragraph("<i>(no signature image)</i>", styles["muted"]))

        # Two-column table: info left, signature right
        info_width = available_width * 0.55
        sig_width = available_width - info_width  # avoid float rounding drift

        tbl = Table(
            [[info_parts, right_cell]],
            colWidths=[info_width, sig_width],
            hAlign="LEFT",
        )
        tbl.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(tbl)

    def _render_signer_stacked(
        self,
        story: list,
        signer: EsignSigner,
        sig_img: Image | None,
        styles: dict,
    ) -> None:
        """Render signer info on top, signature image below (traditional)."""
        story.append(Paragraph(f"Signer: {signer.name}", styles["label"]))

        if signer.email:
            story.append(Paragraph(f"Email: {signer.email}", styles["value"]))

        if signer.signed_at:
            story.append(
                Paragraph(f"Signed: {format_value(signer.signed_at)}", styles["value"])
            )

        if sig_img:
            story.append(Spacer(1, 0.1 * inch))
            story.append(sig_img)
        else:
            story.append(Paragraph("<i>(no signature image)</i>", styles["muted"]))
