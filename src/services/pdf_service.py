import base64
from io import BytesIO

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

from src.db.models.esign import EsignSigner


class PDFService:
    def generate_pdf(self, template_name: str, data: dict) -> bytes:
        """
        Generate a PDF from a template and data.
        Placeholder implementation using reportlab or similar.
        """
        # TODO: Implement PDF generation
        print(f"Generating PDF for template {template_name}")
        return b"%PDF-1.4..."

    def generate_esign_pdf(
        self, agreement_title: str, client_name: str, signers: list[EsignSigner]
    ) -> bytes:
        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18,
        )

        styles = getSampleStyleSheet()
        title_style = styles["Heading1"]
        normal_style = styles["Normal"]

        Story = []

        Story.append(Paragraph("Digital Signature Certificate", title_style))
        Story.append(Spacer(1, 0.2 * inch))
        Story.append(
            Paragraph(
                f"Agreement: {agreement_title}", styles.get("Heading2", title_style)
            )
        )
        Story.append(Paragraph(f"Client: {client_name}", normal_style))
        Story.append(Spacer(1, 0.5 * inch))

        for signer in signers:
            Story.append(
                Paragraph(
                    f"Signer: {signer.name}", styles.get("Heading3", normal_style)
                )
            )
            if signer.signed_at:
                Story.append(
                    Paragraph(
                        f"Date: {signer.signed_at.strftime('%Y-%m-%d %H:%M:%S UTC')}",
                        normal_style,
                    )
                )
            if signer.ip_address:
                Story.append(
                    Paragraph(f"IP Address: {signer.ip_address}", normal_style)
                )

            if getattr(signer, "signature_data", None):
                try:
                    b64_str = signer.signature_data
                    if "," in b64_str:
                        b64_str = b64_str.split(",")[1]
                    img_data = base64.b64decode(b64_str)
                    img_buffer = BytesIO(img_data)
                    img = Image(img_buffer)
                    # keep aspect ratio
                    img.drawWidth = 2 * inch
                    # simple proportional scale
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
                            f"(Signature Image Failed to Load: {str(e)})", normal_style
                        )
                    )

            Story.append(Spacer(1, 0.3 * inch))

        Story.append(Spacer(1, 0.5 * inch))
        footer_style = ParagraphStyle(
            name="Footer", parent=styles["Italic"], fontSize=10, textColor="gray"
        )
        Story.append(Paragraph("This document was electronically signed", footer_style))

        doc.build(Story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes


pdf_service = PDFService()
