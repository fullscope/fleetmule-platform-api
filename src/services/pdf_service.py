import base64
import html
from datetime import UTC, datetime
from io import BytesIO

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.db.models.esign import EsignSigner


def escape_for_pdf(text: str) -> str:
    """Escape text for safe rendering in ReportLab paragraphs."""
    if not text:
        return text
    # Convert to string if not already
    text = str(text)
    # Remove or escape problematic HTML/XML characters
    text = html.escape(text)
    return text


class PDFService:
    def _draw_universal_header(self, canvas, doc):
        canvas.saveState()
        # 1. Get current time
        now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

        # 2. Set font for the timestamp (small and gray)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(HexColor("#9ca3af"))  # Light gray

        # 3. Calculate position
        # letter[0] is width (612 pts), letter[1] is height (792 pts)
        page_width = letter[0]
        page_height = letter[1]

        x_pos = page_width - 40  # 40pts from right edge
        y_pos = page_height - 25  # 25pts from top edge

        # 4. Draw right-aligned string
        canvas.drawRightString(x_pos, y_pos, f"Generated: {now_str}")

        # 5. Set Metadata while we are here (previous request)
        canvas.setAuthor("Your System")
        canvas.setTitle("Driver Application")
        canvas.drawRightString(x_pos, 20, f"Page {doc.page}")

        canvas.restoreState()

    def _set_driver_app_metadata(self, canvas, driver_name):
        """Sets metadata specific to the Driver Application PDF."""
        canvas.setAuthor("Fleetmule Docs Generator")
        canvas.setTitle(f"Driver Candidate Application: {driver_name}")
        canvas.setSubject("Candidate Record")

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
            rightMargin=20,
            leftMargin=20,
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

    def generate_application_pdf(self, app_data: dict, driver_name: str) -> bytes:
        buffer = BytesIO()

        # 1. Setup Document
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40,
        )

        styles = getSampleStyleSheet()

        # 2. Define Colors
        primary_color = HexColor("#1e3a8a")  # Deep blue
        secondary_color = HexColor("#3b82f6")  # Light blue
        accent_color = HexColor("#10b981")  # Green
        light_gray = HexColor("#f3f4f6")  # Light gray
        text_dark = HexColor("#1f2937")  # Dark gray

        # 3. Create Custom Styles (Used for titles and table cell wrapping)
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=styles["Heading1"],
            fontSize=24,
            textColor=primary_color,
            spaceAfter=12,
            fontName="Helvetica-Bold",
        )

        header_style = ParagraphStyle(
            "CustomHeader",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=secondary_color,
            spaceAfter=8,
            spaceBefore=12,
            fontName="Helvetica-Bold",
        )

        # Style for the left column (labels)
        cell_style_bold = ParagraphStyle(
            "CellStyleBold",
            parent=styles["Normal"],
            fontSize=10,
            fontName="Helvetica-Bold",
            textColor=primary_color,
            leading=12,
        )

        # Style for the right column (values)
        cell_style_normal = ParagraphStyle(
            "CellStyleNormal",
            parent=styles["Normal"],
            fontSize=10,
            fontName="Helvetica",
            textColor=text_dark,
            leading=12,
        )

        Story = []

        # Add Header
        Story.append(Paragraph("DRIVER APPLICATION", title_style))
        Story.append(Spacer(1, 0.1 * inch))

        # --- Metadata Table ---
        metadata = [
            [
                Paragraph("Candidate name:", cell_style_bold),
                Paragraph(driver_name, cell_style_normal),
            ],
            [
                Paragraph("Last updated on:", cell_style_bold),
                Paragraph(
                    str(app_data.get("updated_at", "N/A") or "N/A"), cell_style_normal
                ),
            ],
            [
                Paragraph("Company name:", cell_style_bold),
                Paragraph(
                    str(app_data.get("client_name", "N/A") or "N/A"), cell_style_normal
                ),
            ],
        ]

        metadata_table = Table(
            metadata, colWidths=[1.5 * inch, 4.0 * inch], hAlign="LEFT"
        )
        metadata_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), light_gray),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        Story.append(metadata_table)
        Story.append(Spacer(1, 0.3 * inch))

        # --- General Information Table ---
        Story.append(Paragraph("General Information", header_style))

        skip_keys = {
            "id",
            "driver_id",
            "created_at",
            "updated_at",
            "client_name",
            "messages_history",
            "pydantic_ai_messages_json",
        }
        list_fields = [
            "employment_history",
            "address_history",
            "violations",
            "accidents",
            "unemployment_periods",
        ]

        general_data = []
        for k, v in app_data.items():
            if k in skip_keys or k in list_fields:
                continue
            key_formatted = k.replace("_", " ").title()
            val_str = str(v) if v is not None else "N/A"

            # Use Paragraphs to fix text overlap
            general_data.append(
                [
                    Paragraph(key_formatted, cell_style_bold),
                    Paragraph(val_str, cell_style_normal),
                ]
            )

        if general_data:
            # colWidths adjust to use more of the page and hAlign="LEFT" fixes the margin
            general_table = Table(
                general_data, colWidths=[2.5 * inch, 4.5 * inch], hAlign="LEFT"
            )
            general_table.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("FONTSIZE", (0, 0), (-1, -1), 10),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#e5e7eb")),
                        (
                            "ROWBACKGROUNDS",
                            (0, 0),
                            (-1, -1),
                            [HexColor("#ffffff"), light_gray],
                        ),
                    ]
                )
            )
            Story.append(general_table)
            Story.append(Spacer(1, 0.2 * inch))

        # --- List Field Tables (Employment, Violations, etc.) ---
        # Update cell style for these lists to distinguish them
        list_label_style = ParagraphStyle(
            "ListLabel", parent=cell_style_bold, textColor=accent_color
        )

        for field in list_fields:
            items = app_data.get(field, [])
            if items:
                Story.append(Paragraph(field.replace("_", " ").title(), header_style))
                for item in items:
                    item_data = []
                    for k, v in item.items():
                        if k in skip_keys or k.endswith("_id"):
                            continue
                        key_formatted = k.replace("_", " ").title()
                        val_str = str(v) if v is not None else "N/A"
                        item_data.append(
                            [
                                Paragraph(key_formatted, list_label_style),
                                Paragraph(val_str, cell_style_normal),
                            ]
                        )

                    if item_data:
                        item_table = Table(
                            item_data, colWidths=[2.5 * inch, 4.5 * inch], hAlign="LEFT"
                        )
                        item_table.setStyle(
                            TableStyle(
                                [
                                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                                    (
                                        "GRID",
                                        (0, 0),
                                        (-1, -1),
                                        0.5,
                                        HexColor("#e5e7eb"),
                                    ),
                                ]
                            )
                        )
                        Story.append(item_table)
                        Story.append(Spacer(1, 0.15 * inch))

        def page_setup_hook(canvas, doc):
            # 1. Call the universal part
            self._draw_universal_header(canvas, doc)

            # 2. Call the specific part
            self._set_driver_app_metadata(canvas, driver_name)

        doc.build(Story, onFirstPage=page_setup_hook, onLaterPages=page_setup_hook)

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes


pdf_service = PDFService()
