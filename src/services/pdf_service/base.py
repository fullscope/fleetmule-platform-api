"""PDF base class with shared styling, branding, and document setup."""

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate


class PDFBase:
    """Base class for PDF generation with brand constants and shared styles."""

    # Logo
    ASSETS_DIR = Path(__file__).parent / "assets"
    LOGO_PATH = ASSETS_DIR / "logo.png"
    LOGO_HEIGHT = 16

    # Brand Constants
    BRAND_NAME = "Fleetmule"
    BRAND_COLOR = HexColor("#6c79ff")
    SECONDARY_COLOR = HexColor("#6366f1")
    ACCENT_COLOR = HexColor("#6c79ff")
    TEXT_DARK = HexColor("#1f2937")
    TEXT_MUTED = HexColor("#6b7280")
    LIGHT_GRAY = HexColor("#f9fafb")
    BORDER_COLOR = HexColor("#e5e7eb")

    # Page Layout
    PAGE_SIZE = letter
    MARGIN = 0.6 * inch

    # Font Sizes
    FONT_TITLE = 22
    FONT_SECTION = 13
    FONT_LABEL = 10
    FONT_VALUE = 10
    FONT_SMALL = 8

    def _get_styles(self) -> dict:
        """Return a dict of named ParagraphStyle objects."""
        styles = {
            "title": ParagraphStyle(
                "CustomTitle",
                fontSize=self.FONT_TITLE,
                textColor=self.TEXT_DARK,
                spaceAfter=12,
                fontName="Helvetica-Bold",
            ),
            "section_header": ParagraphStyle(
                "SectionHeader",
                fontSize=self.FONT_SECTION,
                textColor=self.TEXT_DARK,
                spaceAfter=8,
                spaceBefore=12,
                fontName="Helvetica-Bold",
            ),
            "label": ParagraphStyle(
                "Label",
                fontSize=self.FONT_LABEL,
                fontName="Helvetica-Bold",
                textColor=self.TEXT_DARK,
                leading=12,
            ),
            "value": ParagraphStyle(
                "Value",
                fontSize=self.FONT_VALUE,
                fontName="Helvetica",
                textColor=self.TEXT_DARK,
                leading=12,
            ),
            "muted": ParagraphStyle(
                "Muted",
                fontSize=self.FONT_SMALL,
                fontName="Helvetica",
                textColor=self.TEXT_MUTED,
                leading=10,
            ),
            "footer": ParagraphStyle(
                "Footer",
                fontSize=self.FONT_SMALL,
                fontName="Helvetica",
                textColor=self.TEXT_MUTED,
                italic=True,
            ),
            "body": ParagraphStyle(
                "Body",
                fontSize=10,
                fontName="Helvetica",
                textColor=self.TEXT_DARK,
                leading=14,
                spaceAfter=8,
            ),
            "subsection_header": ParagraphStyle(
                "SubsectionHeader",
                fontSize=11,
                fontName="Helvetica-Bold",
                textColor=self.TEXT_DARK,
                spaceAfter=6,
                spaceBefore=10,
            ),
            "list_item": ParagraphStyle(
                "ListItem",
                fontSize=10,
                fontName="Helvetica",
                textColor=self.TEXT_DARK,
                leading=14,
                leftIndent=20,
                bulletIndent=10,
            ),
        }
        return styles

    def _draw_universal_header(self, canvas, doc):
        """Draw page header with brand logo, name, and timestamp."""
        canvas.saveState()

        # Get current time
        now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

        # Get page dimensions
        page_width, page_height = self.PAGE_SIZE

        # Header position from top of page
        header_y = page_height - 25

        # Draw logo if file exists
        logo_offset = 0
        if self.LOGO_PATH.exists():
            logo_height = self.LOGO_HEIGHT
            logo_width = logo_height  # Square logo
            # Align logo bottom with text baseline, nudge down for visual centering
            logo_y = header_y - 2
            canvas.drawImage(
                str(self.LOGO_PATH),
                40,
                logo_y,
                width=logo_width,
                height=logo_height,
                preserveAspectRatio=True,
                mask="auto",
            )
            logo_offset = logo_width + 4  # 4px gap between logo and text

        # Draw brand name (shifted right if logo present)
        canvas.setFont("Helvetica-Bold", 12)
        canvas.setFillColor(self.BRAND_COLOR)
        canvas.drawString(40 + logo_offset, header_y, self.BRAND_NAME)

        # Draw timestamp top-right
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(self.TEXT_MUTED)
        canvas.drawRightString(page_width - 40, header_y, f"Generated: {now_str}")

        # Draw horizontal rule below header
        canvas.setStrokeColor(self.BORDER_COLOR)
        canvas.setLineWidth(0.5)
        canvas.line(40, header_y - 10, page_width - 40, header_y - 10)

        canvas.restoreState()

    def _draw_universal_footer(self, canvas, doc):
        """Draw page footer with branding and page number."""
        canvas.saveState()

        # Draw top border line
        canvas.setStrokeColor(self.BORDER_COLOR)
        canvas.setLineWidth(0.5)
        page_width = self.PAGE_SIZE[0]
        canvas.line(40, 40, page_width - 40, 40)

        # Draw footer text
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(self.TEXT_MUTED)

        # Left: confidential notice
        canvas.drawString(40, 25, f"Confidential — {self.BRAND_NAME} Platform")

        # Right: page number
        canvas.drawRightString(page_width - 40, 25, f"Page {doc.page}")

        canvas.restoreState()

    def _build_doc(
        self, buffer: BytesIO, title: str = "", author: str = "", subject: str = ""
    ) -> SimpleDocTemplate:
        """
        Create and configure a SimpleDocTemplate with consistent margins and metadata.

        Args:
            buffer: BytesIO buffer to write PDF to
            title: PDF title
            author: PDF author
            subject: PDF subject

        Returns:
            Configured SimpleDocTemplate instance
        """
        doc = SimpleDocTemplate(
            buffer,
            pagesize=self.PAGE_SIZE,
            rightMargin=self.MARGIN,
            leftMargin=self.MARGIN,
            topMargin=self.MARGIN + 0.3 * inch,  # Room for header
            bottomMargin=self.MARGIN + 0.2 * inch,  # Room for footer
        )

        if title:
            doc.title = title
        if author:
            doc.author = author
        if subject:
            doc.subject = subject

        return doc
