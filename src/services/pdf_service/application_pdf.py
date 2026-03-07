"""Mixin for generating application PDFs."""

import base64
from io import BytesIO

from reportlab.lib.colors import HexColor, white
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from .base import PDFBase
from .utils import escape_for_pdf, format_value

# Section header background color (brand purple-blue)
SECTION_HEADER_COLOR = HexColor("#6c79ff")
ALT_ROW_COLOR = HexColor("#f2f2f2")
HEADER_ROW_COLOR = HexColor("#eef0ff")
GRID_COLOR = HexColor("#b0bec5")
LABEL_COLOR = HexColor("#546e7a")
WHITE = white


def _cell(text: str, style, bold: bool = False) -> Paragraph:
    """Wrap text in a Paragraph for use in a table cell."""
    safe = escape_for_pdf(str(text)) if text is not None else "—"
    if bold:
        safe = f"<b>{safe}</b>"
    return Paragraph(safe, style)


class ApplicationPDFMixin(PDFBase):
    """Mixin for application PDF generation."""

    def generate_application_pdf(self, app_data: dict, driver_name: str) -> bytes:
        """
        Generate a formatted application PDF matching the reference DOT Driver
        Application document.

        Args:
            app_data: Dictionary containing application data
            driver_name: Driver's full name for the PDF title

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()

        doc = self._build_doc(
            buffer,
            title=f"Driver Employment Application — {driver_name}",
            author=self.BRAND_NAME,
            subject="Driver Employment Application",
        )

        styles = self._get_styles()
        story = []

        # ------------------------------------------------------------------ #
        # Derive useful page width for table layout                           #
        # ------------------------------------------------------------------ #
        page_width, _ = self.PAGE_SIZE
        content_width = page_width - 2 * self.MARGIN

        # ------------------------------------------------------------------ #
        # Header: Title + Company Info Block                                  #
        # ------------------------------------------------------------------ #
        story.extend(
            self._build_header_block(app_data, driver_name, styles, content_width)
        )

        # ------------------------------------------------------------------ #
        # Page 1 – Applicant Information                                      #
        # ------------------------------------------------------------------ #
        story.extend(self._build_applicant_info(app_data, styles, content_width))

        # ------------------------------------------------------------------ #
        # Page 1 – Previous Three Years Residency                             #
        # ------------------------------------------------------------------ #
        story.extend(self._build_residency_section(app_data, styles, content_width))

        # ------------------------------------------------------------------ #
        # Page 1 – Drivers License Information                                #
        # ------------------------------------------------------------------ #
        story.extend(self._build_license_section(app_data, styles, content_width))

        # ------------------------------------------------------------------ #
        # Page 1 – Driver Experience                                          #
        # ------------------------------------------------------------------ #
        story.extend(self._build_driver_experience(app_data, styles, content_width))

        # ------------------------------------------------------------------ #
        # Page 2 – Accidents & Violations                                     #
        # ------------------------------------------------------------------ #
        story.append(PageBreak())
        story.extend(self._build_accidents_section(app_data, styles, content_width))
        story.extend(self._build_violations_section(app_data, styles, content_width))

        # ------------------------------------------------------------------ #
        # Page 2 – Required Questions & Education                             #
        # ------------------------------------------------------------------ #
        story.extend(self._build_required_questions(app_data, styles, content_width))
        story.extend(self._build_education_section(app_data, styles, content_width))

        # ------------------------------------------------------------------ #
        # Pages 3-4 – Employment History                                      #
        # ------------------------------------------------------------------ #
        story.append(PageBreak())
        story.extend(self._build_employment_history(app_data, styles, content_width))

        # ------------------------------------------------------------------ #
        # Last Page – Certification & Signature                               #
        # ------------------------------------------------------------------ #
        story.append(PageBreak())
        story.extend(self._build_signature_block(app_data, styles, content_width))

        # Build the PDF
        def page_hook(canvas, doc):
            self._draw_universal_header(canvas, doc)
            self._draw_universal_footer(canvas, doc)

        doc.build(story, onFirstPage=page_hook, onLaterPages=page_hook)

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    # ------------------------------------------------------------------ #
    # Private section builders                                            #
    # ------------------------------------------------------------------ #

    def _section_header(self, title: str, styles: dict, content_width: float) -> Table:
        """Return a full-width brand-colored section header as a Table."""
        style = self._make_section_header_style(styles)
        para = Paragraph(f"<b>{escape_for_pdf(title.upper())}</b>", style)
        t = Table([[para]], colWidths=[content_width], hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), SECTION_HEADER_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        t.spaceBefore = 12
        t.spaceAfter = 6
        return t

    def _make_section_header_style(self, styles: dict):
        """Build a ParagraphStyle for brand-colored section headers."""
        from reportlab.lib.styles import ParagraphStyle

        return ParagraphStyle(
            "SectionHeaderTeal",
            parent=styles["section_header"],
            textColor=WHITE,
            fontSize=10,
            fontName="Helvetica-Bold",
            spaceBefore=0,
            spaceAfter=0,
            leftIndent=0,
            rightIndent=0,
            leading=16,
        )

    def _make_label_style(self, styles: dict):
        """Small gray label style used above field values."""
        from reportlab.lib.styles import ParagraphStyle

        return ParagraphStyle(
            "FieldLabel",
            parent=styles["muted"],
            fontSize=7,
            textColor=LABEL_COLOR,
            leading=9,
            fontName="Helvetica",
        )

    def _make_value_style(self, styles: dict):
        """Normal black value style for field content."""
        from reportlab.lib.styles import ParagraphStyle

        return ParagraphStyle(
            "FieldValue",
            parent=styles["value"],
            fontSize=9,
            textColor=self.TEXT_DARK,
            leading=11,
            fontName="Helvetica",
        )

    def _make_small_value_style(self, styles: dict):
        """Slightly smaller value style for dense tables."""
        from reportlab.lib.styles import ParagraphStyle

        return ParagraphStyle(
            "SmallFieldValue",
            parent=styles["value"],
            fontSize=8,
            textColor=self.TEXT_DARK,
            leading=10,
            fontName="Helvetica",
        )

    def _labeled_cell(self, label: str, value, label_style, value_style) -> Paragraph:
        """Return a Paragraph combining a small gray label and a larger value."""
        safe_label = escape_for_pdf(label.upper())
        safe_value = escape_for_pdf(str(format_value(value)))
        combined = (
            f'<font size="7" color="#546e7a">{safe_label}</font><br/>'
            f'<font size="9">{safe_value}</font>'
        )
        return Paragraph(combined, value_style)

    def _grid_style(
        self,
        header_rows: int = 1,
        alt_rows: bool = True,
        total_rows: int = 0,
    ) -> TableStyle:
        """Return a standard TableStyle with colored header and optional alt rows."""
        cmds = [
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
        ]
        if header_rows > 0:
            cmds.append(("BACKGROUND", (0, 0), (-1, header_rows - 1), HEADER_ROW_COLOR))
            cmds.append(("FONTNAME", (0, 0), (-1, header_rows - 1), "Helvetica-Bold"))
            cmds.append(("FONTSIZE", (0, 0), (-1, header_rows - 1), 8))
        if alt_rows and total_rows > header_rows:
            for i in range(header_rows, total_rows):
                if i % 2 == 0:
                    cmds.append(("BACKGROUND", (0, i), (-1, i), ALT_ROW_COLOR))
        return TableStyle(cmds)

    # ------------------------------------------------------------------ #

    def _build_header_block(
        self, app_data: dict, driver_name: str, styles: dict, content_width: float
    ) -> list:
        """Title and company info block."""
        elements = []
        val_style = self._make_value_style(styles)

        title_style = self._make_title_style(styles)

        # Status label: green if submitted, blue if still in progress
        if app_data.get("submitted_at") is not None:
            status_text = "Application Submitted"
            status_color = HexColor("#6c79ff")
        else:
            status_text = "Application In Progress"
            status_color = HexColor("#1976D2")
        status_style = self._make_status_label_style(styles, status_color)

        # Title + status on the same line (title left, status right)
        title_para = Paragraph("Driver Employment Application", title_style)
        status_para = Paragraph(f"<i>{escape_for_pdf(status_text)}</i>", status_style)
        title_row = Table(
            [[title_para, status_para]],
            colWidths=[content_width * 0.65, content_width * 0.35],
            hAlign="LEFT",
        )
        title_row.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                    ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        elements.append(title_row)
        elements.append(Spacer(1, 0.15 * inch))

        # Company info row
        company = format_value(app_data.get("client_name"))
        company_email = format_value(app_data.get("client_email"))
        company_address = format_value(app_data.get("client_address"))
        company_phone = format_value(app_data.get("client_phone"))

        info_lines = []
        if company != "—":
            info_lines.append(f"<b>Company:</b> {escape_for_pdf(company)}")
        if company_email != "—":
            info_lines.append(f"<b>Email:</b> {escape_for_pdf(company_email)}")
        if company_address != "—":
            info_lines.append(f"<b>Address:</b> {escape_for_pdf(company_address)}")
        if company_phone != "—":
            info_lines.append(f"<b>Phone:</b> {escape_for_pdf(company_phone)}")

        if info_lines:
            for line in info_lines:
                elements.append(Paragraph(line, val_style))
        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _make_title_style(self, styles: dict):
        from reportlab.lib.styles import ParagraphStyle

        return ParagraphStyle(
            "DocTitle",
            parent=styles["title"],
            fontSize=18,
            fontName="Helvetica-Bold",
            textColor=self.TEXT_DARK,
            spaceAfter=4,
        )

    def _make_status_label_style(self, styles: dict, color: HexColor):
        """Italic colored status label placed just below the document title."""
        from reportlab.lib.styles import ParagraphStyle

        return ParagraphStyle(
            "StatusLabel",
            parent=styles["value"],
            fontSize=9,
            fontName="Helvetica-Oblique",
            textColor=color,
            leading=11,
            spaceAfter=0,
            alignment=2,  # TA_RIGHT
        )

    def _build_applicant_info(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """APPLICANT INFORMATION section."""
        elements = []
        elements.append(
            self._section_header("Applicant Information", styles, content_width)
        )

        val_style = self._make_value_style(styles)

        # Row 1: First Name | Middle Name | Last Name
        col3 = content_width / 3
        row1 = [
            [
                self._labeled_cell(
                    "First Name", app_data.get("first_name"), None, val_style
                ),
                self._labeled_cell(
                    "Middle Name", app_data.get("middle_name"), None, val_style
                ),
                self._labeled_cell(
                    "Last Name", app_data.get("last_name"), None, val_style
                ),
            ]
        ]
        t1 = Table(row1, colWidths=[col3, col3, col3], hAlign="LEFT")
        t1.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        elements.append(t1)

        # Row 2: DOB | SSN | Email
        dob_val = format_value(app_data.get("date_of_birth"))
        ssn_val = "••••••••• (on file)" if app_data.get("ssn_decrypted") else "—"
        email_val = format_value(app_data.get("email"))

        row2 = [
            [
                self._labeled_cell("Date of Birth", dob_val, None, val_style),
                self._labeled_cell("SSN", ssn_val, None, val_style),
                self._labeled_cell("Email", email_val, None, val_style),
            ]
        ]
        t2 = Table(row2, colWidths=[col3, col3, col3], hAlign="LEFT")
        t2.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        elements.append(t2)

        # Row 3: Date of Application | Date Available | Phone Number
        submitted_at = format_value(app_data.get("submitted_at"))
        date_available = format_value(app_data.get("date_available"))
        phone_val = format_value(app_data.get("phone"))

        row3 = [
            [
                self._labeled_cell(
                    "Date of Application", submitted_at, None, val_style
                ),
                self._labeled_cell("Date Available", date_available, None, val_style),
                self._labeled_cell("Phone Number", phone_val, None, val_style),
            ]
        ]
        t3 = Table(row3, colWidths=[col3, col3, col3], hAlign="LEFT")
        t3.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        elements.append(t3)

        # Row 4: Secondary Phone | Legal Right to Work in US
        secondary_phone_val = format_value(app_data.get("secondary_phone"))
        right_to_work = format_value(app_data.get("legal_right_to_work"))
        col2a = content_width * 0.5
        col2b = content_width * 0.5

        row4 = [
            [
                self._labeled_cell(
                    "Secondary Phone", secondary_phone_val, None, val_style
                ),
                self._labeled_cell(
                    "Legal Right to Work in US", right_to_work, None, val_style
                ),
            ]
        ]
        t4 = Table(row4, colWidths=[col2a, col2b], hAlign="LEFT")
        t4.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        elements.append(t4)
        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _build_residency_section(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """PREVIOUS THREE YEARS RESIDENCY section."""
        elements = []
        elements.append(
            self._section_header(
                "Previous Three Years Residency", styles, content_width
            )
        )

        small_val = self._make_small_value_style(styles)

        # Column widths: Street | City | State | Zip | # Years
        col_w = [
            content_width * 0.30,
            content_width * 0.22,
            content_width * 0.12,
            content_width * 0.13,
            content_width * 0.23,
        ]
        header_row = [
            _cell("Street", small_val, bold=True),
            _cell("City", small_val, bold=True),
            _cell("State", small_val, bold=True),
            _cell("Zip Code", small_val, bold=True),
            _cell("# Years at Address", small_val, bold=True),
        ]

        rows = [header_row]

        # Current address
        street = format_value(app_data.get("street_address"))
        city = format_value(app_data.get("city"))
        state = format_value(app_data.get("state_province"))
        zipcode = format_value(app_data.get("zip_postal"))
        # Bug 14 fix: derive years for current address from residence_3plus_years boolean
        residence_3plus = app_data.get("residence_3plus_years")
        if residence_3plus is True:
            years = "3+"
        elif residence_3plus is False:
            years = "Less than 3"
        else:
            years = "—"
        rows.append(
            [
                _cell(street, small_val),
                _cell(city, small_val),
                _cell(state, small_val),
                _cell(zipcode, small_val),
                _cell(years, small_val),
            ]
        )

        # Address history entries
        for addr in app_data.get("address_history", []):
            # Compute years from from_date/to_date if available
            addr_from = addr.get("from_date")
            addr_to = addr.get("to_date")
            if addr_from and addr_to:
                try:
                    from datetime import date as _date

                    def _parse_date(d):
                        if isinstance(d, _date):
                            return d
                        return _date.fromisoformat(str(d))

                    fd = _parse_date(addr_from)
                    td = _parse_date(addr_to)
                    delta_years = (td - fd).days / 365.25
                    addr_years = f"{delta_years:.1f} yr"
                except Exception:
                    addr_years = "—"
            else:
                addr_years = "—"
            rows.append(
                [
                    _cell(format_value(addr.get("street_address")), small_val),
                    _cell(format_value(addr.get("city")), small_val),
                    _cell(format_value(addr.get("state_province")), small_val),
                    _cell(format_value(addr.get("zip_postal")), small_val),
                    _cell(addr_years, small_val),
                ]
            )

        table = Table(rows, colWidths=col_w, hAlign="LEFT")
        table.setStyle(self._grid_style(header_rows=1, total_rows=len(rows)))
        elements.append(table)
        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _build_license_section(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """DRIVERS LICENSE INFORMATION section."""
        elements = []
        elements.append(
            self._section_header("Drivers License Information", styles, content_width)
        )

        val_style = self._make_value_style(styles)
        small_val = self._make_small_value_style(styles)

        reg_text = (
            "Federal Motor Carrier Safety Regulations 49 CFR 383.21 prohibits any "
            "person from having more than one Commercial Driver License. "
            "Check the following if applicable."
        )
        elements.append(Paragraph(escape_for_pdf(reg_text), val_style))
        elements.append(Spacer(1, 0.05 * inch))

        # Column widths: State | License # | Type/Class | Endorsements | Expiration
        col_w = [
            content_width * 0.10,
            content_width * 0.22,
            content_width * 0.15,
            content_width * 0.28,
            content_width * 0.25,
        ]
        header_row = [
            _cell("State", small_val, bold=True),
            _cell("License #", small_val, bold=True),
            _cell("Type / Class", small_val, bold=True),
            _cell("Endorsements", small_val, bold=True),
            _cell("Expiration Date", small_val, bold=True),
        ]

        # Current license
        lic_state = format_value(app_data.get("license_state"))
        lic_num = format_value(app_data.get("license_number"))
        lic_class = format_value(app_data.get("license_class"))
        lic_end = format_value(app_data.get("endorsements"))
        lic_exp = format_value(app_data.get("license_expiration"))

        current_row = [
            _cell(lic_state, small_val),
            _cell(lic_num, small_val),
            _cell(lic_class, small_val),
            _cell(lic_end, small_val),
            _cell(lic_exp, small_val),
        ]

        rows = [header_row, current_row]
        table = Table(rows, colWidths=col_w, hAlign="LEFT")
        table.setStyle(self._grid_style(header_rows=1, total_rows=len(rows)))
        elements.append(table)
        elements.append(Spacer(1, 0.1 * inch))

        # Previously held license question
        has_prev = app_data.get("has_previously_held_license")
        if has_prev is True:
            answer = "YES"
        elif has_prev is False:
            answer = "NO"
        else:
            answer = "—"

        q_text = (
            "Have you ever held any driver's license other than the one "
            f"listed above?&nbsp;&nbsp;<b>{answer}</b>"
        )
        elements.append(Paragraph(q_text, val_style))

        if has_prev is True:
            elements.append(Spacer(1, 0.05 * inch))
            prev_col_w = [
                content_width * 0.10,
                content_width * 0.20,
                content_width * 0.15,
                content_width * 0.25,
                content_width * 0.30,
            ]
            prev_header = [
                _cell("State", small_val, bold=True),
                _cell("License #", small_val, bold=True),
                _cell("Type / Class", small_val, bold=True),
                _cell("Endorsements", small_val, bold=True),
                _cell("Dates Held", small_val, bold=True),
            ]

            prev_state = format_value(app_data.get("prev_license_state"))
            prev_num = format_value(app_data.get("prev_license_number"))
            prev_class = format_value(app_data.get("prev_license_class"))
            prev_end = format_value(app_data.get("prev_license_endorsements"))
            date_from = format_value(app_data.get("prev_license_date_from"))
            date_to = format_value(app_data.get("prev_license_date_to"))
            dates_held = (
                f"{date_from} — {date_to}"
                if date_from != "—" or date_to != "—"
                else "—"
            )

            prev_row = [
                _cell(prev_state, small_val),
                _cell(prev_num, small_val),
                _cell(prev_class, small_val),
                _cell(prev_end, small_val),
                _cell(dates_held, small_val),
            ]

            prev_rows = [prev_header, prev_row]
            prev_table = Table(prev_rows, colWidths=prev_col_w, hAlign="LEFT")
            prev_table.setStyle(
                self._grid_style(header_rows=1, total_rows=len(prev_rows))
            )
            elements.append(prev_table)

        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _build_driver_experience(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """DRIVER EXPERIENCE section."""
        elements = []
        elements.append(
            self._section_header("Driver Experience", styles, content_width)
        )

        small_val = self._make_small_value_style(styles)

        col_w = [
            content_width * 0.35,
            content_width * 0.20,
            content_width * 0.20,
            content_width * 0.25,
        ]
        header_row = [
            _cell("Equipment Type", small_val, bold=True),
            _cell("Date From", small_val, bold=True),
            _cell("Date To", small_val, bold=True),
            _cell("Approx. Miles", small_val, bold=True),
        ]
        rows = [header_row]

        for exp in app_data.get("driving_experience", []):
            rows.append(
                [
                    _cell(format_value(exp.get("equipment_type")), small_val),
                    _cell(format_value(exp.get("date_from")), small_val),
                    _cell(format_value(exp.get("date_to")), small_val),
                    _cell(format_value(exp.get("approx_miles")), small_val),
                ]
            )

        if len(rows) == 1:
            rows.append(
                [
                    _cell("—", small_val),
                    _cell("—", small_val),
                    _cell("—", small_val),
                    _cell("—", small_val),
                ]
            )

        table = Table(rows, colWidths=col_w, hAlign="LEFT")
        table.setStyle(self._grid_style(header_rows=1, total_rows=len(rows)))
        elements.append(table)
        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _build_accidents_section(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """ACCIDENT RECORD FOR THE PAST 3 YEARS section."""
        elements = []
        elements.append(
            self._section_header(
                "Accident Record for the Past 3 Years", styles, content_width
            )
        )

        small_val = self._make_small_value_style(styles)

        col_w = [
            content_width * 0.15,
            content_width * 0.30,
            content_width * 0.15,
            content_width * 0.15,
            content_width * 0.25,
        ]
        header_row = [
            _cell("Date", small_val, bold=True),
            _cell("Nature of Accident", small_val, bold=True),
            _cell("# Fatalities", small_val, bold=True),
            _cell("# Injuries", small_val, bold=True),
            _cell("Chemical Spills (Yes/No)", small_val, bold=True),
        ]
        rows = [header_row]

        for acc in app_data.get("accidents", []):
            rows.append(
                [
                    _cell(format_value(acc.get("accident_date")), small_val),
                    _cell(format_value(acc.get("description")), small_val),
                    _cell(format_value(acc.get("fatalities")), small_val),
                    _cell(format_value(acc.get("injuries")), small_val),
                    _cell(format_value(acc.get("hazmat_spill")), small_val),
                ]
            )

        if len(rows) == 1:
            rows.append(
                [
                    _cell("None", small_val),
                    _cell("—", small_val),
                    _cell("—", small_val),
                    _cell("—", small_val),
                    _cell("—", small_val),
                ]
            )

        table = Table(rows, colWidths=col_w, hAlign="LEFT")
        table.setStyle(self._grid_style(header_rows=1, total_rows=len(rows)))
        elements.append(table)
        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _build_violations_section(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """TRAFFIC CONVICTIONS AND FORFEITURES FOR THE PAST 3 YEARS section."""
        elements = []
        elements.append(
            self._section_header(
                "Traffic Convictions and Forfeitures for the Past 3 Years",
                styles,
                content_width,
            )
        )

        small_val = self._make_small_value_style(styles)

        col_w = [
            content_width * 0.20,
            content_width * 0.40,
            content_width * 0.15,
            content_width * 0.25,
        ]
        header_row = [
            _cell("Date Convicted", small_val, bold=True),
            _cell("Violation", small_val, bold=True),
            _cell("State", small_val, bold=True),
            _cell("Penalty", small_val, bold=True),
        ]
        rows = [header_row]

        for viol in app_data.get("violations", []):
            rows.append(
                [
                    _cell(format_value(viol.get("violation_date")), small_val),
                    _cell(format_value(viol.get("violation_type")), small_val),
                    _cell(format_value(viol.get("state_province")), small_val),
                    _cell(format_value(viol.get("penalty")), small_val),
                ]
            )

        if len(rows) == 1:
            rows.append(
                [
                    _cell("None", small_val),
                    _cell("—", small_val),
                    _cell("—", small_val),
                    _cell("—", small_val),
                ]
            )

        table = Table(rows, colWidths=col_w, hAlign="LEFT")
        table.setStyle(self._grid_style(header_rows=1, total_rows=len(rows)))
        elements.append(table)
        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _build_required_questions(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """REQUIRED QUESTIONS section (Yes/No compliance questions)."""
        elements = []
        elements.append(
            self._section_header("Required Questions", styles, content_width)
        )

        small_val = self._make_small_value_style(styles)

        questions = [
            (
                "Have you ever been denied a license, permit, or privilege to operate "
                "a motor vehicle?",
                app_data.get("has_license_denial"),
            ),
            (
                "Has any license, permit, or privilege ever been suspended or revoked?",
                app_data.get("has_license_suspension"),
            ),
            (
                "Have you ever been convicted of a felony involving a CMV?",
                app_data.get("has_cmv_criminal_conviction"),
            ),
            (
                "Have you ever been convicted of a law violation in the last 3 years "
                "(other than parking violations)?",
                app_data.get("has_law_violation_conviction"),
            ),
            (
                "Have you ever been subject to a CMV disqualification under FMCSR?",
                app_data.get("has_cmv_disqualification"),
            ),
        ]

        col_w = [content_width * 0.85, content_width * 0.15]
        header_row = [
            _cell("Question", small_val, bold=True),
            _cell("Answer", small_val, bold=True),
        ]
        rows = [header_row]
        for question_text, answer in questions:
            rows.append(
                [
                    _cell(question_text, small_val),
                    _cell(format_value(answer), small_val),
                ]
            )

        table = Table(rows, colWidths=col_w, hAlign="LEFT")
        table.setStyle(self._grid_style(header_rows=1, total_rows=len(rows)))
        elements.append(table)
        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _build_education_section(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """EDUCATION section."""
        elements = []
        elements.append(self._section_header("Education", styles, content_width))

        small_val = self._make_small_value_style(styles)

        col_w = [
            content_width * 0.20,
            content_width * 0.25,
            content_width * 0.20,
            content_width * 0.15,
            content_width * 0.20,
        ]
        header_row = [
            _cell("Level", small_val, bold=True),
            _cell("Name and Location", small_val, bold=True),
            _cell("Course of Study", small_val, bold=True),
            _cell("Graduation Date", small_val, bold=True),
            _cell("Graduate (Yes/No)", small_val, bold=True),
        ]

        school_name = format_value(app_data.get("school_name"))
        school_city = format_value(app_data.get("school_city"))
        school_state = format_value(app_data.get("school_state"))
        if school_city != "—" and school_state != "—":
            school_loc = f"{school_name}, {school_city}, {school_state}"
        elif school_name != "—":
            school_loc = school_name
        else:
            school_loc = "—"

        grad_date = format_value(app_data.get("graduation_date"))
        major = format_value(app_data.get("school_major"))
        level = format_value(app_data.get("highest_education"))

        # Bug 6 fix: derive "Graduate (Yes/No)" from graduation_date / attended_other_school
        if app_data.get("graduation_date") is not None:
            graduated = "Yes"
        elif app_data.get("attended_other_school") is True:
            graduated = "No"
        else:
            graduated = "—"

        rows = [
            header_row,
            [
                _cell(level, small_val),
                _cell(school_loc, small_val),
                _cell(major, small_val),
                _cell(grad_date, small_val),
                _cell(graduated, small_val),
            ],
        ]

        table = Table(rows, colWidths=col_w, hAlign="LEFT")
        table.setStyle(self._grid_style(header_rows=1, total_rows=len(rows)))
        elements.append(table)
        elements.append(Spacer(1, 0.15 * inch))

        return elements

    def _build_employment_history(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """EMPLOYMENT HISTORY section (pages 3-4)."""
        elements = []
        elements.append(
            self._section_header("Employment History", styles, content_width)
        )

        val_style = self._make_value_style(styles)
        small_val = self._make_small_value_style(styles)

        reg_text = (
            "List all employment for the past 10 years. "
            "You must account for all time. "
            "Start with your most recent employer. "
            "(Per FMCSR 49 CFR 391.21)"
        )
        elements.append(Paragraph(escape_for_pdf(reg_text), val_style))

        bold_notice = (
            "A TOTAL OF 10 YEARS WORK HISTORY IS REQUIRED. "
            "ALL GAPS IN TIME MUST BE SHOWN."
        )
        from reportlab.lib.styles import ParagraphStyle

        bold_style = ParagraphStyle(
            "BoldNotice",
            parent=val_style,
            fontName="Helvetica-Bold",
            fontSize=9,
            spaceBefore=4,
            spaceAfter=6,
        )
        elements.append(Paragraph(escape_for_pdf(bold_notice), bold_style))

        employment_list = app_data.get("employment_history", [])
        unemployment_list = app_data.get("unemployment_periods", [])

        if not employment_list and not unemployment_list:
            elements.append(Paragraph("No employment history provided.", small_val))
            elements.append(Spacer(1, 0.15 * inch))
            return elements

        for idx, emp in enumerate(employment_list, 1):
            block = self._build_employment_block(
                idx, emp, small_val, content_width, "Employment"
            )
            elements.append(KeepTogether(block))

        for idx, unemp in enumerate(unemployment_list, 1):
            block = self._build_unemployment_block(idx, unemp, small_val, content_width)
            elements.append(KeepTogether(block))

        return elements

    def _build_employment_block(
        self,
        idx: int,
        emp: dict,
        small_val,
        content_width: float,
        label: str = "Employment",
    ) -> list:
        """Build a single employment history block."""
        from reportlab.lib.styles import ParagraphStyle

        block_header_style = ParagraphStyle(
            f"BlockHeader{idx}",
            parent=small_val,
            fontName="Helvetica-Bold",
            fontSize=9,
            spaceBefore=6,
            spaceAfter=2,
            backColor=HexColor("#eef0ff"),
        )
        elements = [
            Paragraph(
                f"<b>{label} #{idx}</b>",
                block_header_style,
            )
        ]

        third = content_width / 3

        # Row 1: Business Name | Phone | Email
        r1 = [
            [
                self._labeled_cell(
                    "Business Name", emp.get("employer_name"), None, small_val
                ),
                self._labeled_cell("Phone", emp.get("employer_phone"), None, small_val),
                self._labeled_cell("Email", emp.get("employer_email"), None, small_val),
            ]
        ]
        t1 = Table(r1, colWidths=[third, third, third], hAlign="LEFT")
        t1.setStyle(self._row_table_style())
        elements.append(t1)

        # Row 2: Start Date | End Date | Position
        r2 = [
            [
                self._labeled_cell(
                    "Start Date", emp.get("start_date"), None, small_val
                ),
                self._labeled_cell("End Date", emp.get("end_date"), None, small_val),
                self._labeled_cell(
                    "Position", emp.get("position_held"), None, small_val
                ),
            ]
        ]
        t2 = Table(r2, colWidths=[third, third, third], hAlign="LEFT")
        t2.setStyle(self._row_table_style())
        elements.append(t2)

        # Row 3: Address | City | State | Zip
        quarter = content_width / 4
        r3 = [
            [
                self._labeled_cell(
                    "Address", emp.get("employer_address"), None, small_val
                ),
                self._labeled_cell("City", emp.get("employer_city"), None, small_val),
                self._labeled_cell("State", emp.get("employer_state"), None, small_val),
                self._labeled_cell("Zip", emp.get("employer_zip"), None, small_val),
            ]
        ]
        t3 = Table(
            r3,
            colWidths=[quarter * 1.5, quarter * 1.0, quarter * 0.75, quarter * 0.75],
            hAlign="LEFT",
        )
        t3.setStyle(self._row_table_style())
        elements.append(t3)

        # Row 4: Reason for Leaving | Operated CMV | Subject to FMCSR
        r4_widths = [content_width * 0.40, content_width * 0.30, content_width * 0.30]
        operated_cmv = format_value(emp.get("operated_cmv"))
        fmcsr = format_value(emp.get("subject_to_fmcsr"))
        r4 = [
            [
                self._labeled_cell(
                    "Reason for Leaving",
                    emp.get("reason_for_leaving"),
                    None,
                    small_val,
                ),
                self._labeled_cell(
                    "Operated CMV? (Yes/No)", operated_cmv, None, small_val
                ),
                self._labeled_cell(
                    "Subject to FMCSR? (Yes/No)", fmcsr, None, small_val
                ),
            ]
        ]
        t4 = Table(r4, colWidths=r4_widths, hAlign="LEFT")
        t4.setStyle(self._row_table_style())
        elements.append(t4)

        # Bug 15 fix: add may_contact_employer row
        may_contact = format_value(emp.get("may_contact_employer"))
        r5_widths = [content_width * 0.40, content_width * 0.60]
        r5 = [
            [
                self._labeled_cell(
                    "May Contact? (Yes/No)", may_contact, None, small_val
                ),
                self._labeled_cell(
                    "Terminated / Discharged? (Yes/No)",
                    format_value(emp.get("terminated_discharged")),
                    None,
                    small_val,
                ),
            ]
        ]
        t5 = Table(r5, colWidths=r5_widths, hAlign="LEFT")
        t5.setStyle(self._row_table_style())
        elements.append(t5)

        elements.append(Spacer(1, 0.08 * inch))
        return elements

    def _build_unemployment_block(
        self, idx: int, unemp: dict, small_val, content_width: float
    ) -> list:
        """Build a single unemployment/gap period block."""
        from reportlab.lib.styles import ParagraphStyle

        block_header_style = ParagraphStyle(
            f"UnempHeader{idx}",
            parent=small_val,
            fontName="Helvetica-Bold",
            fontSize=9,
            spaceBefore=6,
            spaceAfter=2,
            backColor=HexColor("#fff8e1"),
        )
        elements = [Paragraph(f"<b>Gap Period #{idx}</b>", block_header_style)]

        third = content_width / 3
        r1 = [
            [
                self._labeled_cell(
                    "Start Date", unemp.get("from_date"), None, small_val
                ),
                self._labeled_cell("End Date", unemp.get("to_date"), None, small_val),
                self._labeled_cell(
                    "Reason / Description",
                    unemp.get("reason") or unemp.get("description"),
                    None,
                    small_val,
                ),
            ]
        ]
        t1 = Table(r1, colWidths=[third, third, third], hAlign="LEFT")
        t1.setStyle(self._row_table_style())
        elements.append(t1)
        elements.append(Spacer(1, 0.08 * inch))
        return elements

    def _row_table_style(self) -> TableStyle:
        """Compact table style for multi-column field rows inside employment blocks."""
        return TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )

    def _build_signature_block(
        self, app_data: dict, styles: dict, content_width: float
    ) -> list:
        """TO BE READ AND SIGNED BY APPLICANT section."""
        elements = []
        elements.append(
            self._section_header(
                "To Be Read and Signed by Applicant", styles, content_width
            )
        )

        val_style = self._make_value_style(styles)
        small_val = self._make_small_value_style(styles)

        # Bug 17 fix: updated certification text to include 49 CFR 391.23 language
        certification_paragraphs = [
            (
                "This certifies that this application was completed by me, and that all "
                "entries on it and information in it are true and complete to the best of "
                "my knowledge."
            ),
            (
                "I authorize you to make such investigations and inquiries of my personal, "
                "employment, financial or medical history and other related matters as may "
                "be necessary in arriving at an employment decision. (Generally, inquiries "
                "regarding medical history will be made only if and after a conditional "
                "offer of employment has been extended.) I hereby release employers, "
                "schools, health care providers and other persons from all liability in "
                "responding to inquiries and releasing information in connection with my "
                "application."
            ),
            (
                "I understand that the information I provide regarding my current and/or "
                "prior employers may be used, and those employer(s) will be contacted for "
                "the purpose of investigating my safety performance history as required by "
                "49 CFR 391.23. I understand that I have the right to:"
            ),
            (
                "- Review information provided by current/previous employers;\n"
                "- Have errors in the information corrected by previous employers, and for "
                "those previous employers to resend the corrected information to the "
                "prospective employer; and\n"
                "- Have a rebuttal statement attached to the alleged erroneous information, "
                "if the previous employer(s) and I cannot agree on the accuracy of the "
                "information."
            ),
            (
                "In the event of employment, I understand that false or misleading "
                "information given in my application or interview(s) may result in "
                "discharge. I understand, also, that I am required to abide by all rules "
                "and regulations of the Company."
            ),
            (
                "Note: A motor carrier may require an applicant to provide more information "
                "than that required by the Federal Motor Carrier Safety Regulations."
            ),
        ]
        for para_text in certification_paragraphs:
            elements.append(Paragraph(escape_for_pdf(para_text), val_style))
            elements.append(Spacer(1, 0.06 * inch))
        elements.append(Spacer(1, 0.2 * inch))

        # Signature image and printed name side by side
        signature_name = format_value(app_data.get("signature_name"))
        submitted_at = format_value(app_data.get("submitted_at"))
        submission_ip = format_value(app_data.get("submission_ip"))
        signature_data = app_data.get("signature_data")

        sig_col_left = content_width * 0.60
        sig_col_right = content_width * 0.40

        # Build left signature cell content
        left_cell_content = []

        if signature_data:
            try:
                b64_str = signature_data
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
                left_cell_content.append(img)
            except Exception:
                left_cell_content.append(
                    Paragraph("(Signature not available)", small_val)
                )
        else:
            # Blank signature line
            left_cell_content.append(Spacer(1, 0.5 * inch))

        left_cell_content.append(
            Paragraph(
                '<font size="7" color="#546e7a">APPLICANT SIGNATURE</font>',
                val_style,
            )
        )

        right_cell_content = [
            Paragraph(
                f'<font size="7" color="#546e7a">DATE</font><br/>'
                f'<font size="9">{escape_for_pdf(submitted_at)}</font>',
                val_style,
            ),
            Spacer(1, 0.15 * inch),
            Paragraph(
                f'<font size="7" color="#546e7a">PRINT NAME</font><br/>'
                f'<font size="9">{escape_for_pdf(signature_name)}</font>',
                val_style,
            ),
            Spacer(1, 0.15 * inch),
            Paragraph(
                f'<font size="7" color="#546e7a">IP ADDRESS</font><br/>'
                f'<font size="9">{escape_for_pdf(submission_ip)}</font>',
                val_style,
            ),
        ]

        sig_table_data = [[left_cell_content, right_cell_content]]
        sig_table = Table(
            sig_table_data,
            colWidths=[sig_col_left, sig_col_right],
            hAlign="LEFT",
        )
        sig_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), 0.5, GRID_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        elements.append(sig_table)

        return elements
