"""Mixin for generating application PDFs."""

from io import BytesIO

from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, Spacer

from .base import PDFBase
from .utils import build_list_item_table, build_two_col_table, format_field_label, format_value


class ApplicationPDFMixin(PDFBase):
    """Mixin for application PDF generation."""

    # Define sections in order
    SECTIONS = [
        (
            "Personal Information",
            [
                "first_name",
                "last_name",
                "middle_name",
                "date_of_birth",
                "email",
                "phone",
                "preferred_language",
            ],
        ),
        (
            "Current Address",
            [
                "street_address",
                "city",
                "state_province",
                "zip_postal",
                "country",
            ],
        ),
        (
            "Driver's License",
            [
                "license_number",
                "license_state",
                "license_class",
                "license_expiration_date",
            ],
        ),
        (
            "Medical Certification",
            [
                "dot_medical_expiration",
                "medical_examiner_name",
            ],
        ),
        (
            "FMCSR Compliance",
            [
                "has_cmv_disqualification",
                "has_license_suspension",
            ],
        ),
        (
            "Legal / Background",
            [
                "has_felony",
                "has_misdemeanor",
            ],
        ),
        (
            "Military Service",
            [
                "was_in_military",
                "military_branch",
            ],
        ),
        (
            "Education",
            [
                "highest_education",
                "school_name",
            ],
        ),
        (
            "Driving School",
            [
                "attended_driving_school",
                "driving_school_name",
            ],
        ),
        (
            "Previous Orientation",
            [
                "had_previous_orientation",
            ],
        ),
        (
            "Consents",
            [
                "fcra_consent",
                "psp_consent",
                "drug_alcohol_consent",
            ],
        ),
    ]

    LIST_SECTIONS = [
        ("employment_history", "Employment History"),
        ("address_history", "Address History"),
        ("violations", "Traffic Violations"),
        ("accidents", "Accidents"),
        ("unemployment_periods", "Unemployment Periods"),
    ]

    SKIP_KEYS = {
        "id",
        "driver_id",
        "created_at",
        "updated_at",
        "messages_history",
        "pydantic_ai_messages_json",
        "ssn_encrypted",
        "ssn_decrypted",
    }

    def generate_application_pdf(self, app_data: dict, driver_name: str) -> bytes:
        """
        Generate a formatted application PDF.

        Args:
            app_data: Dictionary containing application data
            driver_name: Driver's full name for the PDF title

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()

        # Build document with metadata
        doc = self._build_doc(
            buffer,
            title=f"Driver Application — {driver_name}",
            author=self.BRAND_NAME,
            subject="Candidate Record",
        )

        styles = self._get_styles()
        Story = []

        # Title
        Story.append(Paragraph("DRIVER APPLICATION", styles["title"]))
        Story.append(Spacer(1, 0.15 * inch))

        # Client name
        if "client_name" in app_data:
            Story.append(
                Paragraph(
                    f"<b>Company:</b> {format_value(app_data['client_name'])}",
                    styles["value"],
                )
            )

        # Candidate full name
        full_name = driver_name
        Story.append(
            Paragraph(f"<b>Full Name:</b> {format_value(full_name)}", styles["value"])
        )

        # Email address
        if "email" in app_data:
            Story.append(
                Paragraph(
                    f"<b>Email:</b> {format_value(app_data['email'])}", styles["value"]
                )
            )

        # Phone number
        if "phone" in app_data:
            Story.append(
                Paragraph(
                    f"<b>Phone:</b> {format_value(app_data['phone'])}", styles["value"]
                )
            )

        # Application last updated
        if "updated_at" in app_data:
            Story.append(
                Paragraph(
                    f"<b>Last Updated:</b> {format_value(app_data['updated_at'])}",
                    styles["value"],
                )
            )

        Story.append(Spacer(1, 0.25 * inch))

        # Render named sections
        for section_title, field_keys in self.SECTIONS:
            # Collect data for this section
            section_data = []

            # Special handling for SSN at the start of Personal Information
            if section_title == "Personal Information" and "ssn_decrypted" in app_data:
                section_data.append((format_field_label("ssn"), "••••••••• (on file)"))

            # Add regular fields
            for key in field_keys:
                if key in app_data and key not in self.SKIP_KEYS:
                    label = format_field_label(key)
                    value = format_value(app_data[key])
                    section_data.append((label, value))

            # Only render section if it has data
            if section_data:
                Story.append(Paragraph(section_title, styles["section_header"]))
                table = build_two_col_table(
                    section_data,
                    styles,
                    [1.5 * inch, 4.0 * inch],
                )
                Story.append(table)
                Story.append(Spacer(1, 0.2 * inch))

        # Render list sections
        for field_key, section_title in self.LIST_SECTIONS:
            items = app_data.get(field_key, [])
            if items:
                Story.append(Paragraph(section_title, styles["section_header"]))
                for item_num, item in enumerate(items, 1):
                    item_data = []
                    for k, v in item.items():
                        if k not in self.SKIP_KEYS and not k.endswith("_id"):
                            label = format_field_label(k)
                            value = format_value(v)
                            item_data.append((label, value))

                    if item_data:
                        # Add numbered item header
                        Story.append(Paragraph(f"<b>Item {item_num}</b>", styles["value"]))
                        table = build_list_item_table(
                            item_data,
                            styles,
                            [1.5 * inch, 4.0 * inch],
                        )
                        Story.append(table)
                        Story.append(Spacer(1, 0.15 * inch))

                Story.append(Spacer(1, 0.2 * inch))

        # Signature block
        Story.append(Spacer(1, 0.3 * inch))
        signature_name = format_value(app_data.get("signature_name"))
        submitted_at = format_value(app_data.get("submitted_at"))
        submission_ip = format_value(app_data.get("submission_ip"))

        Story.append(
            Paragraph(f"Electronically signed by: {signature_name}", styles["muted"])
        )
        Story.append(Paragraph(f"Date: {submitted_at}", styles["muted"]))
        Story.append(Paragraph(f"IP Address: {submission_ip}", styles["muted"]))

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
