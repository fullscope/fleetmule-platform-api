"""Mixin for generating individual consent PDFs matching reference DOT forms."""

import base64
from io import BytesIO

from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, Spacer

from .base import PDFBase
from .utils import build_two_col_table, format_value


class ConsentPDFMixin(PDFBase):
    """Mixin for individual consent PDF generation."""

    def _get_consent_styles(self) -> dict:
        """Return consent-specific paragraph styles extending base styles."""
        styles = self._get_styles()

        styles["consent_title"] = ParagraphStyle(
            "ConsentTitle",
            fontSize=14,
            textColor=self.TEXT_DARK,
            spaceAfter=10,
            spaceBefore=4,
            fontName="Helvetica-Bold",
        )

        styles["body"] = ParagraphStyle(
            "Body",
            fontSize=10,
            fontName="Helvetica",
            textColor=self.TEXT_DARK,
            leading=14,
            spaceAfter=8,
        )

        styles["body_bold"] = ParagraphStyle(
            "BodyBold",
            fontSize=10,
            fontName="Helvetica-Bold",
            textColor=self.TEXT_DARK,
            leading=14,
            spaceAfter=8,
        )

        return styles

    def _render_signature_data(
        self, story: list, signature_data: str | None, styles: dict
    ) -> None:
        """Render a base64 signature image into the story, with graceful fallback."""
        if signature_data is None:
            return

        try:
            b64_str = signature_data
            # Handle data URI format (e.g., "data:image/png;base64,...")
            if "," in b64_str:
                b64_str = b64_str.split(",")[1]

            img_data = base64.b64decode(b64_str)
            img_buffer = BytesIO(img_data)
            img = Image(img_buffer)

            # Scale image keeping aspect ratio (~2 inches wide)
            img.drawWidth = 2 * inch
            if img.imageWidth:
                img.drawHeight = img.drawWidth * (img.imageHeight / img.imageWidth)
            else:
                img.drawHeight = inch

            story.append(Spacer(1, 0.1 * inch))
            story.append(img)
        except Exception as e:
            story.append(
                Paragraph(
                    f"(Signature Image Failed to Load: {str(e)})",
                    styles["muted"],
                )
            )

    def _build_consent_story_fcra(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        ssn: str | None,
        styles: dict,
    ) -> list:
        """Build the FCRA consent story elements."""
        story = []

        story.append(
            Paragraph(
                "Fair Credit Reporting Act Disclosure Statement",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        legal_text = (
            "In accordance with the provisions of Section 604 (b)(2)(A) of the Fair "
            "Credit Reporting Act, Public Law 91-508, as amended by the Consumer Credit "
            "Reporting Act of 1996 (Title II, Subtitle D, Chapter I, of Public Law "
            "104-208), you are being informed that reports verifying your previous "
            "employment, previous drug and alcohol test results, and your driving record "
            "may be obtained on you for employment purposes. Your employer may obtain "
            "this information from Equifax, TransUnion, Experian or other vendors of "
            "information services."
        )
        story.append(Paragraph(legal_text, styles["body"]))
        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Print Name", format_value(signature_name)),
            ("Date", format_value(signed_date)),
        ]
        if ssn:
            masked_ssn = "***-**-" + ssn[-4:] if len(ssn) >= 4 else "***-**-****"
            sig_data.append(("Social Security #", masked_ssn))

        story.append(build_two_col_table(sig_data, styles, [1.5 * inch, 4.0 * inch]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Applicant Signature:</b>", styles["muted"]))
        self._render_signature_data(story, signature_data, styles)

        return story

    def _build_consent_story_psp(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        company_name: str | None,
        styles: dict,
    ) -> list:
        """Build the PSP consent story elements."""
        story = []

        story.append(
            Paragraph(
                "Important Disclosure Regarding Background Reports from The PSP Online Service",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        story.append(Paragraph("DISCLOSURE", styles["body_bold"]))

        disclosure_text = (
            "In connection with your application for employment with us, we may obtain "
            "information about you from the Federal Motor Carrier Safety Administration "
            "(FMCSA) Pre-Employment Screening Program (PSP) as part of our safety "
            "program. Your PSP report may contain information about your roadside "
            "inspection history and crash history from the FMCSA Motor Carrier "
            "Management Information System (MCMIS) database."
        )
        story.append(Paragraph(disclosure_text, styles["body"]))

        adverse_text = (
            "Please be aware that our use of this information is governed by the Fair "
            "Credit Reporting Act (FCRA), 15 U.S.C. 1681 et seq., and other applicable "
            "Federal law. If we take any adverse action based on information in your PSP "
            "report, we are required to notify you of that adverse action, provide the "
            "name, address, and telephone number of the entity that provided the "
            "information, and notify you of your right to obtain a free copy of the "
            "report from the entity and to dispute the accuracy or completeness of "
            "any information in the report with the entity."
        )
        story.append(Paragraph(adverse_text, styles["body"]))

        dataqs_text = (
            "If you believe information in your PSP report is inaccurate, you may "
            "request a review through FMCSA's DataQs system at https://dataqs.fmcsa.dot.gov. "
            "The DataQs system allows you to file challenges to Federal and State data "
            "in FMCSA safety databases, and to track the status of such challenges."
        )
        story.append(Paragraph(dataqs_text, styles["body"]))

        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph("AUTHORIZATION", styles["body_bold"]))

        company_display = company_name if company_name else "this company"
        auth_text = (
            f"I authorize {company_display} to access the FMCSA Pre-Employment "
            "Screening Program (PSP) system to obtain information about my "
            "roadside inspection history and crash history as part of the "
            "pre-employment screening process. I understand that I have the right "
            "to obtain a copy of the PSP report from FMCSA and to dispute the "
            "accuracy or completeness of any information in the report."
        )
        story.append(Paragraph(auth_text, styles["body"]))
        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Print Name", format_value(signature_name)),
            ("Date", format_value(signed_date)),
        ]
        story.append(build_two_col_table(sig_data, styles, [1.5 * inch, 4.0 * inch]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Signature:</b>", styles["muted"]))
        self._render_signature_data(story, signature_data, styles)

        return story

    def _build_consent_story_clearinghouse(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        license_number: str | None,
        license_state: str | None,
        styles: dict,
    ) -> list:
        """Build the Clearinghouse consent story elements."""
        story = []

        story.append(
            Paragraph(
                "Consent for Queries of the FMCSA Drug and Alcohol Clearinghouse",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        driver_display = driver_name if driver_name else "the undersigned"
        legal_text = (
            f"I, {driver_display}, hereby provide consent to conduct a limited query "
            "of the FMCSA Commercial Driver's License Drug and Alcohol Clearinghouse "
            "(Clearinghouse) to determine whether drug or alcohol violation information "
            "about me exists in the Clearinghouse. This consent applies to any and all "
            "Drug and Alcohol Clearinghouse queries that may be conducted throughout the "
            "duration of my employment relationship with this motor carrier. "
            "I understand that if the limited query conducted indicates that drug or "
            "alcohol violation information about me exists in the Clearinghouse, the "
            "FMCSA will not disclose that information to this company without first "
            "obtaining additional specific consent from me. I further understand that "
            "if I refuse to provide consent for this motor carrier to conduct a limited "
            "query of the Clearinghouse, then the company must prohibit me from "
            "performing safety-sensitive functions, including driving a commercial motor "
            "vehicle, as required by the FMCSA's drug and alcohol program regulations."
        )
        story.append(Paragraph(legal_text, styles["body"]))
        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Date", format_value(signed_date)),
        ]
        if license_number:
            sig_data.append(("Driving License #", format_value(license_number)))
        if license_state:
            sig_data.append(("State", format_value(license_state)))

        story.append(build_two_col_table(sig_data, styles, [1.5 * inch, 4.0 * inch]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Applicant Signature:</b>", styles["muted"]))
        self._render_signature_data(story, signature_data, styles)

        return story

    def _build_consent_story_drug_alcohol(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        ssn: str | None,
        styles: dict,
    ) -> list:
        """Build the Drug and Alcohol consent story elements."""
        story = []

        story.append(
            Paragraph(
                "Alcohol and Controlled Substance Consent and Release",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        intro_text = (
            "In compliance with the Department of Transportation (DOT) regulations "
            "49 CFR Part 382, I hereby consent to and authorize testing for alcohol "
            "and controlled substances. I understand that I may be subject to the "
            "following types of testing:"
        )
        story.append(Paragraph(intro_text, styles["body"]))

        testing_types = [
            (
                "Pre-Employment",
                "Testing required prior to performing safety-sensitive functions.",
            ),
            ("Random", "Unannounced testing selected on a random basis."),
            (
                "Reasonable Suspicion",
                "Testing based on specific, contemporaneous, articulable observations.",
            ),
            (
                "Post Accident",
                "Testing following accidents involving a commercial motor vehicle.",
            ),
            ("Follow Up", "Testing following a return to duty after a violation."),
            (
                "Return-to-Duty",
                "Testing required before returning to safety-sensitive functions after a violation.",
            ),
        ]

        for test_type, description in testing_types:
            story.append(
                Paragraph(
                    f"<b>{test_type}:</b> {description}",
                    styles["body"],
                )
            )

        story.append(Spacer(1, 0.1 * inch))

        certification_text = (
            "I certify that I have read and understand the above, and I voluntarily "
            "consent to participate in the drug and alcohol testing program. I authorize "
            "the release of drug and alcohol test results to the employer and any "
            "applicable regulatory authority. I understand that refusal to submit to "
            "required testing constitutes a violation of DOT regulations and may result "
            "in removal from safety-sensitive duties and other consequences as required "
            "by applicable law."
        )
        story.append(Paragraph(certification_text, styles["body"]))
        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Print Name", format_value(signature_name)),
            ("Date", format_value(signed_date)),
        ]
        if ssn:
            masked_ssn = "***-**-" + ssn[-4:] if len(ssn) >= 4 else "***-**-****"
            sig_data.append(("Social Security Number", masked_ssn))

        story.append(build_two_col_table(sig_data, styles, [1.5 * inch, 4.0 * inch]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Applicant Signature:</b>", styles["muted"]))
        self._render_signature_data(story, signature_data, styles)

        return story

    def _build_page_hook(self):
        """Return a combined header+footer page hook function."""

        def page_hook(canvas, doc):
            self._draw_universal_header(canvas, doc)
            self._draw_universal_footer(canvas, doc)

        return page_hook

    def generate_fcra_consent_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        ssn: str | None = None,
    ) -> bytes:
        """
        Generate a standalone FCRA Disclosure Statement PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block
            ssn: Optional Social Security Number (masked in output)

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Fair Credit Reporting Act Disclosure Statement",
            author=self.BRAND_NAME,
            subject="FCRA Consent",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_fcra(
            driver_name, signature_name, signature_data, signed_date, ssn, styles
        )

        doc.build(
            story,
            onFirstPage=self._build_page_hook(),
            onLaterPages=self._build_page_hook(),
        )

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    def generate_psp_consent_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        company_name: str | None = None,
    ) -> bytes:
        """
        Generate a standalone PSP Online Service disclosure and authorization PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block
            company_name: Optional company/carrier name for authorization text

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Important Disclosure Regarding Background Reports from The PSP Online Service",
            author=self.BRAND_NAME,
            subject="PSP Consent",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_psp(
            driver_name,
            signature_name,
            signature_data,
            signed_date,
            company_name,
            styles,
        )

        doc.build(
            story,
            onFirstPage=self._build_page_hook(),
            onLaterPages=self._build_page_hook(),
        )

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    def generate_clearinghouse_consent_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        license_number: str | None = None,
        license_state: str | None = None,
    ) -> bytes:
        """
        Generate a standalone FMCSA Drug and Alcohol Clearinghouse consent PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block
            license_number: Optional CDL license number
            license_state: Optional CDL issuing state

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Consent for Queries of the FMCSA Drug and Alcohol Clearinghouse",
            author=self.BRAND_NAME,
            subject="Clearinghouse Consent",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_clearinghouse(
            driver_name,
            signature_name,
            signature_data,
            signed_date,
            license_number,
            license_state,
            styles,
        )

        doc.build(
            story,
            onFirstPage=self._build_page_hook(),
            onLaterPages=self._build_page_hook(),
        )

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    def generate_drug_alcohol_consent_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        ssn: str | None = None,
    ) -> bytes:
        """
        Generate a standalone Alcohol and Controlled Substance Consent PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block
            ssn: Optional Social Security Number (masked in output)

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Alcohol and Controlled Substance Consent and Release",
            author=self.BRAND_NAME,
            subject="Drug and Alcohol Consent",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_drug_alcohol(
            driver_name, signature_name, signature_data, signed_date, ssn, styles
        )

        doc.build(
            story,
            onFirstPage=self._build_page_hook(),
            onLaterPages=self._build_page_hook(),
        )

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    def generate_all_consents_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        ssn: str | None = None,
        license_number: str | None = None,
        license_state: str | None = None,
        company_name: str | None = None,
    ) -> bytes:
        """
        Generate a combined PDF with all 4 consent forms, each starting on a new page.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature blocks
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature blocks
            ssn: Optional Social Security Number (masked in output)
            license_number: Optional CDL license number for Clearinghouse consent
            license_state: Optional CDL issuing state for Clearinghouse consent
            company_name: Optional company/carrier name for PSP authorization text

        Returns:
            PDF as bytes with all 4 consents separated by page breaks
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title=f"Consent Forms — {driver_name}",
            author=self.BRAND_NAME,
            subject="Driver Consent Forms",
        )

        styles = self._get_consent_styles()
        story = []

        # 1. FCRA Consent
        story.extend(
            self._build_consent_story_fcra(
                driver_name, signature_name, signature_data, signed_date, ssn, styles
            )
        )

        # 2. PSP Consent
        story.append(PageBreak())
        story.extend(
            self._build_consent_story_psp(
                driver_name,
                signature_name,
                signature_data,
                signed_date,
                company_name,
                styles,
            )
        )

        # 3. Clearinghouse Consent
        story.append(PageBreak())
        story.extend(
            self._build_consent_story_clearinghouse(
                driver_name,
                signature_name,
                signature_data,
                signed_date,
                license_number,
                license_state,
                styles,
            )
        )

        # 4. Drug and Alcohol Consent
        story.append(PageBreak())
        story.extend(
            self._build_consent_story_drug_alcohol(
                driver_name, signature_name, signature_data, signed_date, ssn, styles
            )
        )

        doc.build(
            story,
            onFirstPage=self._build_page_hook(),
            onLaterPages=self._build_page_hook(),
        )

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes
