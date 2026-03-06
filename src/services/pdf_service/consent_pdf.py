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

        company_display = company_name if company_name else "the company"

        disclosure_text = (
            f"In connection with your application for employment with {company_display} "
            f'("Prospective Employer"), Prospective Employer, its employees, agents or '
            f"contractors may obtain one or more reports regarding your driving, and "
            f"safety inspection history from the Federal Motor Carrier Safety "
            f"Administration (FMCSA)."
        )
        story.append(Paragraph(disclosure_text, styles["body"]))

        adverse_text_in_person = (
            "When the application for employment is submitted in person, if the "
            "Prospective Employer uses any information it obtains from FMCSA in a "
            "decision to not hire you or to make any other adverse employment decision "
            "regarding you, the Prospective Employer will provide you with a copy of "
            "the report upon which its decision was based and a written summary of your "
            "rights under the Fair Credit Reporting Act before taking any final adverse "
            "action. If any final adverse action is taken against you based upon your "
            "driving history or safety report, the Prospective Employer will notify you "
            "that the action has been taken and that the action was based in part or in "
            "whole on this report."
        )
        story.append(Paragraph(adverse_text_in_person, styles["body"]))

        adverse_text_remote = (
            "When the application for employment is submitted by mail, telephone, "
            "computer, or other similar means, if the Prospective Employer uses any "
            "information it obtains from FMCSA in a decision to not hire you or to make "
            "any other adverse employment decision regarding you, the Prospective "
            "Employer must provide you within three business days of taking adverse "
            "action oral, written or electronic notification: that adverse action has "
            "been taken based in whole or in part on information obtained from FMCSA; "
            "the name, address, and the toll free telephone number of FMCSA; that the "
            "FMCSA did not make the decision to take the adverse action and is unable "
            "to provide you the specific reasons why the adverse action was taken; and "
            "that you may, upon providing proper identification, request a free copy of "
            "the report and may dispute with the FMCSA the accuracy or completeness of "
            "any information or report. If you request a copy of a driver record from "
            "the Prospective Employer who procured the report, then, within 3 business "
            "days of receiving your request, together with proper identification, the "
            "Prospective Employer must send or provide to you a copy of your report and "
            "a summary of your rights under the Fair Credit Reporting Act."
        )
        story.append(Paragraph(adverse_text_remote, styles["body"]))

        dataqs_text = (
            "Neither the Prospective Employer nor the FMCSA contractor supplying the "
            "crash and safety information has the capability to correct any safety data "
            "that appears to be incorrect. You may challenge the accuracy of the data "
            "by submitting a request to https://dataqs.fmcsa.dot.gov. If you challenge "
            "crash or inspection information reported by a State, FMCSA cannot change "
            "or correct this data. Your request will be forwarded by the DataQs system "
            "to the appropriate State for adjudication."
        )
        story.append(Paragraph(dataqs_text, styles["body"]))

        psp_report_text = (
            "Any crash or inspection in which you were involved will display on your "
            "PSP report. Since the PSP report does not report, or assign, or imply "
            "fault, it will include all Commercial Motor Vehicle (CMV) crashes where "
            "you were a driver or co-driver and where those crashes were reported to "
            "FMCSA, regardless of fault. Similarly, all inspections, with or without "
            "violations, appear on the PSP report. State citations associated with "
            "Federal Motor Carrier Safety Regulations (FMCSR) violations that have "
            "been adjudicated by a court of law will also appear, and remain, on a "
            "PSP report."
        )
        story.append(Paragraph(psp_report_text, styles["body"]))

        cannot_obtain_text = (
            "The Prospective Employer cannot obtain background reports from FMCSA "
            "without your authorization."
        )
        story.append(Paragraph(cannot_obtain_text, styles["body"]))

        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph("AUTHORIZATION", styles["body_bold"]))

        auth_header_text = (
            "IF YOU AGREE THAT THE PROSPECTIVE EMPLOYER MAY OBTAIN SUCH BACKGROUND "
            "REPORTS, PLEASE READ THE FOLLOWING AND SIGN BELOW:"
        )
        story.append(Paragraph(auth_header_text, styles["body_bold"]))

        auth_text_1 = (
            f"I authorize {company_display} "
            f'("Prospective Employer") to access the FMCSA Pre-Employment Screening '
            f"Program (PSP) system to seek information regarding my commercial driving "
            f"safety record and information regarding my safety inspection history. I "
            f"understand that I am authorizing the release of safety performance "
            f"information including crash data from the previous five (5) years and "
            f"inspection history from the previous three (3) years. I understand and "
            f"acknowledge that this release of information may assist the Prospective "
            f"Employer to make a determination regarding my suitability as an employee."
        )
        story.append(Paragraph(auth_text_1, styles["body"]))

        auth_text_2 = (
            "I further understand that neither the Prospective Employer nor the FMCSA "
            "contractor supplying the crash and safety information has the capability "
            "to correct any safety data that appears to be incorrect. I understand I "
            "may challenge the accuracy of the data by submitting a request to "
            "https://dataqs.fmcsa.dot.gov. If I challenge crash or inspection "
            "information reported by a State, FMCSA cannot change or correct this "
            "data. I understand my request will be forwarded by the DataQs system to "
            "the appropriate State for adjudication."
        )
        story.append(Paragraph(auth_text_2, styles["body"]))

        auth_text_3 = (
            "I understand that any crash or inspection in which I was involved will "
            "display on my PSP report. Since the PSP report does not report, or "
            "assign, or imply fault, I acknowledge it will include all CMV crashes "
            "where I was a driver or co-driver and where those crashes were reported "
            "to FMCSA, regardless of fault. Similarly, I understand all inspections, "
            "with or without violations, will appear on my PSP report, and State "
            "citations associated with FMCSR violations that have been adjudicated by "
            "a court of law will also appear, and remain, on my PSP report."
        )
        story.append(Paragraph(auth_text_3, styles["body"]))

        auth_text_4 = (
            "I have read the above Disclosure Regarding Background Reports provided "
            "to me by Prospective Employer and I understand that if I sign this "
            "Disclosure and Authorization, Prospective Employer may obtain a report "
            "of my crash and inspection history. I hereby authorize Prospective "
            "Employer and its employees, authorized agents, and/or affiliates to "
            "obtain the information authorized above."
        )
        story.append(Paragraph(auth_text_4, styles["body"]))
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

        para1 = (
            f"I, {driver_display}, hereby provide consent to conduct a limited query "
            "of the FMCSA Commercial Driver's License Drug and Alcohol Clearinghouse "
            "(Clearinghouse) to determine whether drug or alcohol violation information "
            "about me exists in the Clearinghouse."
        )
        story.append(Paragraph(para1, styles["body"]))

        para2 = (
            "This consent applies to any and all Drug and Alcohol Clearinghouse queries "
            "that may be conducted throughout the duration of my employment relationship "
            "with this motor carrier."
        )
        story.append(Paragraph(para2, styles["body"]))

        para3 = (
            "I understand that if the limited query conducted by this motor carrier "
            "indicates that drug or alcohol violation information about me exists in "
            "the Clearinghouse, the FMCSA will not disclose that information to this "
            "company without first obtaining additional specific consent from me."
        )
        story.append(Paragraph(para3, styles["body"]))

        para4 = (
            "I further understand that if I refuse to provide consent for this motor "
            "carrier to conduct a limited query of the Clearinghouse, then the company "
            "must prohibit me from performing safety-sensitive functions, including "
            "driving a commercial motor vehicle, as required by the FMCSA's drug and "
            "alcohol program regulations."
        )
        story.append(Paragraph(para4, styles["body"]))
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
        drug_alcohol_answers: dict | None = None,
    ) -> list:
        """Build the Drug and Alcohol consent story elements."""
        from reportlab.lib.colors import HexColor
        from reportlab.platypus import Table, TableStyle

        story = []

        story.append(
            Paragraph(
                "Alcohol and Controlled Substance Consent and Release",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        # Applicant questions section
        story.append(Paragraph("<b>Applicant Questions</b>", styles["body_bold"]))

        answers = drug_alcohol_answers or {}
        questions = [
            (
                "1. Have you ever refused to be tested for drugs or alcohol?",
                answers.get("refused_test"),
            ),
            (
                "2. Have you ever tested positive for drugs or alcohol?",
                answers.get("tested_positive"),
            ),
            (
                "3. Have you ever tested positive for any pre-employment drug or alcohol "
                "test for a job which you applied for but did not obtain?",
                answers.get("positive_preemployment"),
            ),
        ]

        q_table_data = []
        for question_text, answer_val in questions:
            if answer_val is None:
                answer_display = "Yes ___ / No ___"
            elif answer_val:
                answer_display = "Yes"
            else:
                answer_display = "No"
            q_table_data.append(
                [
                    Paragraph(question_text, styles["body"]),
                    Paragraph(answer_display, styles["body"]),
                ]
            )

        q_table = Table(
            q_table_data,
            colWidths=[4.5 * inch, 1.5 * inch],
            hAlign="LEFT",
        )
        q_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    (
                        "ROWBACKGROUNDS",
                        (0, 0),
                        (-1, -1),
                        [HexColor("#ffffff"), HexColor("#f3f4f6")],
                    ),
                    ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#d1d5db")),
                ]
            )
        )
        story.append(q_table)
        story.append(Spacer(1, 0.05 * inch))
        story.append(
            Paragraph(
                "<i>If 'Yes' to any of the above questions, applicant must attach a "
                "statement of explanation and provide proof of Return to Duty Process.</i>",
                styles["body"],
            )
        )
        story.append(Spacer(1, 0.15 * inch))

        # Main consent body — exact reference PDF language
        story.append(
            Paragraph(
                "I understand that, as required by the Federal Motor Carrier Safety "
                "Regulations or company policy, all drivers must submit to alcohol and "
                "controlled substance testing as a condition of employment. I also "
                "understand that any offer of employment will be contingent upon the "
                "results of an alcohol and controlled substance test.",
                styles["body"],
            )
        )

        story.append(
            Paragraph(
                "Applicants for positions that require driving a commercial motor vehicle "
                "(CMV) requiring a CDL at any time will be required to undergo controlled "
                "substances and at our discretion, alcohol testing prior to employment and "
                "will be subject to further testing throughout their period of employment.",
                styles["body"],
            )
        )

        story.append(
            Paragraph(
                "The company's policy is that if a person has ever been in violation of "
                "the rules in part 40 (DOT) or 382 (FMCSA) they will NOT be considered "
                "eligible for any job which includes operation of a CMV (Greater than "
                "10,000 GVWR) unless they have completed the return to duty process.",
                styles["body"],
            )
        )

        story.append(
            Paragraph(
                "CDL drivers will be subject to random and reasonable suspicion drug "
                "testing each day they report for work.",
                styles["body"],
            )
        )

        story.append(
            Paragraph(
                "Therefore, I agree to submit to the following alcohol and controlled "
                "substance tests in accordance and as defined by the Federal Motor Carrier "
                "Safety Regulation and this company's policies:",
                styles["body"],
            )
        )

        testing_types = [
            "Pre-Employment, to determine employment eligibility",
            "Random",
            "Reasonable Suspicion",
            "Post Accident",
            "Follow Up (see company policy)",
            "Return-to-duty (see company policy)",
        ]
        for item in testing_types:
            story.append(Paragraph(f"&#8226; {item}", styles["body"]))

        story.append(Spacer(1, 0.05 * inch))

        story.append(
            Paragraph(
                "I certify that I have read, understand, and agree to abide by the "
                "condition of this consent and release form.",
                styles["body"],
            )
        )

        story.append(
            Paragraph(
                "<b>Failure to sign this form will prevent this employer from using you "
                "as a CMV driver.</b>",
                styles["body"],
            )
        )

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

    def _build_consent_story_mvr_release(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        company_name: str | None,
        license_number: str | None,
        license_state: str | None,
        styles: dict,
    ) -> list:
        """Build the MVR Release consent story elements."""
        story = []

        story.append(
            Paragraph(
                "Motor Vehicle Records Release Consent",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        company_display = company_name if company_name else "the company"
        driver_display = driver_name if driver_name else "the applicant"

        para1 = (
            f'In conjunction with my potential employment at {company_display} ("the company"), '
            f"I {driver_display} (applicant) consent to the release of my Motor Vehicle Records "
            f"(MVR) to the company. I understand the company will use these records to evaluate "
            f"my suitability to fulfill driving duties that may be related to the position for "
            f"which I am applying. I also consent to the review, evaluation, and other use of "
            f"any MVR I may have provided to the company."
        )
        story.append(Paragraph(para1, styles["body"]))

        para2 = (
            "This consent is given in satisfaction of Public Law 18 USC 2721 et. Seq., "
            '"Federal Drivers Privacy Protection Act", and is intended to constitute '
            '"written consent" as required by this Act.'
        )
        story.append(Paragraph(para2, styles["body"]))
        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Applicant Signature", ""),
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

    def _build_consent_story_license_compliance(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        license_number: str | None,
        license_state: str | None,
        license_expiration: str | None,
        styles: dict,
    ) -> list:
        """Build the Certification of Compliance with Driver License Requirements story elements."""
        story = []

        story.append(
            Paragraph(
                "Certification of Compliance with Driver License Requirements",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        story.append(Paragraph("MOTOR CARRIER INSTRUCTIONS:", styles["body_bold"]))

        mc_para1 = (
            "The requirements in Part 383 apply to every driver who operates in "
            "intrastate, interstate, or foreign commerce and operates a vehicle weighing "
            "26,001 pounds or more, can transport more than 15 people, or transports "
            "hazardous materials that require placarding."
        )
        story.append(Paragraph(mc_para1, styles["body"]))

        mc_para2 = (
            "The requirements in Part 391 apply to every driver who operates in "
            "interstate commerce and operates a vehicle weighing 10,001 pounds or more, "
            "can transport more than 15 people, or transports hazardous materials that "
            "require placarding."
        )
        story.append(Paragraph(mc_para2, styles["body"]))

        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph("DRIVER REQUIREMENTS:", styles["body_bold"]))

        driver_intro = (
            "Parts 383 and 391 of the Federal Motor Carrier Safety Regulations contain "
            "some requirements that you as a driver must comply with. These requirements "
            "are in effect as of July 1, 1987. They are as follows:"
        )
        story.append(Paragraph(driver_intro, styles["body"]))

        req1 = "1. You, as a commercial vehicle driver, may not possess more than one license."
        story.append(Paragraph(req1, styles["body"]))

        req2 = (
            "2. If you currently have more than one license, you should keep the license "
            "from your state of residence, and return the additional licenses to the states "
            "that issued them. Destroying a license does not close the record in the state "
            "that issued it; you must notify the state. If a multiple license has been lost, "
            "stolen, or destroyed, you should close your record by notifying the state of "
            "issuance that you no longer want to be licensed by that state."
        )
        story.append(Paragraph(req2, styles["body"]))

        req3 = (
            "3. Sections 392.42 and 383.33 of the Federal Motor Carrier Safety Regulations "
            "require that you notify your employer the NEXT BUSINESS DAY of any revocation "
            "or suspension of your driver's license. In addition, Section 383.31 requires "
            "that any time you violate a state or local traffic law (other than parking), "
            "you must report it to your employing motor carrier and the state that issued "
            "your license within 30 days."
        )
        story.append(Paragraph(req3, styles["body"]))

        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph("DRIVER CERTIFICATION:", styles["body_bold"]))

        cert_text = (
            "I certify that I have read and understand the above requirements.\n"
            "The following license is the only one I will possess:"
        )
        story.append(Paragraph(cert_text, styles["body"]))
        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Driver Signature", ""),
            ("Date", format_value(signed_date)),
        ]
        if license_number:
            sig_data.append(("Driving License #", format_value(license_number)))
        if license_state:
            sig_data.append(("State", format_value(license_state)))
        if license_expiration:
            sig_data.append(("Expiration", format_value(license_expiration)))

        story.append(build_two_col_table(sig_data, styles, [1.5 * inch, 4.0 * inch]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Driver Signature:</b>", styles["muted"]))
        self._render_signature_data(story, signature_data, styles)

        return story

    def _build_consent_story_other_compensated_work(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        styles: dict,
    ) -> list:
        """Build the Driver Certification for Other Compensated Work story elements."""
        story = []

        story.append(
            Paragraph(
                "Driver Certification for Other Compensated Work",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        story.append(Paragraph("PLEASE ANSWER QUESTIONS:", styles["body_bold"]))

        q1_label = "Are you currently working for another employer?"
        story.append(Paragraph(f"{q1_label}  Yes _____  No _____", styles["body"]))

        q2_label = (
            "At this time do you intend to work for another employer while still "
            "employed by this carrier?"
        )
        story.append(Paragraph(f"{q2_label}  Yes _____  No _____", styles["body"]))

        story.append(Spacer(1, 0.1 * inch))

        cert_text = (
            "I hereby certify that the information given above is true and I understand "
            "that once I become employed with this company, if I begin working for any "
            "additional employer(s) for compensation that I must inform this company "
            "immediately of such employment activity."
        )
        story.append(Paragraph(cert_text, styles["body"]))
        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Signature", ""),
            ("Date", format_value(signed_date)),
        ]
        story.append(build_two_col_table(sig_data, styles, [1.5 * inch, 4.0 * inch]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Signature:</b>", styles["muted"]))
        self._render_signature_data(story, signature_data, styles)

        return story

    def _build_consent_story_investigation_release(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        styles: dict,
    ) -> list:
        """Build the Application Certification & Investigation Release story elements."""
        story = []

        story.append(
            Paragraph(
                "Application Certification & Investigation Release",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        story.append(
            Paragraph("TO BE READ AND SIGNED BY APPLICANT:", styles["body_bold"])
        )

        para1 = (
            "I authorize you to make investigations (including contacting current and "
            "prior employers) into my personal, employment, financial, medical history, "
            "and other related matters as may be necessary in arriving at an employment "
            "decision. I hereby release employers, schools, health care providers, and "
            "other persons from all liability in responding to inquiries and releasing "
            "information in connection with my application."
        )
        story.append(Paragraph(para1, styles["body"]))

        para2 = (
            "In the event of employment, I understand that false or misleading "
            "information given in my application or interview(s) may result in discharge. "
            "I also understand that I am required to abide by all rules and regulations "
            "of the Company."
        )
        story.append(Paragraph(para2, styles["body"]))

        para3 = (
            "I understand that the information I provide regarding my current and/or "
            "prior employers may be used, and those employer(s) will be contacted for "
            "the purpose of investigating my safety performance history as required by "
            "49 CFR 391.23. I understand that I have the right to:"
        )
        story.append(Paragraph(para3, styles["body"]))

        rights = [
            "Review information provided by current/previous employers;",
            (
                "Have errors in the information corrected by previous employers, and for "
                "those previous employers to resend the corrected information to the "
                "prospective employer; and"
            ),
            (
                "Have a rebuttal statement attached to the alleged erroneous information, "
                "if the previous employer(s) and I cannot agree on the accuracy of the "
                "information."
            ),
        ]
        for right in rights:
            story.append(Paragraph(f"&#8226; {right}", styles["body"]))

        para4 = (
            "This certifies that I completed this application, and that all entries on "
            "it and information in it are true and complete to the best of my knowledge."
        )
        story.append(Paragraph(para4, styles["body"]))

        note_text = (
            "<i>Note: A motor carrier may require an applicant to provide more "
            "information than that required by the Federal Motor Carrier Safety "
            "Regulations.</i>"
        )
        story.append(Paragraph(note_text, styles["body"]))
        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Print Name", format_value(signature_name)),
            ("Date", format_value(signed_date)),
        ]
        story.append(build_two_col_table(sig_data, styles, [1.5 * inch, 4.0 * inch]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Applicant Signature:</b>", styles["muted"]))
        self._render_signature_data(story, signature_data, styles)

        return story

    def _build_consent_story_drug_alcohol_policy_receipt(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        styles: dict,
    ) -> list:
        """Build the Drug & Alcohol Policy Certificate of Receipt story elements."""
        story = []

        story.append(
            Paragraph(
                "Drug & Alcohol Policy Certificate of Receipt",
                styles["consent_title"],
            )
        )
        story.append(Spacer(1, 0.1 * inch))

        intro = (
            "This is to certify I have been provided educational materials that explain "
            "the requirements of Part 382 of the Federal Motor Carrier Safety "
            "Regulations, regarding the testing of controlled substances and alcohol. "
            "I have received information regarding the policies and procedures of this "
            "company regarding controlled substance and alcohol testing."
        )
        story.append(Paragraph(intro, styles["body"]))

        items = [
            (
                "1.",
                "The identity of the person designated by the employer to answer driver "
                "questions about the materials",
            ),
            (
                "2.",
                "The categories of drivers who are subject to the provisions of this part;",
            ),
            (
                "3.",
                "Sufficient information about the safety-sensitive functions performed by "
                "those drivers to make clear what period of the work day the driver is "
                "required to be in compliance with this part",
            ),
            (
                "4.",
                "Specific information concerning driver conduct that is prohibited by this part",
            ),
            (
                "5.",
                "The circumstances under which a driver will be tested for alcohol and/or "
                "controlled substances under this part, including post-accident testing "
                "under \u00a7382.303(d)",
            ),
            (
                "6.",
                "The procedures that will be used to test for the presence of alcohol and "
                "controlled substances, protect the driver and the integrity of the testing "
                "processes, safeguard the validity of the test results, and ensure that "
                "those results are attributed to the correct driver, including post-accident "
                "information, procedures and instructions required by \u00a7382.303(d)",
            ),
            (
                "7.",
                "The requirement that a driver submit to alcohol and controlled substances "
                "tests administered in accordance with this part",
            ),
            (
                "8.",
                "An explanation of what constitutes a refusal to submit to an alcohol or "
                "controlled substances test and the attendant consequences",
            ),
            (
                "9.",
                "The consequences for drivers found to have violated subpart B of this part, "
                "including the requirement that the driver be removed immediately from "
                "safety-sensitive functions, and the procedures under part 40, subpart O, "
                "of this title",
            ),
            (
                "10.",
                "The consequences for drivers found to have an alcohol concentration of "
                "0.02 or greater but less than 0.04",
            ),
            (
                "11.",
                "Information concerning the effects of alcohol and controlled substances use "
                "on an individual's health, work, and personal life; signs and symptoms of "
                "an alcohol or a controlled substances problem (the driver's or a coworker's); "
                "and available methods of intervening when an alcohol or a controlled "
                "substances problem is suspected, including confrontation, referral to any "
                "employee assistance program and/or referral to management",
            ),
            (
                "12.",
                "The requirement that the following personal information collected and "
                "maintained under this part shall be reported to the Clearinghouse:",
            ),
        ]

        for num, text in items:
            story.append(Paragraph(f"<b>{num}</b> {text}", styles["body"]))

        sub_items = [
            "(i) A verified positive, adulterated, or substituted drug test result;",
            "(ii) An alcohol confirmation test with a concentration of 0.04 or higher;",
            "(iii) A refusal to submit to any test required by subpart C of this part;",
            "(iv) An employer's report of actual knowledge, as defined at \u00a7382.107:",
            "\u00a0\u00a0\u00a0\u00a0(A) On duty alcohol use pursuant to \u00a7382.205;",
            "\u00a0\u00a0\u00a0\u00a0(B) Pre-duty alcohol use pursuant to \u00a7382.207;",
            "\u00a0\u00a0\u00a0\u00a0(C) Alcohol use following an accident pursuant to \u00a7382.209; and",
            "\u00a0\u00a0\u00a0\u00a0(D) Controlled substance use pursuant to \u00a7382.213;",
            (
                "(v) A substance abuse professional (SAP as defined in \u00a740.3 of this "
                "title) report of the successful completion of the return-to-duty process;"
            ),
            "(vi) A negative return-to-duty test; and",
            "(vii) An employer's report of completion of follow-up testing",
        ]
        for sub in sub_items:
            story.append(
                Paragraph(
                    f"\u00a0\u00a0\u00a0\u00a0{sub}",
                    styles["body"],
                )
            )

        story.append(Spacer(1, 0.3 * inch))

        # Signature block
        story.append(Paragraph("Signature", styles["section_header"]))

        sig_data = [
            ("Signature", ""),
            ("Date", format_value(signed_date)),
        ]
        story.append(build_two_col_table(sig_data, styles, [1.5 * inch, 4.0 * inch]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Signature:</b>", styles["muted"]))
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

    def generate_mvr_release_consent_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        company_name: str | None = None,
        license_number: str | None = None,
        license_state: str | None = None,
    ) -> bytes:
        """
        Generate a standalone MVR Release Consent PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block
            company_name: Optional company/carrier name
            license_number: Optional CDL license number
            license_state: Optional CDL issuing state

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Motor Vehicle Records Release Consent",
            author=self.BRAND_NAME,
            subject="MVR Release Consent",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_mvr_release(
            driver_name,
            signature_name,
            signature_data,
            signed_date,
            company_name,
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

    def generate_license_compliance_consent_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
        license_number: str | None = None,
        license_state: str | None = None,
        license_expiration: str | None = None,
    ) -> bytes:
        """
        Generate a standalone Certification of Compliance with Driver License Requirements PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block
            license_number: Optional CDL license number
            license_state: Optional CDL issuing state
            license_expiration: Optional CDL expiration date string

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Certification of Compliance with Driver License Requirements",
            author=self.BRAND_NAME,
            subject="License Compliance Certification",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_license_compliance(
            driver_name,
            signature_name,
            signature_data,
            signed_date,
            license_number,
            license_state,
            license_expiration,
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

    def generate_other_compensated_work_consent_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
    ) -> bytes:
        """
        Generate a standalone Driver Certification for Other Compensated Work PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Driver Certification for Other Compensated Work",
            author=self.BRAND_NAME,
            subject="Other Compensated Work Certification",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_other_compensated_work(
            driver_name, signature_name, signature_data, signed_date, styles
        )

        doc.build(
            story,
            onFirstPage=self._build_page_hook(),
            onLaterPages=self._build_page_hook(),
        )

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    def generate_investigation_release_consent_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
    ) -> bytes:
        """
        Generate a standalone Application Certification & Investigation Release PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Application Certification & Investigation Release",
            author=self.BRAND_NAME,
            subject="Investigation Release Consent",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_investigation_release(
            driver_name, signature_name, signature_data, signed_date, styles
        )

        doc.build(
            story,
            onFirstPage=self._build_page_hook(),
            onLaterPages=self._build_page_hook(),
        )

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    def generate_drug_alcohol_policy_receipt_pdf(
        self,
        driver_name: str,
        signature_name: str,
        signature_data: str | None,
        signed_date: str,
    ) -> bytes:
        """
        Generate a standalone Drug & Alcohol Policy Certificate of Receipt PDF.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature block
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature block

        Returns:
            PDF as bytes
        """
        buffer = BytesIO()
        doc = self._build_doc(
            buffer,
            title="Drug & Alcohol Policy Certificate of Receipt",
            author=self.BRAND_NAME,
            subject="Drug and Alcohol Policy Receipt",
        )

        styles = self._get_consent_styles()
        story = self._build_consent_story_drug_alcohol_policy_receipt(
            driver_name, signature_name, signature_data, signed_date, styles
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
        license_expiration: str | None = None,
    ) -> bytes:
        """
        Generate a combined PDF with all 9 consent forms, each starting on a new page.

        Args:
            driver_name: Full name of the driver
            signature_name: Printed name on the signature blocks
            signature_data: Base64-encoded signature image (with or without data URI prefix)
            signed_date: Date string for the signature blocks
            ssn: Optional Social Security Number (masked in output)
            license_number: Optional CDL license number for Clearinghouse/MVR/License consents
            license_state: Optional CDL issuing state for Clearinghouse/MVR/License consents
            company_name: Optional company/carrier name for PSP/MVR authorization text
            license_expiration: Optional CDL expiration date string for License compliance

        Returns:
            PDF as bytes with all 9 consents separated by page breaks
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

        # 5. MVR Release Consent
        story.append(PageBreak())
        story.extend(
            self._build_consent_story_mvr_release(
                driver_name,
                signature_name,
                signature_data,
                signed_date,
                company_name,
                license_number,
                license_state,
                styles,
            )
        )

        # 6. License Compliance Certification
        story.append(PageBreak())
        story.extend(
            self._build_consent_story_license_compliance(
                driver_name,
                signature_name,
                signature_data,
                signed_date,
                license_number,
                license_state,
                license_expiration,
                styles,
            )
        )

        # 7. Other Compensated Work Certification
        story.append(PageBreak())
        story.extend(
            self._build_consent_story_other_compensated_work(
                driver_name, signature_name, signature_data, signed_date, styles
            )
        )

        # 8. Investigation Release Consent
        story.append(PageBreak())
        story.extend(
            self._build_consent_story_investigation_release(
                driver_name, signature_name, signature_data, signed_date, styles
            )
        )

        # 9. Drug & Alcohol Policy Receipt
        story.append(PageBreak())
        story.extend(
            self._build_consent_story_drug_alcohol_policy_receipt(
                driver_name, signature_name, signature_data, signed_date, styles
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
