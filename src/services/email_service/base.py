"""Base email service — provider-agnostic interface + shared domain helpers."""

from __future__ import annotations

import html
import time
import urllib.parse
from abc import ABC, abstractmethod
from datetime import date

import structlog
from fleetmule_core.models.driver import Driver

from src.settings import get_settings
from src.settings.third_party import EmailInboxes

logger = structlog.get_logger()
settings = get_settings()


class BaseEmailService(ABC):
    """Provider-agnostic email service with shared domain helpers."""

    _AUTO_EMAIL_FOOTER = (
        '<div style="margin-top:32px;padding-top:16px;border-top:1px solid #e2e8f0;'
        'font-size:11px;color:#a0aec0;text-align:center;">'
        "This is an automated message from Fleetmule. "
        "Please do not reply to this email."
        "</div>"
    )

    def __init__(self, provider_inboxes: EmailInboxes) -> None:
        self._provider_inboxes = provider_inboxes
        if settings.DEBUG_MOCK_EMAIL_SERVICE:
            logger.warning(
                "debug_skipped_ensure_inboxes_by_mock",
                provider=self.__class__.__name__,
                inboxes=list(provider_inboxes.all_inboxes().keys()),
            )
            return
        self._ensure_inboxes()

    # ------------------------------------------------------------------
    # Inbox resolution
    # ------------------------------------------------------------------
    def get_inbox(self, name: str = "default") -> str:
        """Resolve an inbox name to an email address.

        Resolution order:
        1. Provider-specific inbox
        2. Global default inbox with the same name
        3. Fall back to ``"default"`` inbox
        4. Hardcoded last-resort address
        """
        # 1. Provider-specific
        val = self._provider_inboxes.get(name)
        if val:
            return val
        # 2. Global default with same name
        val = settings.email_inboxes.get(name)
        if val:
            return val
        # 3. Fall back to "default" (guard against infinite recursion)
        if name != "default":
            return self.get_inbox("default")
        # 4. Hardcoded last resort
        return "noreply@fleetmule.com"

    # ------------------------------------------------------------------
    # Abstract – each provider implements only this
    # ------------------------------------------------------------------
    @abstractmethod
    def _send_raw(
        self,
        to: str,
        subject: str,
        html: str,
        from_email: str,
        attachments: list[dict] | None = None,
    ) -> dict:
        """Send a raw email through the concrete provider.

        Returns a dict that must contain at least ``{"id": "<message-id>"}``.
        """

    # ------------------------------------------------------------------
    # Hook for providers that support inbox auto-creation
    # ------------------------------------------------------------------
    def _ensure_inboxes(self) -> None:  # noqa: B027
        """Override in providers that support inbox auto-creation."""

    # ------------------------------------------------------------------
    # Footer injection
    # ------------------------------------------------------------------
    def _append_footer(self, html: str) -> str:
        """Append the automatic do-not-reply footer to outgoing email HTML."""
        lower = html.lower()
        if "</body>" in lower:
            idx = lower.index("</body>")
            return html[:idx] + self._AUTO_EMAIL_FOOTER + html[idx:]
        return html + self._AUTO_EMAIL_FOOTER

    # ------------------------------------------------------------------
    # Shared entry-point (mock-mode + logging live here)
    # ------------------------------------------------------------------
    def _send_email_raw(
        self,
        to: str,
        subject: str,
        html: str,
        from_email: str,
        attachments: list[dict] | None = None,
    ) -> dict | bool:
        html = self._append_footer(html)
        logger.debug(
            "email_sending_start",
            to=to,
            subject=subject,
            from_email=from_email,
            provider=self.__class__.__name__,
            attachment_count=len(attachments) if attachments else 0,
            html_preview=html[:100] + "..." if len(html) > 100 else html,
        )
        try:
            if settings.DEBUG_MOCK_EMAIL_SERVICE:
                logger.warn(
                    "debug_skipped_email_sending_success_by_mock",
                    to=to,
                    subject=subject,
                    resend_id="mock_id",
                    attachment_count=len(attachments) if attachments else 0,
                    html_preview=html,
                )
                time.sleep(2)
                return True

            response = self._send_raw(
                to, subject, html, from_email, attachments=attachments
            )
            logger.debug(
                "email_sending_success",
                to=to,
                subject=subject,
                provider=self.__class__.__name__,
                message_id=response.get("id"),
            )
            return response
        except Exception as e:
            logger.error(
                "email_sending_failed",
                to=to,
                subject=subject,
                provider=self.__class__.__name__,
                error=str(e),
            )
            raise

    # ------------------------------------------------------------------
    # Domain helpers (shared across all providers)
    # ------------------------------------------------------------------
    def send_user_invite(
        self, to_email: str, first_name: str, temporary_password: str
    ) -> dict | bool:
        """Send a platform invite email with temporary credentials."""
        safe_first = html.escape(first_name)
        safe_email = html.escape(to_email)
        safe_pw = html.escape(temporary_password)
        login_url = (
            f"{settings.FRONTEND_BASE_URL}/login"
            f"?email={urllib.parse.quote(to_email, safe='')}"
        )
        safe_url = html.escape(login_url)
        body_html = (
            f"<p>Hello {safe_first},</p>"
            f"<p>You have been invited to join Fleetmule. "
            f"Your temporary login credentials are below:</p>"
            f"<p><strong>Email:</strong> {safe_email}<br>"
            f"<strong>Password:</strong> {safe_pw}</p>"
            f"<p>Click <a href='{safe_url}'>here</a> to log in.</p>"
            f"<p>You can also sign in with Google OAuth if you prefer.</p>"
            f"<p>For security, please change your password after your first login.</p>"
            f"<p>Best regards,<br>The Fleetmule Team</p>"
        )
        return self._send_email_raw(
            to=to_email,
            subject="You're invited to Fleetmule",
            html=body_html,
            from_email=self.get_inbox("default"),
        )

    def send_application_link(self, driver: Driver, client_name: str):
        safe_first = html.escape(driver.first_name or "")
        safe_client = html.escape(client_name)
        link = f"{settings.FRONTEND_BASE_URL}/apply/{driver.application_token}"
        safe_link = html.escape(link)
        body_html = (
            f"<p>Hello {safe_first},</p>"
            f"<p>{safe_client} invites you to apply. "
            f"Click <a href='{safe_link}'>here</a>.</p>"
        )
        return self._send_email_raw(
            to=driver.email,
            subject=f"Invitation to apply at {client_name}",
            html=body_html,
            from_email=self.get_inbox("default"),
        )

    def send_application_reminder(self, driver: Driver, client_name: str):
        safe_first = html.escape(driver.first_name or "")
        safe_client = html.escape(client_name)
        link = f"{settings.FRONTEND_BASE_URL}/apply/{driver.application_token}"
        safe_link = html.escape(link)
        body_html = (
            f"<p>Hello {safe_first},</p>"
            f"<p>This is a reminder to complete your application for {safe_client}. "
            f"Click <a href='{safe_link}'>here</a>.</p>"
        )
        return self._send_email_raw(
            to=driver.email,
            subject=f"Reminder: Complete your application for {client_name}",
            html=body_html,
            from_email=self.get_inbox("default"),
        )

    def send_consent_request(self, driver: Driver, consent_url: str):
        safe_first = html.escape(driver.first_name or "")
        safe_url = html.escape(consent_url)
        body_html = (
            f"<p>Hello {safe_first},</p>"
            f"<p>Please review and sign the required consent forms "
            f"<a href='{safe_url}'>here</a>.</p>"
        )
        return self._send_email_raw(
            to=driver.email,
            subject="Action Required: Consent Forms",
            html=body_html,
            from_email=self.get_inbox("default"),
        )

    def send_esign_request(
        self,
        signer_name: str,
        signer_email: str,
        agreement_title: str,
        signing_url: str,
    ):
        safe_name = html.escape(signer_name)
        safe_title = html.escape(agreement_title)
        safe_url = html.escape(signing_url)
        body_html = (
            f"<p>Hello {safe_name},</p>"
            f"<p>Please review and sign the required document: "
            f"<b>{safe_title}</b>.</p>"
            f"<p>Click <a href='{safe_url}'>here</a> to securely view "
            f"and sign this document.</p>"
        )
        return self._send_email_raw(
            to=signer_email,
            subject=f"Signature Requested: {agreement_title}",
            html=body_html,
            from_email=self.get_inbox("default"),
        )

    def send_esign_package_request(
        self,
        signer_name: str,
        signer_email: str,
        package_name: str,
        document_count: int,
        document_names: list[str],
        signing_url: str,
    ):
        doc_list_html = "".join(
            f"<li>{html.escape(name)}</li>" for name in document_names
        )
        safe_name = html.escape(signer_name)
        safe_pkg = html.escape(package_name)
        body_html = (
            f"<p>Hello {safe_name},</p>"
            f"<p>You have <b>{document_count} documents</b> to review and sign "
            f"for <b>{safe_pkg}</b>:</p>"
            f"<ul>{doc_list_html}</ul>"
            f"<p>Click <a href='{html.escape(signing_url)}'>here</a> to securely view "
            f"and sign all documents.</p>"
        )
        return self._send_email_raw(
            to=signer_email,
            subject=f"Signature Requested: {package_name} ({document_count} documents)",
            html=body_html,
            from_email=self.get_inbox("default"),
        )

    def send_driver_termination_notice(
        self,
        to_email: str,
        company_name: str,
        usdot_number: str,
        driver_full_name: str,
        cdl_number: str | None,
        cdl_state: str | None,
        termination_date: date,
        reason: str | None = None,
        company_contact_email: str | None = None,
    ):
        """Send a driver termination notice to an insurance contact."""
        formatted_date = termination_date.strftime("%B %d, %Y")
        safe_company = html.escape(company_name)
        safe_dot = html.escape(usdot_number)
        safe_driver = html.escape(driver_full_name)
        subject = f"{company_name} - Driver Termination Notice - {formatted_date}"

        cdl_info = ""
        if cdl_number or cdl_state:
            cdl_parts = []
            if cdl_number:
                cdl_parts.append(f"CDL Number: {html.escape(cdl_number)}")
            if cdl_state:
                cdl_parts.append(f"CDL State: {html.escape(cdl_state)}")
            cdl_info = "<br>".join(cdl_parts)
        else:
            cdl_info = "CDL information not on file"

        reason_section = ""
        if reason:
            reason_section = (
                f"<tr><td style='padding:6px 0;'><strong>Reason:</strong></td>"
                f"<td style='padding:6px 0;'>{html.escape(reason)}</td></tr>"
            )

        contact_section = ""
        if company_contact_email:
            safe_contact = html.escape(company_contact_email)
            contact_section = (
                f"<p>For any questions, please contact us at "
                f"<a href='mailto:{safe_contact}'>"
                f"{safe_contact}</a>.</p>"
            )

        body_html = f"""
<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"></head>
<body style="font-family:Arial,sans-serif;color:#333;max-width:600px;margin:0 auto;">
  <div style="background:#1a365d;padding:24px;border-radius:4px 4px 0 0;">
    <h1 style="color:#ffffff;margin:0;font-size:20px;">Driver Termination Notice</h1>
  </div>
  <div style="padding:24px;border:1px solid #e2e8f0;border-top:none;border-radius:0 0 4px 4px;">
    <p>This notice is to inform you that the following driver has been terminated
    from employment effective the date listed below.</p>

    <table style="width:100%;border-collapse:collapse;margin:16px 0;">
      <tr><td style="padding:6px 0;width:200px;"><strong>Company Name:</strong></td>
          <td style="padding:6px 0;">{safe_company}</td></tr>
      <tr><td style="padding:6px 0;"><strong>USDOT Number:</strong></td>
          <td style="padding:6px 0;">{safe_dot}</td></tr>
      <tr><td style="padding:6px 0;"><strong>Driver Name:</strong></td>
          <td style="padding:6px 0;">{safe_driver}</td></tr>
      <tr><td style="padding:6px 0;"><strong>CDL Information:</strong></td>
          <td style="padding:6px 0;">{cdl_info}</td></tr>
      <tr><td style="padding:6px 0;"><strong>Effective Date:</strong></td>
          <td style="padding:6px 0;">{formatted_date}</td></tr>
      {reason_section}
    </table>

    <p>Please update your records accordingly. If any coverage adjustments are
    required as a result of this termination, kindly process them at your earliest
    convenience.</p>

    {contact_section}

    <hr style="border:none;border-top:1px solid #e2e8f0;margin:24px 0;">
    <p style="font-size:12px;color:#718096;">
      This is an automated notice from {safe_company} via Fleetmule.
    </p>
  </div>
</body>
</html>
"""
        return self._send_email_raw(
            to=to_email,
            subject=subject,
            html=body_html,
            from_email=self.get_inbox("default"),
        )

    def send_consents_confirmation(
        self,
        driver: Driver,
        client_name: str,
        pdf_bytes: bytes,
        to_email: str | None = None,
    ) -> dict | bool:
        """Send confirmation email with signed consent forms PDF attached."""
        file_name = f"{driver.first_name}_{driver.last_name}".replace(" ", "_")
        safe_first = html.escape(driver.first_name or "")
        safe_client = html.escape(client_name)
        body_html = (
            f"<p>Hello {safe_first},</p>"
            f"<p>Thank you for signing your consent forms for <b>{safe_client}</b>. "
            f"A copy of your signed consent documents is attached to this email "
            f"for your records.</p>"
            f"<p>If you have any questions, please contact your recruiter.</p>"
            f"<p>Best regards,<br>The Fleetmule Team</p>"
        )
        return self._send_email_raw(
            to=to_email or driver.email,
            subject=f"Your Signed Consent Forms - {client_name}",
            html=body_html,
            from_email=self.get_inbox("default"),
            attachments=[
                {"filename": f"{file_name}_consents.pdf", "content": pdf_bytes}
            ],
        )

    def send_pev_request(
        self,
        employer_email: str,
        applicant_name: str,
        previous_company_name: str,
        signing_url: str,
    ) -> dict | bool:
        """Send PEV (Previous Employment Verification) request to a previous employer."""
        safe_applicant = html.escape(applicant_name)
        safe_company = html.escape(previous_company_name)
        safe_url = html.escape(signing_url)
        body_html = f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"></head>
<body style="font-family:Arial,sans-serif;color:#333;max-width:600px;margin:0 auto;">
  <div style="padding:32px 24px;">
    <p style="margin:0 0 16px;">Hey,</p>
    <p style="margin:0 0 16px;">
      I'm requesting employment verification for <strong>{safe_applicant}</strong>,
      who indicated they worked for <strong>{safe_company}</strong> (your company).
    </p>
    <p style="margin:0 0 16px;">
      This verification is required under federal regulation (49 CFR &sect;391.23).
      Please click the button below to complete the verification form &mdash;
      it only takes a few minutes.
    </p>
    <div style="text-align:center;margin:32px 0;">
      <a href="{safe_url}"
         style="display:inline-block;background:#2563eb;color:#ffffff;
                text-decoration:none;padding:14px 28px;border-radius:8px;
                font-size:15px;font-weight:600;">
        Complete Verification Form
      </a>
    </div>
    <p style="margin:0 0 4px;">Best,</p>
    <p style="margin:0 0 4px;font-weight:600;">Molly</p>
    <p style="margin:0;color:#718096;font-size:13px;">Fleetmule Compliance Team</p>
  </div>
</body>
</html>"""
        return self._send_email_raw(
            to=employer_email,
            subject=f"Fleetmule PEV Request - {applicant_name.replace(chr(10), ' ').replace(chr(13), ' ')}",
            html=body_html,
            from_email=self.get_inbox("pev"),
        )

    def send_application_confirmation(
        self,
        driver: Driver,
        client_name: str,
        pdf_bytes: bytes,
        to_email: str | None = None,
    ) -> dict | bool:
        """Send confirmation email with submitted application PDF attached."""
        file_name = f"{driver.first_name}_{driver.last_name}".replace(" ", "_")
        safe_first = html.escape(driver.first_name or "")
        safe_client = html.escape(client_name)
        body_html = (
            f"<p>Hello {safe_first},</p>"
            f"<p>Your driver application for <b>{safe_client}</b> has been "
            f"submitted successfully. A copy of your completed application is "
            f"attached to this email for your records.</p>"
            f"<p>We'll be in touch soon. If you have any questions, please "
            f"contact your recruiter.</p>"
            f"<p>Best regards,<br>The Fleetmule Team</p>"
        )
        return self._send_email_raw(
            to=to_email or driver.email,
            subject=f"Application Submitted - {client_name}",
            html=body_html,
            from_email=self.get_inbox("default"),
            attachments=[
                {"filename": f"{file_name}_application.pdf", "content": pdf_bytes}
            ],
        )

    def send_signed_document_copy(
        self,
        signer_name: str,
        to_email: str,
        agreement_title: str,
        client_name: str,
        pdf_bytes: bytes,
    ) -> dict | bool:
        """Send a copy of the signed eSign document to the signer."""
        first_name = signer_name.split()[0] if signer_name else "there"
        file_name = signer_name.replace(" ", "_")
        safe_first = html.escape(first_name)
        safe_title = html.escape(agreement_title)
        safe_client = html.escape(client_name)
        body_html = (
            f"<p>Hello {safe_first},</p>"
            f"<p>Your signed document <b>{safe_title}</b> for <b>{safe_client}</b> "
            f"has been completed. A copy of the signed document is attached to this "
            f"email for your records.</p>"
            f"<p>If you have any questions, please contact the sender.</p>"
            f"<p>Best regards,<br>The Fleetmule Team</p>"
        )
        return self._send_email_raw(
            to=to_email,
            subject=f"Signed Document - {agreement_title}",
            html=body_html,
            from_email=self.get_inbox("default"),
            attachments=[
                {
                    "filename": f"{file_name}_{agreement_title.replace(' ', '_')}_signed.pdf",
                    "content": pdf_bytes,
                }
            ],
        )
