"""Unit tests — EMAIL-DELIV-C migration of the lawyer-escalation email.

``_build_email_body`` is the only content-composing piece of
``dispute_lawyer_notification.py`` touched by the migration; the rest of the
module (contact/conversation resolution, SMS body, dispatch) is unchanged.

Note on the text alternative: this sender is dispatched through UnifiedChat's
``SendEmailService``/mailbox-provider transport, whose ``send_unifiedchat_email``
signature (every provider under ``services/unifiedchat_service/providers/``)
carries only ``body_html`` — there is no ``body_text`` parameter anywhere in
that chain. ``render_branded_email`` still generates a plain-text alternative
(assertable below), but it is not forwarded to the recipient; wiring that
through ``SendEmailService`` and every mailbox provider is a separate, larger
change outside this content-only migration's scope.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fleetmule_core.models.dispute import Dispute, Lawyer
from fleetmule_core.services.email_templates import BRANDED_FOOTER_MARKER, RenderedEmail

from src.services.dispute_lawyer_notification import _build_email_body


def _dispute(**overrides) -> Dispute:
    defaults = {
        "id": 42,
        "client_id": 1,
        "summary": "Speeding violation disputed — driver was not behind the wheel.",
        "opened_at": datetime.now(UTC),
    }
    defaults.update(overrides)
    return Dispute(**defaults)


def _lawyer(**overrides) -> Lawyer:
    defaults = {
        "id": 7,
        "client_id": 1,
        # Trailing space — sanitisation should trim it.
        "name": "Pat Counsel, Esq. ",
        "email": "pat@lawfirm.example",
    }
    defaults.update(overrides)
    return Lawyer(**defaults)


class TestBuildEmailBody:
    def test_html_is_branded_and_carries_original_content(self):
        dispute = _dispute()
        lawyer = _lawyer()
        portal_url = "https://app.fleetmule.com/compliance/disputes/42"

        text_body, html_body = _build_email_body(
            lawyer=lawyer,
            dispute=dispute,
            message="Please respond within 5 business days.",
            portal_url=portal_url,
            sender_email="recruiter@carrier.example",
            attached_filenames=["violation_report_1.pdf", "inspection_report_2.pdf"],
        )

        # Branded layout applied.
        assert BRANDED_FOOTER_MARKER in html_body

        # Original body copy survives verbatim (content-only migration).
        assert "You have been assigned to assist with FMCSA violation dispute" in (
            html_body
        )
        assert "#42" in html_body
        assert "Speeding violation disputed" in html_body
        assert "Please respond within 5 business days." in html_body
        assert "violation_report_1.pdf" in html_body
        assert "inspection_report_2.pdf" in html_body
        assert portal_url in html_body
        assert "recruiter@carrier.example" in html_body

        # The primary link is also exposed as a CTA button.
        assert "Review Dispute" in html_body

        # Greeting is sanitised (trailing space/period trimmed) before escaping.
        assert "Hello Pat Counsel, Esq.,</p>" in html_body
        assert "Esq. ,</p>" not in html_body

        # ``content`` (the UnifiedChat list-view preview) is the original
        # hand-built plain text — unaffected by the branding wrapper.
        assert text_body.startswith("Hello Pat Counsel, Esq.,")
        assert "Speeding violation disputed" in text_body
        # reply_ok=True (needs fleetmule-core > v0.73.0): the lawyer is invited to reply.
        assert "do not reply" not in html_body.lower()
        assert "your response will reach the requesting carrier" in html_body.lower()

    def test_no_message_or_attachments_still_renders_branded(self):
        dispute = _dispute(id=99, summary=None)
        lawyer = _lawyer(name="Alex Counsel")

        text_body, html_body = _build_email_body(
            lawyer=lawyer,
            dispute=dispute,
            message=None,
            portal_url="https://app.fleetmule.com/compliance/disputes/99",
            sender_email=None,
            attached_filenames=None,
        )

        assert BRANDED_FOOTER_MARKER in html_body
        assert "(no summary provided)" in html_body
        assert "Fleetmule" in html_body  # falls back to "Fleetmule" as the actor
        assert "#99" in html_body
        assert text_body  # plain text still produced for the UC "content" field

    def test_render_branded_email_produces_nonempty_text_even_though_unused(self):
        """Documents the transport limitation: text is generated but not sent.

        ``render_branded_email`` (called inside ``_build_email_body``) always
        returns a non-empty ``RenderedEmail.text`` — proving the branded layer
        itself is not the gap. The gap is that nothing downstream of this
        function's ``html_body`` return value has anywhere to put that text:
        ``SendEmailService.send_text`` -> ``_dispatch_send`` -> every
        provider's ``send_unifiedchat_email`` takes ``body_html`` only.
        """
        from fleetmule_core.services.email_templates import (
            Cta,
            render_branded_email,
        )

        rendered: RenderedEmail = render_branded_email(
            title="Dispute #1 Assigned",
            body_html="<p>Hello Counsel,</p><p>Body.</p>",
            cta=Cta(label="Review Dispute", url="https://example.com"),
        )
        assert rendered.text.strip()
        assert BRANDED_FOOTER_MARKER in rendered.html
