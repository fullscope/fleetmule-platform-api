"""AgentMail email provider."""

from __future__ import annotations

import base64

import structlog
from agentmail import AgentMail
from agentmail.inboxes.types import CreateInboxRequest

from src.services.email_service.base import BaseEmailService
from src.settings.settings import get_settings

logger = structlog.get_logger()


class AgentMailEmailService(BaseEmailService):
    _client: AgentMail | None

    def __init__(self) -> None:
        # Read settings at instantiation time (not import time) so tests can
        # toggle DEBUG_MOCK_EMAIL_SERVICE via env vars + cache_clear() before
        # constructing the service.
        settings = get_settings()
        if settings.DEBUG_MOCK_EMAIL_SERVICE:
            self._client = None
            logger.warning("debug_skipped_agentmail_client_init_by_mock")
        else:
            self._client = AgentMail(api_key=settings.agentmail.api_key)
        super().__init__(provider_inboxes=settings.agentmail.inboxes)

    def _ensure_inboxes(self) -> None:
        """Idempotently create AgentMail inboxes that don't exist yet."""
        if self._client is None:
            logger.warning(
                "debug_skipped_agentmail_ensure_inboxes_by_mock",
                inboxes=list(self._provider_inboxes.all_inboxes().keys()),
            )
            return
        for name, addr in self._provider_inboxes.all_inboxes().items():
            username, domain = addr.split("@")
            try:
                if name.lower() == "pev":
                    display_name = "Molly - Fleetmule"
                else:
                    display_name = "Fleetmule"
                create_inbox = self._client.inboxes.create(
                    request=CreateInboxRequest(
                        username=username,
                        domain=domain,
                        display_name=display_name,
                        client_id=f"fleetmule-{name}-{username}-inbox",
                    )
                )
                logger.info("agentmail_inbox_create_res", res=create_inbox.json())
                logger.info(
                    "agentmail_inbox_ensured",
                    inbox=addr,
                    username=username,
                    domain=domain,
                    display_name=display_name,
                )
            except Exception as e:
                if "already exists" in str(e).lower():
                    logger.debug("agentmail_inbox_exists", inbox=addr)
                else:
                    logger.error(
                        "agentmail_inbox_create_failed",
                        inbox=addr,
                        error=str(e),
                    )
                    raise

    def _send_raw(
        self,
        to: str,
        subject: str,
        html: str,
        from_email: str,
        attachments: list[dict] | None = None,
    ) -> dict:
        # _send_raw is only invoked from BaseEmailService._send_email_raw, which
        # short-circuits when DEBUG_MOCK_EMAIL_SERVICE is set. By that invariant
        # the client must exist here. Bind to a local so Pyright keeps narrowing
        # across the try/except block.
        client = self._client
        assert client is not None, (
            "AgentMail client is None — _send_raw must not be called in mock mode"
        )

        # Convert attachments to AgentMail format (base64-encoded content)
        am_attachments = None
        if attachments:
            am_attachments = [
                {
                    "content": base64.b64encode(a["content"]).decode(),
                    "filename": a.get("filename", "attachment"),
                    "content_type": a.get("content_type", "application/pdf"),
                }
                for a in attachments
            ]

        # from_email maps directly to the AgentMail inbox_id
        try:
            response = client.inboxes.messages.send(
                from_email,
                to=to,
                subject=subject,
                html=html,
                attachments=am_attachments,
            )
        except Exception as exc:
            if "not found" in str(exc).lower():
                logger.warning(
                    "agentmail_inbox_not_found_retrying",
                    inbox=from_email,
                )
                self._ensure_inboxes()
                response = client.inboxes.messages.send(
                    from_email,
                    to=to,
                    subject=subject,
                    html=html,
                    attachments=am_attachments,
                )
            else:
                raise
        return {"id": response.message_id, "thread_id": response.thread_id}
