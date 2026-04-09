import structlog
from agentmail import AgentMail

from src.unifiedchat.config import settings

logger = structlog.get_logger(__name__)


def get_agentmail_client() -> AgentMail:
    return AgentMail(api_key=settings.agentmail_api_key)


async def send_email(
    mailbox_id: str,
    to: str,
    subject: str,
    body_html: str,
    attachments: list[dict] | None = None,
    in_reply_to: str | None = None,
):
    """Send an email via AgentMail API."""
    client = get_agentmail_client()
    params = {
        "to": [to],
        "subject": subject,
        "body": body_html,
    }
    if in_reply_to:
        params["in_reply_to"] = in_reply_to
    if attachments:
        params["attachments"] = attachments

    result = client.mailboxes.send_message(mailbox_id=mailbox_id, **params)
    logger.info(
        "agentmail_sent",
        mailbox_id=mailbox_id,
        to=to,
        message_id=getattr(result, "id", None),
    )
    return result
