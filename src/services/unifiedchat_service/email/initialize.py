"""AgentMail webhook registration.

Creates an AgentMail webhook subscription pointing at our inbound email
endpoint, or leaves it alone if one already exists with the same URL.
"""

from __future__ import annotations

import asyncio

import structlog

from src.settings import Settings

logger = structlog.get_logger(__name__)

_AGENTMAIL_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/agentmail"


def _build_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}{path}"


async def register_agentmail_webhook(settings: Settings, base_url: str) -> None:
    api_key = settings.unifiedchat.agentmail.api_key.get_secret_value()
    if not api_key:
        logger.info("agentmail_webhook_skipped", reason="api_key not set")
        return

    url = _build_url(base_url, _AGENTMAIL_WEBHOOK_PATH)

    try:
        from agentmail import AgentMail  # noqa: PLC0415
    except ImportError:
        logger.warning("agentmail_sdk_not_installed")
        return

    def _sync_register() -> None:
        client = AgentMail(api_key=api_key)
        existing = client.webhooks.list(limit=100)
        for hook in existing.webhooks or []:
            if hook.url == url:
                logger.info(
                    "agentmail_webhook_exists",
                    webhook_id=hook.webhook_id,
                    url=url,
                )
                return
        created = client.webhooks.create(
            url=url,
            event_types=["message.received"],
        )
        logger.info(
            "agentmail_webhook_registered",
            webhook_id=created.webhook_id,
            url=url,
        )

    try:
        await asyncio.to_thread(_sync_register)
    except Exception as exc:
        logger.warning(
            "agentmail_webhook_registration_failed",
            error=str(exc),
            url=url,
        )
