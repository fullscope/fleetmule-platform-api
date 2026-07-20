"""UnifiedChat inbound-email webhook registration (AgentMail / Resend).

Creates a provider webhook subscription pointing at our inbound email
endpoint, or leaves it alone if one already exists with the same URL.
"""

from __future__ import annotations

import asyncio

import structlog

from src.settings import Settings

logger = structlog.get_logger(__name__)

_AGENTMAIL_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/agentmail"
_RESEND_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/resend"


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


async def register_resend_webhook(settings: Settings, base_url: str) -> None:
    """Ensure a Resend ``email.received`` webhook points at our endpoint.

    Best-effort: Resend inbound email additionally requires the receiving
    domain's MX records to point at Resend (configured out-of-band in the
    Resend dashboard). The Svix signing secret returned on creation is
    logged so the operator can set ``APP_UNIFIEDCHAT__RESEND__WEBHOOK_SECRET``.
    """
    api_key = settings.unifiedchat.resend.api_key.get_secret_value()
    if not api_key:
        logger.info("resend_webhook_skipped", reason="api_key not set")
        return

    url = _build_url(base_url, _RESEND_WEBHOOK_PATH)

    try:
        import resend  # noqa: PLC0415
    except ImportError:
        logger.warning("resend_sdk_not_installed")
        return

    def _sync_register() -> None:
        resend.api_key = api_key
        existing = resend.Webhooks.list()
        hooks = existing.get("data", []) if isinstance(existing, dict) else []
        for hook in hooks:
            if hook.get("endpoint") == url:
                logger.info("resend_webhook_exists", id=hook.get("id"), url=url)
                return
        created = resend.Webhooks.create(
            {"endpoint": url, "events": ["email.received"]}
        )
        logger.info(
            "resend_webhook_registered",
            id=created.get("id") if isinstance(created, dict) else None,
            url=url,
            signing_secret_hint=(
                "set APP_UNIFIEDCHAT__RESEND__WEBHOOK_SECRET from the returned "
                "signing secret / Resend dashboard"
            ),
        )

    try:
        await asyncio.to_thread(_sync_register)
    except Exception as exc:
        logger.warning(
            "resend_webhook_registration_failed",
            error=str(exc),
            url=url,
        )


async def deregister_agentmail_webhook(settings: Settings, base_url: str) -> None:
    """Delete our AgentMail inbound webhook when AgentMail is not the active
    email provider.

    Called when ``email_provider`` is not ``agentmail`` but an AgentMail API
    key is still configured, so the stale webhook stops delivering. Matches the
    exact endpoint URL (``base_url`` + our path) so only the webhook this
    deployment registered is removed. No-op without an API key or SDK.
    Best-effort: failures are logged.
    """
    api_key = settings.unifiedchat.agentmail.api_key.get_secret_value()
    if not api_key:
        return

    url = _build_url(base_url, _AGENTMAIL_WEBHOOK_PATH)

    try:
        from agentmail import AgentMail  # noqa: PLC0415
    except ImportError:
        logger.warning("agentmail_sdk_not_installed")
        return

    def _sync_deregister() -> None:
        client = AgentMail(api_key=api_key)
        existing = client.webhooks.list(limit=100)
        for hook in existing.webhooks or []:
            if hook.url == url:
                client.webhooks.delete(webhook_id=hook.webhook_id)
                logger.info(
                    "agentmail_webhook_deleted",
                    webhook_id=hook.webhook_id,
                    url=url,
                )

    try:
        await asyncio.to_thread(_sync_deregister)
    except Exception as exc:
        logger.warning("agentmail_webhook_deletion_failed", error=str(exc), url=url)


async def deregister_resend_webhook(settings: Settings, base_url: str) -> None:
    """Delete our Resend inbound webhook when Resend is not the active email
    provider.

    Called when ``email_provider`` is not ``resend`` but a Resend API key is
    still configured, so the stale webhook stops delivering. Matches the exact
    endpoint URL (``base_url`` + our path) so only the webhook this deployment
    registered is removed. No-op without an API key or SDK. Best-effort:
    failures are logged.
    """
    api_key = settings.unifiedchat.resend.api_key.get_secret_value()
    if not api_key:
        return

    url = _build_url(base_url, _RESEND_WEBHOOK_PATH)

    try:
        import resend  # noqa: PLC0415
    except ImportError:
        logger.warning("resend_sdk_not_installed")
        return

    def _sync_deregister() -> None:
        resend.api_key = api_key
        existing = resend.Webhooks.list()
        hooks = existing.get("data", []) if isinstance(existing, dict) else []
        for hook in hooks:
            if hook.get("endpoint") == url:
                resend.Webhooks.remove(webhook_id=hook.get("id"))
                logger.info(
                    "resend_webhook_deleted",
                    id=hook.get("id"),
                    url=url,
                )

    try:
        await asyncio.to_thread(_sync_deregister)
    except Exception as exc:
        logger.warning("resend_webhook_deletion_failed", error=str(exc), url=url)
