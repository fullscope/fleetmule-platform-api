"""Telegram webhook registration.

Points the bot's ``setWebhook`` endpoint at our inbound Telegram URL.
Idempotent: skips when the current webhook URL already matches.
"""

from __future__ import annotations

import httpx
import structlog

from src.settings import Settings

logger = structlog.get_logger(__name__)

_TELEGRAM_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/telegram"
_TELEGRAM_API_BASE = "https://api.telegram.org"


def _build_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}{path}"


async def register_telegram_webhook(settings: Settings, base_url: str) -> None:
    token = settings.unifiedchat.telegram.bot_token.get_secret_value()
    if not token:
        logger.info("telegram_webhook_skipped", reason="bot_token not set")
        return

    url = _build_url(base_url, _TELEGRAM_WEBHOOK_PATH)
    secret = settings.unifiedchat.telegram.webhook_secret.get_secret_value() or None
    api_base = f"{_TELEGRAM_API_BASE}/bot{token}"

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            info_resp = await client.get(f"{api_base}/getWebhookInfo")
            info_resp.raise_for_status()
            current_url = (info_resp.json().get("result") or {}).get("url") or ""

            if current_url == url:
                logger.info("telegram_webhook_exists", url=url)
                return

            payload: dict[str, str] = {"url": url}
            if secret:
                payload["secret_token"] = secret
            set_resp = await client.post(f"{api_base}/setWebhook", data=payload)
            set_resp.raise_for_status()
            body = set_resp.json()
            if not body.get("ok"):
                logger.warning(
                    "telegram_webhook_registration_failed",
                    url=url,
                    response=body,
                )
                return
            logger.info(
                "telegram_webhook_registered",
                url=url,
                previous_url=current_url or None,
            )
    except Exception as exc:
        logger.warning(
            "telegram_webhook_registration_failed",
            error=str(exc),
            url=url,
        )
