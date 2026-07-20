"""Auto-register the Stripe subscription webhook endpoint on server startup.

Idempotent + best-effort: finds a webhook endpoint already pointing at our
``/webhooks/stripe`` URL and skips creation; otherwise creates it with the
events our handler processes.  Never blocks startup.

Runs only when Stripe is configured **and** a public API base URL is set
(``APP_API_BASE_URL``) — Stripe cannot reach a localhost URL, so in local dev you
still use ``stripe listen`` (which manages its own endpoint + secret).

Because Stripe returns a webhook's signing secret only at creation time, a
freshly-created endpoint's secret is captured in-memory for this process. For
durability across restarts set ``APP_STRIPE__WEBHOOK_SECRET`` to that value.
"""

from __future__ import annotations

import asyncio

import structlog
from fleetmule_core.integrations.stripe import get_stripe_service

from src.settings import get_settings

logger = structlog.get_logger()

WEBHOOK_PATH = "/api/v1/webhooks/stripe"

# The events our webhook handler (src/services/subscription_webhook.py) processes.
WEBHOOK_EVENTS = [
    "checkout.session.completed",
    "invoice.payment_succeeded",
    "invoice.payment_failed",
    "customer.subscription.updated",
    "customer.subscription.deleted",
]


def _is_public(base_url: str) -> bool:
    """True when *base_url* looks publicly reachable (not localhost)."""
    if not base_url:
        return False
    lowered = base_url.lower()
    return not (
        lowered.startswith("http://localhost")
        or lowered.startswith("https://localhost")
        or "://127.0.0.1" in lowered
        or "://0.0.0.0" in lowered
    )


async def ensure_stripe_webhook_registered() -> None:
    """Ensure a Stripe webhook endpoint exists for this deployment (best-effort)."""
    settings = get_settings()
    svc = get_stripe_service()

    if not svc.configured:
        logger.info(
            "stripe_webhook_autoregister_skipped", reason="stripe_not_configured"
        )
        return

    base = (settings.API_BASE_URL or "").rstrip("/")
    if not _is_public(base):
        logger.info(
            "stripe_webhook_autoregister_skipped",
            reason="no_public_api_base_url",
            hint="Set APP_API_BASE_URL to a public https URL, or use `stripe listen` in dev.",
        )
        return

    url = f"{base}{WEBHOOK_PATH}"
    try:
        result = await asyncio.to_thread(
            svc.ensure_webhook_endpoint, url=url, enabled_events=WEBHOOK_EVENTS
        )
    except Exception:
        logger.warning("stripe_webhook_autoregister_failed", url=url, exc_info=True)
        return

    if result.get("created"):
        secret = result.get("secret")
        if secret:
            svc.set_webhook_secret(secret)
        logger.info(
            "stripe_webhook_endpoint_registered",
            endpoint_id=result.get("id"),
            url=url,
            captured_secret=bool(secret),
            hint="Set APP_STRIPE__WEBHOOK_SECRET to the created secret to persist across restarts.",
        )
    elif result.get("updated"):
        logger.info(
            "stripe_webhook_events_updated", endpoint_id=result.get("id"), url=url
        )
    else:
        logger.info(
            "stripe_webhook_already_registered",
            endpoint_id=result.get("id"),
            url=url,
        )

    if not svc.webhook_secret_configured:
        logger.warning(
            "stripe_webhook_secret_missing",
            hint=(
                "A webhook endpoint exists but no signing secret is configured "
                "(Stripe only returns it at creation). Set APP_STRIPE__WEBHOOK_SECRET, "
                "or delete the endpoint in the dashboard to have it auto-recreated."
            ),
        )
