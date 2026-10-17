"""Celery task: tell an account's owner a Telegram account was linked (ENG-1031).

The connect link is a bearer secret: whoever opens it first is linked, and
Molly then answers that Telegram account as the account's owner. Settings
shows who linked, but only to someone who looks, so the owner is also emailed
at the one address only they hold, with the way to undo it.

fleetmule-core queues this by name from ``consume_telegram_link_token`` once
the link commits (``dispatch.TELEGRAM_LINKED_NOTICE_TASK_NAME``). The link is
made by the Telegram bot, which has no mail of its own, so the send is here.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime

import structlog

from src.settings import settings
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

TASK_NAME = "src.workers.tasks.account_notices.send_telegram_linked_notice"


@app.task(
    name=TASK_NAME,
    # Only the send can fail transiently, and the provider's idempotency key
    # makes a retried send one email.
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=3,
)
def send_telegram_linked_notice(user_id: int, linked_at: str) -> dict:
    return run_async(_send(user_id, linked_at))


async def _send(user_id: int, linked_at: str) -> dict:
    from fleetmule_core.integrations.email import get_email_service
    from fleetmule_core.models.user import User

    async with get_async_db() as db:
        user = await User.find(db, user_id)

    if user is None or getattr(user, "is_service", False) or not user.email:
        return {"status": "no_recipient"}

    # Sent only while the stored link is still the one queued: a notice that
    # arrives after a re-link or a disconnect would describe an account that is
    # no longer attached.
    stored = getattr(user, "telegram_linked_at", None)
    if stored is None or _as_utc(stored) != _as_utc(datetime.fromisoformat(linked_at)):
        logger.info("telegram_linked_notice_superseded", user_id=user_id)
        return {"status": "superseded"}

    get_email_service().send_notification_email(
        to=user.email,
        subject="Telegram was connected to your Fleetmule account",
        html=_notice_html(
            first_name=user.first_name,
            telegram_username=getattr(user, "telegram_username", None),
            linked_at=_as_utc(stored),
        ),
        idempotency_key=f"tglink:{user_id}:{linked_at}",
        # Security mail: an owner who unsubscribed from notifications still
        # gets told their account was linked.
        unsubscribable=False,
    )
    logger.info("telegram_linked_notice_sent", user_id=user_id)
    return {"status": "sent"}


def _as_utc(value: datetime) -> datetime:
    """A naive instant read as the UTC it was stored as (SQLite read-back)."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _notice_html(
    *, first_name: str | None, telegram_username: str | None, linked_at: datetime
) -> str:
    who = (
        f"The Telegram account <strong>@{html.escape(telegram_username)}</strong>"
        if telegram_username
        else "A Telegram account with no username"
    )
    at = linked_at.astimezone(UTC)
    when = f"{at:%B} {at.day}, {at:%Y} at {at:%H:%M} UTC"
    settings_url = html.escape(f"{settings.FRONTEND_BASE_URL}/settings/integrations")
    return f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"></head>
<body style="font-family:Arial,sans-serif;color:#333;max-width:600px;margin:0 auto;">
  <div style="padding:32px 24px;">
    <p style="margin:0 0 16px;">Hello {html.escape(first_name or "there")},</p>
    <p style="margin:0 0 16px;">
      {who} was connected to your Fleetmule account on {when}. Molly answers
      messages from it as you.
    </p>
    <p style="margin:0 0 16px;">
      If this wasn't you, disconnect it in Settings now: whoever opened your
      connection link can message Molly as you until you do.
    </p>
    <div style="text-align:center;margin:32px 0;">
      <a href="{settings_url}"
         style="display:inline-block;background:#2563eb;color:#ffffff;
                text-decoration:none;padding:14px 28px;border-radius:8px;
                font-size:15px;font-weight:600;">
        Review connected accounts
      </a>
    </div>
    <p style="margin:0 0 4px;">Best,</p>
    <p style="margin:0;font-weight:600;">The Fleetmule Team</p>
  </div>
</body>
</html>"""
