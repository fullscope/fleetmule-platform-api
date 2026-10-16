"""The password-reset email: a single-use link, never a password.

Two routes send it: ``POST /auth/forgot-password``, for someone who asked, and
``POST /admin/users/{id}/reset-password``, for someone an admin reset. Both
mint the same token, so the link lives ``PASSWORD_RESET_TOKEN_EXPIRE_MINUTES``
and stops working once a password is set through it (its ``pwh`` fingerprint
no longer matches the stored hash).
"""

from __future__ import annotations

import hashlib
import html
import urllib.parse

import structlog

from src.settings import get_settings

logger = structlog.get_logger(__name__)


def _reset_url(token: str) -> str:
    return (
        f"{get_settings().FRONTEND_BASE_URL}/reset-password"
        f"?token={urllib.parse.quote(token, safe='')}"
    )


def _email_html(first_name: str | None, url: str, *, by_admin: bool) -> str:
    safe_first_name = html.escape(first_name or "there")
    safe_url = html.escape(url)
    minutes = get_settings().PASSWORD_RESET_TOKEN_EXPIRE_MINUTES
    if by_admin:
        intro = (
            "A Fleetmule administrator reset the password on your account, so "
            "your old password no longer works. Click the button below to "
            "choose a new one."
        )
        outro = (
            "If the link expires, use “Forgot password” on the sign-in page to "
            "get a new one."
        )
    else:
        intro = (
            "We received a request to reset the password on your Fleetmule "
            "account. Click the button below to choose a new password."
        )
        outro = (
            "If you did not request a password reset you can safely ignore this "
            "email — your password will not change."
        )
    return f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"></head>
<body style="font-family:Arial,sans-serif;color:#333;max-width:600px;margin:0 auto;">
  <div style="padding:32px 24px;">
    <p style="margin:0 0 16px;">Hello {safe_first_name},</p>
    <p style="margin:0 0 16px;">
      {intro} This link is valid for {minutes} minutes and can only be used
      once.
    </p>
    <div style="text-align:center;margin:32px 0;">
      <a href="{safe_url}"
         style="display:inline-block;background:#2563eb;color:#ffffff;
                text-decoration:none;padding:14px 28px;border-radius:8px;
                font-size:15px;font-weight:600;">
        Reset your password
      </a>
    </div>
    <p style="margin:0 0 16px;color:#4a5568;font-size:13px;">
      {outro}
    </p>
    <p style="margin:0 0 4px;">Best,</p>
    <p style="margin:0;font-weight:600;">The Fleetmule Team</p>
  </div>
</body>
</html>"""


def send_password_reset_email(
    *,
    user_id: int,
    to: str,
    first_name: str | None,
    token: str,
    by_admin: bool,
) -> None:
    """Send the reset email. Runs as a background task, so takes plain values."""
    from fleetmule_core.integrations.email import get_email_service

    try:
        # Each call mints a brand-new token (embeds its own `exp`), so this
        # key is effectively unique per request — it exists to stop
        # `resend_send_missing_idempotency_key` from firing here, not to
        # dedupe retries (there is nothing stable to dedupe on: a resend on
        # retry is the intended behavior for "forgot password").
        token_fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
        get_email_service().send_notification_email(
            to=to,
            subject=(
                "Your Fleetmule password was reset"
                if by_admin
                else "Reset your Fleetmule password"
            ),
            html=_email_html(first_name, _reset_url(token), by_admin=by_admin),
            idempotency_key=f"pwreset:{user_id}:{token_fingerprint}",
            # Account-recovery mail never carries List-Unsubscribe.
            unsubscribable=False,
        )
        logger.info("password_reset_email_sent", user_id=user_id, by_admin=by_admin)
    except Exception as exc:
        # The caller has already answered. The type only: provider errors
        # quote the recipient.
        logger.error(
            "password_reset_email_failed",
            user_id=user_id,
            by_admin=by_admin,
            error_type=type(exc).__name__,
        )
