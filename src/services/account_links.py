"""The link an account made for someone is opened with (ENG-1026).

An account an admin creates, or one whose emailed temporary password has been
switched off, gets a link to choose a password — never a password. The link is
the forgot-password flow's own token (``/reset-password``), valid for as long
as an invitation, and single-use the same way: it stops working once a
password is set.
"""

from __future__ import annotations

import hashlib
import secrets
import urllib.parse
from datetime import timedelta

from fleetmule_core.models.carrier_invite import INVITE_TTL_DAYS
from fleetmule_core.models.user import User

from src.core import security
from src.settings import get_settings

SET_PASSWORD_LINK_TTL = timedelta(days=INVITE_TTL_DAYS)


def unusable_password_hash() -> str:
    """A hash no password anyone knows signs in with.

    Stored where an account has no chosen password yet: unlike NULL, it keeps
    forgot-password open to the account and gives the link's fingerprint
    something to rotate away from.
    """
    return security.get_password_hash(secrets.token_urlsafe(48))


def set_password_url(user: User) -> str:
    token = security.create_password_reset_token(
        user_id=user.id,
        hashed_password=user.hashed_password,
        expires_delta=SET_PASSWORD_LINK_TTL,
    )
    base = (get_settings().FRONTEND_BASE_URL or "").rstrip("/")
    return f"{base}/reset-password?token={urllib.parse.quote(token, safe='')}"


def send_set_password_link(*, email: str, first_name: str | None, url: str) -> None:
    """Email *url*; raises what the email service raises.

    Takes plain values rather than the ``User`` so a background task does not
    read a detached instance after the request's session has closed.
    """
    from fleetmule_core.integrations.email import get_email_service

    fingerprint = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    get_email_service().send_set_password_link(
        to_email=email,
        first_name=first_name,
        set_password_url=url,
        valid_days=INVITE_TTL_DAYS,
        idempotency_key=f"setpw:{fingerprint}",
    )
