"""Forward-compatible idempotency_key support for email service calls.

fleetmule-core >= 0.3.0 adds ``idempotency_key`` to all ``EmailService``
domain helpers.  For callers that need to work against both v0.2.x (no
param) and v0.3.x+ (param present), this module provides a small shim
that detects support once at import time and returns either the kwarg
dict or an empty dict.

Usage::

    from src.utils.email_compat import idem_kwargs

    email_service.send_user_invite(
        to_email=user.email,
        first_name=user.first_name,
        temporary_password=raw_password,
        **idem_kwargs(f"admin:invite:{user.id}"),
    )

Once the pinned fleetmule-core version is >= 0.3.0, delete this file
and pass ``idempotency_key=`` directly.
"""

from __future__ import annotations

import inspect

import structlog

logger = structlog.get_logger(__name__)


def _check_support() -> bool:
    try:
        from fleetmule_core.integrations.email import get_email_service

        sig = inspect.signature(get_email_service().send_user_invite)
        return "idempotency_key" in sig.parameters
    except Exception:
        logger.debug("email_compat_check_error", exc_info=True)
        return False


_SUPPORTS_IDEM: bool = _check_support()


def idem_kwargs(key: str) -> dict[str, str]:
    """Return ``{idempotency_key: key}`` if supported, else ``{}``."""
    if _SUPPORTS_IDEM:
        return {"idempotency_key": key}
    return {}
