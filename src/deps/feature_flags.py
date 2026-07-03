"""Feature-flag FastAPI dependencies.

Lightweight dependencies that gate routers on env-var feature flags.  Raising
HTTP 404 (rather than 403/503) keeps disabled features invisible to clients so
the feature appears to not exist, matching the pattern used by
``require_chat_enabled`` in ``src/routes/chat.py``.
"""

from fastapi import HTTPException, status

import src.settings as _settings_module


def require_unifiedchat_enabled() -> None:
    """Raise 404 when APP_UNIFIEDCHAT_ENABLED=False.

    Applied as a router-level dependency on every UnifiedChat route so the
    whole feature (REST endpoints, WebSocket, webhooks) can be toggled off
    without removing the routes from the app (keeps route registration stable
    for tests that mount individual routers).
    """
    if not _settings_module.get_settings().UNIFIEDCHAT_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="UnifiedChat feature is not enabled",
        )


def require_password_reset_enabled() -> None:
    """Raise 404 when APP_PASSWORD_RESET_ENABLED=False.

    Gates the self-service forgot-password flow (POST /auth/forgot-password
    and POST /auth/reset-password) so the feature can be dark-launched.
    """
    if not _settings_module.get_settings().PASSWORD_RESET_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Password reset is not enabled",
        )
