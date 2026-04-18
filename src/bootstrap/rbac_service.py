"""Deprecated legacy RBAC shim.

Under RBAC v2 the authoritative system role is the denormalized
``users.system_role`` column, and carrier-tier roles live in
``user_carrier_roles``.  The legacy ``user_roles`` junction and
``roles`` / ``permissions`` tables remain in the schema but are no
longer read by the application.

This module keeps ``sync_user_role`` as a no-op callable so test
fixtures that still import it do not explode.  It will be removed
entirely in a follow-up once the test suite is migrated to assign
``User.role`` directly.
"""

from __future__ import annotations

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger()


async def sync_user_role(
    db: AsyncSession,  # noqa: ARG001  — kept for signature compat
    user_id: str | int,
    role_key: str,
) -> None:
    """No-op shim retained for legacy callers (test fixtures).

    Under RBAC v2 the user's system role is set directly on
    ``User.role`` (the denormalized ``users.system_role`` column).
    Callers should set it at creation time and skip this helper; it
    is kept only so unchanged imports do not break.
    """
    logger.debug(
        "sync_user_role.noop",
        user_id=user_id,
        role_key=role_key,
        note="RBAC v2: write users.system_role directly instead.",
    )
