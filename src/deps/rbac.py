"""RBAC v2 FastAPI dependency factories (RBV2.4).

Provides two dependency factories:

- :func:`require_system_permission` — gates on the system-tier permission using
  :func:`~fleetmule_core.rbac.system_role_service.has_system_permission`.
- :func:`require_carrier_permission` — resolves ``carrier_id`` from the URL
  path, verifies the carrier exists, then gates on the carrier-tier permission
  using :func:`~fleetmule_core.rbac.carrier_role_service.has_carrier_permission`.

Both functions leverage the per-request cache installed by
:mod:`src.middleware.rbac_cache` — no manual cache manipulation is required
here because the service functions already consult/populate the cache.
"""

from collections.abc import Callable

import structlog
from fastapi import HTTPException, Request, status
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.rbac.system_role_service import has_system_permission

from src.api.deps import AsyncSessionDep, CurrentUser

log = structlog.get_logger()


def require_system_permission(permission_key: str) -> Callable:
    """Return a FastAPI dependency that enforces a system-tier permission.

    The dependency reads :data:`~src.api.deps.CurrentUser` (already resolved by
    FastAPI DI) and calls
    :func:`~fleetmule_core.rbac.system_role_service.has_system_permission`.
    Raises :class:`fastapi.HTTPException` with status 403 if the check fails.

    Per-request cache: the service function consults the cache installed by
    :class:`~src.middleware.rbac_cache.RBACCacheMiddleware` — no extra work
    is needed here.

    Args:
        permission_key: The system permission key to enforce (e.g.
            ``"system.carriers.create"``).

    Returns:
        A FastAPI dependency callable that resolves to ``None`` on success.
    """

    async def _check(
        current_user: CurrentUser,
        db: AsyncSessionDep,
    ) -> None:
        allowed = await has_system_permission(db, current_user, permission_key)
        if not allowed:
            log.warning(
                "rbac.system_permission_denied",
                user_id=current_user.id,
                permission=permission_key,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permission denied",
            )

    return _check


def require_carrier_permission(permission_key: str) -> Callable:
    """Return a FastAPI dependency that enforces a carrier-tier permission.

    The dependency:
    1. Reads ``carrier_id`` from the URL path via :class:`fastapi.Path`.
    2. Verifies the carrier exists — raises 404 if not.
    3. Calls :func:`~fleetmule_core.rbac.carrier_role_service.has_carrier_permission`.
       Raises 403 if denied.

    Per-request cache: the service function consults the cache installed by
    :class:`~src.middleware.rbac_cache.RBACCacheMiddleware`.

    Args:
        permission_key: The carrier permission key to enforce (e.g.
            ``"drivers.create"``).

    Returns:
        A FastAPI dependency callable that resolves to ``None`` on success.
    """

    async def _check(
        current_user: CurrentUser,
        db: AsyncSessionDep,
        request: Request,
    ) -> None:
        # Resolve carrier id from path params — ``carrier_id`` is the sole
        # canonical param as of RBV2.7 (the /clients BC shim is removed).
        # Using Request.path_params avoids declaring a duplicate FastAPI
        # Path(...) parameter which would collide with the handler's own
        # declaration.
        path_params = request.path_params
        raw = path_params.get("carrier_id") or path_params.get("client_id")
        if raw is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="require_carrier_permission: no carrier_id or client_id in path",
            )
        try:
            resolved = int(raw)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid carrier id in path",
            ) from exc

        # Verify carrier exists (404 before any permission check).
        carrier = await Client.find(db, resolved)
        if carrier is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Carrier with id={resolved} not found",
            )

        # Admin bypass (RBAC v2 policy §3): super_admin and admin system
        # roles bypass all carrier-level permission checks.
        if current_user.role in (
            SystemRoleEnum.super_admin,
            SystemRoleEnum.admin,
        ):
            return

        allowed = await has_carrier_permission(
            db, current_user, resolved, permission_key
        )
        if not allowed:
            log.warning(
                "rbac.carrier_permission_denied",
                user_id=current_user.id,
                carrier_id=resolved,
                permission=permission_key,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permission denied",
            )

    return _check
