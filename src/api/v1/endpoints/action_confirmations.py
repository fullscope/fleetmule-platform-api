"""REST endpoints for agent action confirmations.

Provides GET / confirm / cancel operations on pending action confirmations
created by AI agents (MVR, PSP, Clearinghouse, agreement send). The web chat
frontend calls these endpoints to surface Confirm/Cancel affordances and to
execute the underlying action once approved.

All endpoints are carrier-nested and gated on ``hiring.manage`` — the primary
permission required for actions that modify candidate screening state.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_agents.core.confirmation_store import (
    ConfirmationStatus,
    get_confirmation_store,
)
from fleetmule_core.exceptions import NotFound as DomainNotFound

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.action_confirmation import (
    ActionConfirmationResponse,
    CancelActionResponse,
    ConfirmActionResponse,
    DuplicateWarning,
)
from src.services.action_execution import execute_confirmed_action

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["action-confirmations", "mcp_exclude"])


def _build_confirmation_response(confirmation: Any) -> ActionConfirmationResponse:
    """Convert a PendingConfirmation to an ActionConfirmationResponse."""
    duplicate_warning: DuplicateWarning | None = None
    if confirmation.duplicate_warning:
        dw = confirmation.duplicate_warning
        duplicate_warning = DuplicateWarning(
            last_run_at=dw.get("last_run_at", ""),
            last_run_status=dw.get("last_run_status", ""),
            message=dw.get("message", ""),
        )

    return ActionConfirmationResponse(
        confirmation_id=confirmation.id,
        action_type=str(confirmation.action_type),
        summary=confirmation.summary,
        status=str(confirmation.status),
        duplicate_warning=duplicate_warning,
        expires_at=confirmation.expires_at.isoformat(),
        created_at=confirmation.created_at.isoformat(),
    )


def _raise_gone() -> None:
    raise HTTPException(
        status_code=status.HTTP_410_GONE,
        detail="This action has expired, please request it again.",
    )


@router.get(
    "/{confirmation_id}",
    response_model=ActionConfirmationResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def get_confirmation(
    confirmation_id: str,
    client: ClientDep,
    current_user: CurrentUser,
) -> ActionConfirmationResponse:
    """Retrieve a pending action confirmation by ID.

    Returns 404 when the confirmation does not exist and 410 Gone when it has
    expired or was already acted upon.  The confirmation's ``client_id`` must
    match the route's ``{client_id}`` to prevent cross-tenant leakage.
    """
    store = get_confirmation_store()
    confirmation = await store.get(confirmation_id)

    if confirmation is None:
        # get() returns None for both "not found" and "expired" — check status
        # via a direct dict lookup on the in-memory store's raw entry when
        # possible. For simplicity we treat None as either expired or missing.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Confirmation not found.",
        )

    # Validate tenant isolation
    if confirmation.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Confirmation not found.",
        )

    # If already confirmed or cancelled, return 410
    if confirmation.status in (
        ConfirmationStatus.confirmed,
        ConfirmationStatus.cancelled,
    ):
        _raise_gone()

    if confirmation.is_expired():
        _raise_gone()

    return _build_confirmation_response(confirmation)


@router.post(
    "/{confirmation_id}/confirm",
    response_model=ConfirmActionResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def confirm_action(
    confirmation_id: str,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> ConfirmActionResponse:
    """Confirm and execute a pending action.

    Validates the confirmation, marks it as confirmed in the store, then
    executes the underlying action (MVR, PSP, Clearinghouse, or agreement send).
    Returns 410 Gone when the confirmation has expired or does not exist.
    The confirmation's ``client_id`` must match the route's ``{client_id}``.
    """
    store = get_confirmation_store()
    confirmation = await store.get(confirmation_id)

    if confirmation is None:
        _raise_gone()

    # Validate tenant isolation
    if confirmation.client_id != client.id:
        _raise_gone()

    if confirmation.is_expired():
        _raise_gone()

    if confirmation.status in (
        ConfirmationStatus.confirmed,
        ConfirmationStatus.cancelled,
    ):
        _raise_gone()

    # Mark as confirmed in the store
    await store.confirm(confirmation_id)

    logger.info(
        "action_confirmation.confirmed",
        confirmation_id=confirmation_id,
        action_type=str(confirmation.action_type),
        client_id=client.id,
        user_id=current_user.id,
    )

    try:
        result_text = await execute_confirmed_action(
            db=db,
            user=current_user,
            confirmation=confirmation,
        )
    except DomainNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(
            "action_execution_failed",
            confirmation_id=str(confirmation_id),
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Action execution failed.",
        ) from exc

    return ConfirmActionResponse(
        confirmation_id=confirmation_id,
        action_type=str(confirmation.action_type),
        status="confirmed",
        result=result_text,
    )


@router.post(
    "/{confirmation_id}/cancel",
    response_model=CancelActionResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def cancel_action(
    confirmation_id: str,
    client: ClientDep,
    current_user: CurrentUser,
) -> CancelActionResponse:
    """Cancel a pending action confirmation.

    Returns 410 Gone when the confirmation has expired or does not exist.
    The confirmation's ``client_id`` must match the route's ``{client_id}``.
    """
    store = get_confirmation_store()
    confirmation = await store.get(confirmation_id)

    if confirmation is None:
        _raise_gone()

    # Validate tenant isolation
    if confirmation.client_id != client.id:
        _raise_gone()

    if confirmation.is_expired():
        _raise_gone()

    if confirmation.status in (
        ConfirmationStatus.confirmed,
        ConfirmationStatus.cancelled,
    ):
        _raise_gone()

    await store.cancel(confirmation_id)

    logger.info(
        "action_confirmation.cancelled",
        confirmation_id=confirmation_id,
        action_type=str(confirmation.action_type) if confirmation else "unknown",
        client_id=client.id,
        user_id=current_user.id,
    )

    return CancelActionResponse(
        confirmation_id=confirmation_id,
        status="cancelled",
    )
