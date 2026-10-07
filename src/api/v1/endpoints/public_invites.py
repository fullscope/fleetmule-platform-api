"""The invitation link's page — no login, the token is the authority (ENG-1024).

Mounted at ``/public/invites``. ``GET /{token}`` says which carrier, which role
and for which address, and whether that address already has an account: if it
does, the page sends the visitor to sign in and accepts through
``POST /invites/{token}/accept``; if not, ``POST /{token}/accept-new`` creates
the account with the name and password the visitor chose and accepts with it.
No account is ever given a password here — an address with one is refused.

Every link that does not resolve — unknown, expired, used, withdrawn, its
inviter no longer able to grant the role, its carrier deleted — answers one 404
with one message, as ``public_portal_login`` does, so a guessed string learns
nothing about which links exist. The token is in the path, so the access log
redacts it (``_SECRET_PATH_SEGMENTS``).

Accepting as a new address returns no session: the page signs in through
``/auth/login`` with the password just chosen, so sign-in has one set of rules.

Deliberately untagged: the request body carries a password.
"""

from __future__ import annotations

from typing import Any

import fleetmule_core.services.carrier_invite_service as invite_service
import structlog
from fastapi import APIRouter, HTTPException, Path, Request, status

from src.api.deps import AsyncSessionDep
from src.api.v1.endpoints.auth import limiter
from src.api.v1.endpoints.member_invites import accepted_read
from src.core import security
from src.schemas.carrier_invite import (
    InviteAcceptedRead,
    InviteAcceptNew,
    InvitePreviewRead,
)
from src.settings import get_settings

router = APIRouter()
logger = structlog.get_logger()


@router.get(
    "/{token}",
    response_model=InvitePreviewRead,
    operation_id="get_carrier_invite",
)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_BINDER)
async def get_carrier_invite(
    request: Request,  # noqa: ARG001 — required by the rate limiter's key func
    db: AsyncSessionDep,
    token: str = Path(..., max_length=128),
) -> Any:
    """Which carrier and role this link offers, and to which address."""
    try:
        preview = await invite_service.describe_invite(db, token)
    except invite_service.InviteUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    return InvitePreviewRead(
        carrier_name=preview.carrier_name,
        role=preview.role_name,
        email=preview.email,
        account_exists=preview.account_exists,
        expires_at=preview.expires_at,
    )


@router.post(
    "/{token}/accept-new",
    response_model=InviteAcceptedRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="accept_carrier_invite_new_account",
)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def accept_carrier_invite_new_account(
    request: Request,  # noqa: ARG001 — required by the rate limiter's key func
    db: AsyncSessionDep,
    payload: InviteAcceptNew,
    token: str = Path(..., max_length=128),
) -> Any:
    """Create the invited address's account with the password chosen here,
    and join the carrier with it. Sign in with that password afterwards."""
    if not payload.first_name.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Enter your first name.",
        )
    try:
        security.validate_password_strength(payload.password)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    try:
        invite = await invite_service.accept_invite_as_new_user(
            db,
            token=token,
            first_name=payload.first_name,
            last_name=payload.last_name,
            hashed_password=security.get_password_hash(payload.password),
        )
    except invite_service.InviteNeedsSignIn as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except invite_service.InviteUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    read = await accepted_read(db, invite)
    user_id = invite.accepted_user_id
    await db.commit()
    logger.info("carrier_invite_account_created", user_id=user_id)
    return read
