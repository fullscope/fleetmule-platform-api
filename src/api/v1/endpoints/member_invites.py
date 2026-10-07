"""Invitations to a carrier: sending, listing, withdrawing, accepting (ENG-1024).

Inviting used to act at once — an existing account got the role with nothing
sent to them and the response named them; a new address got an account and a
temporary password by email that never expired. Now both invite routes
(``carriers.invite_member`` and ``client_users.invite_client_user``) go through
:func:`send_invite`: fleetmule-core's ``carrier_invite_service`` stores the
invite, and the person gets a single-use link to ``/invite/{token}`` on the web
app. Nothing happens to anyone's account until they open it.

Two routers here, both untagged — granting access is a person's decision, and
the agent acts as the signed-in user, so the missing ``agent:*`` tag is the only
thing that can keep it off these:

* ``router`` — the carrier's open invites: list, withdraw, resend. Mounted at
  ``/carriers/{carrier_id}/members/invites``.
* ``accept_router`` — ``POST /invites/{token}/accept``, for an account signed
  in as the invited address. The token is in the path, so the access log
  redacts it (``_SECRET_PATH_SEGMENTS``).

An address with no account accepts on the public page instead
(``public_invites``).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import fleetmule_core.services.carrier_invite_service as invite_service
import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, status
from fleetmule_core.exceptions import Conflict, ValidationError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_invite import INVITE_TTL_DAYS, CarrierInvite
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import User
from fleetmule_core.rbac.errors import PermissionDenied, RoleNotFound
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import AsyncSessionDep, CarrierDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.carrier_invite import CarrierInviteRead, InviteAcceptedRead
from src.settings import get_settings

log = structlog.get_logger()

router = APIRouter()
accept_router = APIRouter()


def role_label(role_name: str) -> str:
    """``fleet_manager`` → ``Fleet Manager``, for the email's sentence."""
    return role_name.replace("_", " ").title()


def invite_read(invite: CarrierInvite, role_name: str) -> CarrierInviteRead:
    expires_at = invite.expires_at
    if expires_at.tzinfo is None:  # SQLite read-back; stored as UTC
        expires_at = expires_at.replace(tzinfo=UTC)
    return CarrierInviteRead(
        id=invite.id,
        email=invite.email,
        role=role_name,
        status="expired" if expires_at <= datetime.now(UTC) else "pending",
        expires_at=expires_at,
        created_at=invite.created_at,
    )


def _accept_url(token: str) -> str:
    base = (get_settings().FRONTEND_BASE_URL or "").rstrip("/")
    return f"{base}/invite/{token}"


def _inviter_name(user: User) -> str | None:
    name = " ".join(p for p in (user.first_name, user.last_name) if p).strip()
    return name or None


async def accepted_read(db: AsyncSession, invite: CarrierInvite) -> InviteAcceptedRead:
    """What joining told the page: the carrier to open, and as what."""
    carrier = await Client.find(db, invite.carrier_id)
    role = await CarrierRole.find(db, invite.carrier_role_id)
    return InviteAcceptedRead(
        carrier_id=invite.carrier_id,
        carrier_name=carrier.name if carrier else "",
        role=role.name if role else "",
    )


async def send_invite(
    db: AsyncSession,
    *,
    carrier: Client,
    email: str,
    role_name: str,
    inviter: User,
    background_tasks: BackgroundTasks,
) -> CarrierInviteRead:
    """Store an invite, commit it, and email its link after the response.

    The answer is the same whether or not the address has an account. A
    refusal is the request's: 403 for a role the inviter may not give (naming
    the permissions they lack), 409 for someone already a member, 422 for an
    unknown role, 400 for the owner's, Molly's or a service account.
    """
    # Ids into locals before the write: after a failed flush every ORM
    # attribute is a reload, and the handler below would raise reading one.
    carrier_id = carrier.id
    carrier_name = carrier.name
    inviter_name = _inviter_name(inviter)
    try:
        invite, token = await invite_service.create_invite(
            db, carrier=carrier, email=email, role_name=role_name, inviter=inviter
        )
        invite_id = invite.id
        address = invite.email
        token_fingerprint = invite.token_hash[:16]
        read = invite_read(invite, role_name)
        await db.commit()
    except RoleNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except PermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)
        ) from exc
    except Conflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        log.exception("carrier_invite_failed", carrier_id=carrier_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to invite user. Please try again or contact support.",
        ) from exc

    url = _accept_url(token)

    def _send() -> None:
        try:
            from fleetmule_core.integrations.email import get_email_service

            get_email_service().send_carrier_invite(
                to_email=address,
                carrier_name=carrier_name,
                inviter_name=inviter_name,
                role_label=role_label(role_name),
                accept_url=url,
                valid_days=INVITE_TTL_DAYS,
                # One per token: a resend mints a new one and is a new email.
                idempotency_key=f"carrier:invite:{invite_id}:{token_fingerprint}",
            )
        except Exception:
            log.exception(
                "carrier_invite_email_failed",
                carrier_id=carrier_id,
                invite_id=invite_id,
            )

    background_tasks.add_task(_send)
    log.info("carrier_invite_sent", carrier_id=carrier_id, invite_id=invite_id)
    return read


@router.get(
    "",
    response_model=list[CarrierInviteRead],
    dependencies=[Depends(require_carrier_permission("members.invite"))],
    operation_id="list_member_invites",
)
async def list_member_invites(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
) -> Any:
    """The carrier's invitations nobody has accepted or withdrawn, newest
    first, expired ones included so they can be resent."""
    rows = await invite_service.list_open_invites(db, carrier.id)
    return [invite_read(invite, role_name) for invite, role_name in rows]


async def _open_invite_or_404(
    db: AsyncSession, carrier_id: int, invite_id: int
) -> tuple[CarrierInvite, str]:
    for invite, role_name in await invite_service.list_open_invites(db, carrier_id):
        if invite.id == invite_id:
            return invite, role_name
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")


@router.delete(
    "/{invite_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("members.invite"))],
    operation_id="revoke_member_invite",
)
async def revoke_member_invite(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
    invite_id: int = Path(...),
) -> None:
    """Withdraw an invitation, so its link stops working."""
    try:
        await invite_service.revoke_invite(
            db, carrier_id=carrier.id, invite_id=invite_id
        )
    except invite_service.InviteUnavailable:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Not found"
        ) from None
    await db.commit()


@router.post(
    "/{invite_id}/resend",
    response_model=CarrierInviteRead,
    dependencies=[Depends(require_carrier_permission("members.invite"))],
    operation_id="resend_member_invite",
)
async def resend_member_invite(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
    background_tasks: BackgroundTasks,
    invite_id: int = Path(...),
) -> Any:
    """Send the invitation again with a fresh link and seven more days.

    The earlier link stops working. It is sent under the caller's authority,
    so a role the caller may not give is refused as a new invite would be.
    """
    invite, role_name = await _open_invite_or_404(db, carrier.id, invite_id)
    return await send_invite(
        db,
        carrier=carrier,
        email=invite.email,
        role_name=role_name,
        inviter=current_user,
        background_tasks=background_tasks,
    )


@accept_router.post(
    "/{token}/accept",
    response_model=InviteAcceptedRead,
    operation_id="accept_carrier_invite",
)
async def accept_carrier_invite(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    token: str = Path(..., max_length=128),
) -> Any:
    """Join the carrier the invitation is for, signed in as its address."""
    try:
        invite = await invite_service.accept_invite(db, token=token, user=current_user)
    except invite_service.InviteForAnotherAccount as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)
        ) from exc
    except invite_service.InviteUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    read = await accepted_read(db, invite)
    await db.commit()
    return read
