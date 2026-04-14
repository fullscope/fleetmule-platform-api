from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from fleetmule_core.models.client import UserClientMembership
from fleetmule_core.models.user import User, UserRole
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.bootstrap.rbac_service import sync_user_role
from src.core.security import generate_password, get_password_hash
from src.schemas.client_users import ClientUserInvite, ClientUserRead

log = structlog.get_logger()

router = APIRouter()

# Roles allowed to invite users at the client level
INVITE_ALLOWED_ROLES = {
    UserRole.super_admin,
    UserRole.admin,
    UserRole.manager,
    UserRole.client,
}


@router.get("/", response_model=FleetPage[ClientUserRead])
async def list_client_users(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    include_admins: bool = False,
) -> Any:
    """List users who are members of this client.

    By default excludes admin/super_admin roles. Pass include_admins=true
    to include them (e.g. for task assignee selectors).
    """
    stmt = (
        select(User)
        .join(UserClientMembership, UserClientMembership.user_id == User.id)
        .where(
            UserClientMembership.client_id == client.id,
            User.is_active == True,  # noqa: E712
        )
    )
    if not include_admins:
        stmt = stmt.where(User.role.not_in([UserRole.super_admin, UserRole.admin]))

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={"created_at": User.created_at},
        default_column=User.created_at,
    )

    return await paginate(db, stmt)


@router.post(
    "/invite", response_model=ClientUserRead, status_code=status.HTTP_201_CREATED
)
async def invite_client_user(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    data: ClientUserInvite,
    background_tasks: BackgroundTasks,
) -> Any:
    """Invite a user (recruiter) to this client."""
    # Permission check: only specific roles can invite
    if current_user.role not in INVITE_ALLOWED_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to invite users",
        )

    # Check if user already exists
    result = await db.execute(select(User).where(User.email == data.email))
    existing_user = result.scalar_one_or_none()

    if existing_user:
        # Check if membership already exists
        membership_result = await db.execute(
            select(UserClientMembership).where(
                UserClientMembership.user_id == existing_user.id,
                UserClientMembership.client_id == client.id,
            )
        )
        if membership_result.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="User is already a member of this client",
            )

        # Create membership only
        membership = UserClientMembership(
            user_id=existing_user.id,
            client_id=client.id,
            access_scope="full",
        )
        db.add(membership)
        await db.commit()
        return existing_user
    else:
        # Create new user + membership
        raw_password = generate_password()
        hashed_pwd = get_password_hash(raw_password)
        user = User(
            email=data.email,
            first_name=data.first_name,
            last_name=data.last_name,
            role=data.role,
            hashed_password=hashed_pwd,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)

        await sync_user_role(db, user.id, user.role.value)

        # Create membership
        membership = UserClientMembership(
            user_id=user.id,
            client_id=client.id,
            access_scope="full",
        )
        db.add(membership)
        await db.commit()

        # Send invite email in background
        async def _send_invite() -> None:
            try:
                from fleetmule_core.integrations.email import get_email_service

                get_email_service().send_user_invite(
                    to_email=user.email,
                    first_name=user.first_name,
                    temporary_password=raw_password,
                )
            except Exception:
                log.exception("client_user_invite_email_failed", user_id=user.id)

        background_tasks.add_task(_send_invite)
        await db.refresh(user)
        return user
