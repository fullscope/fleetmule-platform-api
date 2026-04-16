from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.rbac import Role, UserRoleAssignment
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.services import user_service
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.bootstrap.rbac_service import sync_user_role
from src.core.security import generate_password, get_password_hash
from src.schemas.client_users import ClientUserInvite, ClientUserRead

log = structlog.get_logger()

router = APIRouter()

# Non-admin role keys allowed to invite users at the client level (admins always allowed)
_NON_ADMIN_INVITE_ALLOWED_ROLE_KEYS = {"manager", "client"}


async def _build_client_user_read(db: AsyncSession, user: User) -> ClientUserRead:
    """Build a ClientUserRead response enriched with junction-read role fields.

    RBV2.7: user_service.get_user_role_keys now returns the system role key
    from users.system_role rather than the legacy junction table.  The
    ClientUserRead.role field still expects a UserRole enum value, so we
    attempt to coerce the system role key and fall back to None when the
    key is not a valid legacy UserRole (e.g. "user").
    """
    role_keys = await user_service.get_user_role_keys(db, user)
    sorted_roles = sorted(role_keys)
    is_admin = bool({"admin", "super_admin"} & role_keys)
    u_dict = user.model_dump()
    u_dict["roles"] = sorted_roles
    u_dict["is_admin"] = is_admin
    # Always reset role to None first — avoids propagating a SystemRoleEnum
    # instance that ClientUserRead cannot validate.
    u_dict["role"] = None
    if sorted_roles:
        try:
            u_dict["role"] = UserRole(sorted_roles[0])
        except ValueError:
            u_dict["role"] = None
    return ClientUserRead(**u_dict)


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
        # DP.7b: exclude users who have admin/super_admin in the junction table.
        # Use a plain subquery (not scalar_subquery) so multiple admin rows are allowed.
        admin_user_ids = (
            select(UserRoleAssignment.user_id)
            .join(Role, Role.id == UserRoleAssignment.role_id)
            .where(Role.key.in_(["admin", "super_admin"]))
        )
        stmt = stmt.where(User.id.not_in(admin_user_ids))

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={"created_at": User.created_at},
        default_column=User.created_at,
    )

    async def transform(items: list) -> list:
        # DP.7b: resolve roles from junction in one batch query; inject into response.
        user_ids = [u.id for u in items]
        role_map: dict[int, list[str]] = {}
        if user_ids:
            role_rows = await db.execute(
                select(UserRoleAssignment.user_id, Role.key)
                .join(Role, Role.id == UserRoleAssignment.role_id)
                .where(UserRoleAssignment.user_id.in_(user_ids))
            )
            for uid, rkey in role_rows.all():
                role_map.setdefault(uid, []).append(rkey)

        ret = []
        for u in items:
            u_dict = u.model_dump()
            user_roles = sorted(role_map.get(u.id, []))
            u_dict["roles"] = user_roles
            u_dict["is_admin"] = bool({"admin", "super_admin"} & set(user_roles))
            # Always reset role to None first — avoids propagating a SystemRoleEnum
            # instance that ClientUserRead cannot validate.
            u_dict["role"] = None
            if user_roles:
                try:
                    u_dict["role"] = UserRole(user_roles[0])
                except ValueError:
                    u_dict["role"] = None
            ret.append(ClientUserRead(**u_dict))
        return ret

    return await paginate(db, stmt, transformer=transform)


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
    # Permission check: admins always allowed; otherwise check specific non-admin roles.
    # DP.7b: read roles from the junction table.
    caller_role_keys = await user_service.get_user_role_keys(db, current_user)
    caller_is_admin = bool(caller_role_keys & {"admin", "super_admin"})
    caller_has_invite_role = bool(
        caller_role_keys & _NON_ADMIN_INVITE_ALLOWED_ROLE_KEYS
    )
    if not caller_is_admin and not caller_has_invite_role:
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
        # DP.7b: inject junction-read role fields into response.
        return await _build_client_user_read(db, existing_user)
    else:
        # Create new user + membership
        raw_password = generate_password()
        hashed_pwd = get_password_hash(raw_password)
        # DP.7a stop-write invariant: do NOT set users.role on the constructor.
        # The role is recorded via sync_user_role() into the UserRoleAssignment
        # junction table below. Once DP.7c drops the column, this constructor
        # would error if `role=...` were passed.
        user = User(
            email=data.email,
            first_name=data.first_name,
            last_name=data.last_name,
            hashed_password=hashed_pwd,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)

        # C1: use data.role (the input) — post-DP.7c, user.role may be None.
        await sync_user_role(db, user.id, data.role.value)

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

                from src.utils.email_compat import idem_kwargs

                get_email_service().send_user_invite(
                    to_email=user.email,
                    first_name=user.first_name,
                    temporary_password=raw_password,
                    **idem_kwargs(f"client_user:invite:{client.id}:user:{user.id}"),
                )
            except Exception:
                log.exception("client_user_invite_email_failed", user_id=user.id)

        background_tasks.add_task(_send_invite)
        await db.refresh(user)
        # DP.7b: inject junction-read role fields into response.
        return await _build_client_user_read(db, user)
