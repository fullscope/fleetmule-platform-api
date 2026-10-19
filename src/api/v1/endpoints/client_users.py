from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, status
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.endpoints.member_invites import send_invite
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import (
    not_service_account,
    require_carrier_permission,
)
from src.schemas.carrier_invite import CarrierInviteRead
from src.schemas.client_users import ClientUserInvite, ClientUserRead

log = structlog.get_logger()

_OWNER_ROLE_NAME = "carrier_owner"
_OWNER_ROLE_ASSIGN_MESSAGE = (
    "The Owner role can't be assigned here. Use “Transfer Ownership” in "
    "the carrier's Advanced settings to change who owns this carrier."
)

router = APIRouter()

_ADMIN_SYSTEM_ROLES = (SystemRoleEnum.super_admin, SystemRoleEnum.admin)


async def _carrier_roles_for(
    db: AsyncSession, user_id: int, carrier_id: int
) -> list[str]:
    """Return the carrier-tier role names held by ``user_id`` for ``carrier_id``."""
    stmt = (
        select(CarrierRole.name)
        .join(UserCarrierRole, UserCarrierRole.carrier_role_id == CarrierRole.id)
        .where(
            UserCarrierRole.user_id == user_id,
            UserCarrierRole.carrier_id == carrier_id,
        )
    )
    result = await db.execute(stmt)
    return sorted(result.scalars().all())


async def _build_client_user_read(
    db: AsyncSession, user: User, carrier_id: int
) -> ClientUserRead:
    """Serialize a User + carrier-role context into the response shape."""
    carrier_roles = await _carrier_roles_for(db, user.id, carrier_id)
    is_admin = user.role in _ADMIN_SYSTEM_ROLES

    u_dict = user.model_dump()
    u_dict["role"] = user.role.value if user.role else None
    u_dict["roles"] = carrier_roles
    u_dict["is_admin"] = is_admin
    return ClientUserRead(**u_dict)


@router.get(
    "/",
    response_model=FleetPage[ClientUserRead],
    tags=["agent:settings", "agent:hiring"],
    operation_id="list_carrier_members",
    openapi_extra=agent_brief(
        "Lists this carrier's users with roles, paged; platform staff hidden unless include_admins. User ids (assignees, recruiter_user_id). Roles view: list_members.",
        params={
            "include_admins": "true also lists platform admin and super_admin staff; default false hides them.",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_client_users(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    include_admins: bool = False,
) -> Any:
    """List users who are members of this client.

    By default excludes admin/super_admin system roles (staff). Pass
    include_admins=true to include them (e.g. for task assignee selectors).
    """
    stmt = (
        select(User)
        .join(UserCarrierRole, UserCarrierRole.user_id == User.id)
        .where(
            UserCarrierRole.carrier_id == client.id,
            User.is_active == True,  # noqa: E712
            # Service accounts are not people. Molly holds ``molly_agent`` on
            # any carrier that enabled the autonomy policy, which without this
            # puts her in the members table and — because this same route backs
            # the task-assignee picker — makes her an assignable owner of work
            # nobody will ever do.
            not_service_account(),
        )
        .distinct()
    )
    if not include_admins:
        stmt = stmt.where(User.role.notin_(_ADMIN_SYSTEM_ROLES))

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": User.created_at,
            "first_name": User.first_name,
            "last_name": User.last_name,
            "email": User.email,
        },
        default_column=User.created_at,
    )

    async def transform(items: list[User]) -> list[ClientUserRead]:
        # Batch-resolve carrier-tier roles in one query.
        user_ids = [u.id for u in items]
        role_map: dict[int, list[str]] = {}
        if user_ids:
            role_rows = await db.execute(
                select(UserCarrierRole.user_id, CarrierRole.name)
                .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
                .where(
                    UserCarrierRole.user_id.in_(user_ids),
                    UserCarrierRole.carrier_id == client.id,
                )
            )
            for uid, role_name in role_rows.all():
                role_map.setdefault(uid, []).append(role_name)

        ret: list[ClientUserRead] = []
        for u in items:
            u_dict = u.model_dump()
            carrier_roles = sorted(role_map.get(u.id, []))
            u_dict["role"] = u.role.value if u.role else None
            u_dict["roles"] = carrier_roles
            u_dict["is_admin"] = u.role in _ADMIN_SYSTEM_ROLES
            ret.append(ClientUserRead(**u_dict))
        return ret

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/invite",
    response_model=CarrierInviteRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("members.invite"))],
    operation_id="invite_carrier_member",
)
async def invite_client_user(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    data: ClientUserInvite,
    background_tasks: BackgroundTasks,
) -> Any:
    """Invite someone to this carrier with a carrier role (default
    ``recruiter``).

    The same invitation as ``POST /carriers/{carrier_id}/members/invite``: a
    single-use link, the same answer whether or not the address has an
    account, and the invitee chooses their own name.
    """
    return await send_invite(
        db,
        carrier=client,
        email=data.email,
        role_name=data.carrier_role,
        inviter=current_user,
        background_tasks=background_tasks,
    )
