from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.core.security import generate_password, get_password_hash
from src.db.crud.user import find_user_by_email
from src.deps.rbac import (
    MOLLY_SERVICE_ROLE,
    not_service_account,
)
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
    response_model=ClientUserRead,
    status_code=status.HTTP_201_CREATED,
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
    """Invite a user (carrier-tier role, default ``recruiter``) to this client."""
    try:
        # Inviting attaches a role, so it takes both keys, as
        # POST /carriers/{carrier_id}/members/invite does through
        # assign_carrier_role.
        allowed = await has_carrier_permission(
            db, current_user, client.id, "members.invite"
        ) and await has_carrier_permission(
            db, current_user, client.id, "members.assign_role"
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to invite users",
            )

        # Molly's service role is not a role a person is given. It exists so
        # ``agent_identity_service`` has something to grant her, and handing it
        # to a human would give them the permission set chosen for her
        # unattended runs.
        if data.carrier_role == MOLLY_SERVICE_ROLE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "molly_agent is the assistant's own service role and "
                    "cannot be assigned to a person."
                ),
            )

        # Ownership is transfer-only (RBV2.9), as in ``carriers.invite_member``:
        # refuse before anything is looked up or created (SEC-03).
        if data.carrier_role == _OWNER_ROLE_NAME:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=_OWNER_ROLE_ASSIGN_MESSAGE,
            )

        # Resolve the requested carrier role: a built-in role
        # (``carrier_id IS NULL``) or one of *this* carrier's custom roles. A
        # custom role of another carrier is never visible here. If both exist
        # under one name the carrier's own wins, matching
        # ``carrier_role_service._get_carrier_role``.
        role_row = await db.exec(
            select(CarrierRole)
            .where(
                CarrierRole.name == data.carrier_role,
                (CarrierRole.carrier_id == client.id)
                | CarrierRole.carrier_id.is_(None),
            )
            .order_by(CarrierRole.carrier_id.is_(None))
        )
        carrier_role = role_row.first()
        if carrier_role is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown carrier role: {data.carrier_role}",
            )

        # Check if the user already exists.
        existing_user = await find_user_by_email(db, data.email)

        # A service account is never a member anyone invites. Its address is a
        # fixed internal one, so refusing it by name leaks nothing — and letting
        # it through would hand Molly's account whatever role the invite names,
        # outside the identity service that is the only thing meant to grant one.
        if existing_user is not None and getattr(existing_user, "is_service", False):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="That address belongs to a service account and cannot be invited.",
            )

        if existing_user:
            membership_result = await db.exec(
                select(UserClientMembership).where(
                    UserClientMembership.user_id == existing_user.id,
                    UserClientMembership.client_id == client.id,
                )
            )
            if membership_result.one_or_none():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="User is already a member of this client",
                )

            membership = UserClientMembership(
                user_id=existing_user.id,
                client_id=client.id,
                access_scope="full",
            )
            db.add(membership)
            # Assign the carrier role (no-op if identical row already exists).
            existing_ucr = await db.exec(
                select(UserCarrierRole).where(
                    UserCarrierRole.user_id == existing_user.id,
                    UserCarrierRole.carrier_id == client.id,
                    UserCarrierRole.carrier_role_id == carrier_role.id,
                )
            )
            if existing_ucr.one_or_none() is None:
                db.add(
                    UserCarrierRole(
                        user_id=existing_user.id,
                        carrier_id=client.id,
                        carrier_role_id=carrier_role.id,
                    )
                )
            await db.commit()
            return await _build_client_user_read(db, existing_user, client.id)

        # New user path.
        raw_password = generate_password()
        hashed_pwd = get_password_hash(raw_password)
        user = User(
            email=data.email,
            first_name=data.first_name,
            last_name=data.last_name,
            hashed_password=hashed_pwd,
            role=SystemRoleEnum.user,
        )
        db.add(user)
        await db.flush()  # populate user.id

        db.add(
            UserClientMembership(
                user_id=user.id,
                client_id=client.id,
                access_scope="full",
            )
        )
        db.add(
            UserCarrierRole(
                user_id=user.id,
                carrier_id=client.id,
                carrier_role_id=carrier_role.id,
            )
        )
        await db.commit()
        await db.refresh(user)

        async def _send_invite() -> None:
            try:
                from fleetmule_core.integrations.email import get_email_service

                get_email_service().send_user_invite(
                    to_email=user.email,
                    first_name=user.first_name,
                    temporary_password=raw_password,
                    idempotency_key=f"client_user:invite:{client.id}:user:{user.id}",
                )
            except Exception:
                log.exception("client_user_invite_email_failed", user_id=user.id)

        background_tasks.add_task(_send_invite)
        return await _build_client_user_read(db, user, client.id)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("invite_client_user_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to invite user. Please try again or contact support.",
        ) from exc
