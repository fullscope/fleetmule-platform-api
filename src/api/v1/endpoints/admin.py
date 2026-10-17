import json
from typing import Any

import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)
from fleetmule_core.db.utils import escape_ilike
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import (
    CarrierLifecycleStatus,
    UserClientMembership,
    carrier_status_clause,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services import audit_service
from fleetmule_core.services.billing import subscription_service
from sqlalchemy import case
from sqlmodel import col, delete, select

from src.api.deps import AdminUser, AsyncSessionDep
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.core.security import (
    create_password_reset_token,
    generate_password,
    get_password_hash,
    unusable_password_hash,
    validate_password_strength,
)
from src.db.crud.user import find_user_by_email
from src.schemas.admin import (
    AdminPasswordResetResponse,
    UserAdminCreate,
    UserAdminRead,
    UserAdminUpdate,
    UserCarrierRef,
    UserClientAssign,
    UserClientMembershipRead,
)
from src.services.password_reset_email import send_password_reset_email
from src.settings import get_settings
from src.utils.telegram_link import telegram_link_fields

log = structlog.get_logger()

router = APIRouter()

# These routes sit outside /api/v1/carriers, so AuditMiddleware never sees them:
# each write records its own audit entry. ``audit_service.record`` commits, so it
# is the route's one commit and the entry lands with the change or not at all.

# ``carrier_status`` as SQL, built from core's own predicates, so a carrier can
# be labelled without loading its whole row.
_CARRIER_STATUS = case(
    *(
        (carrier_status_clause(st), st.value)
        for st in (CarrierLifecycleStatus.active, CarrierLifecycleStatus.archived)
    ),
    else_=CarrierLifecycleStatus.deleted.value,
)


def _live_first(carriers: list[UserCarrierRef]) -> list[UserCarrierRef]:
    """Live carriers ahead of archived and deleted ones, each group by name."""
    return sorted(
        carriers,
        key=lambda c: (
            c.status != CarrierLifecycleStatus.active,
            c.name.casefold(),
            c.id,
        ),
    )


async def _carriers_by_user(
    db: AsyncSessionDep, user_ids: list[int]
) -> dict[int, list[UserCarrierRef]]:
    """Each user's carriers, in one query for the whole page.

    Read from ``user_carrier_roles``, the membership every carrier dependency
    checks; the legacy ``user_client_memberships`` rows can disagree with it.
    Archived and deleted carriers are kept and say so: archiving a carrier
    deactivates its members, so they are most of the Inactive list.
    """
    if not user_ids:
        return {}
    rows = (
        await db.execute(
            select(UserCarrierRole.user_id, Client.id, Client.name, _CARRIER_STATUS)
            .join(Client, Client.id == UserCarrierRole.carrier_id)
            .where(col(UserCarrierRole.user_id).in_(user_ids))
            # One row per carrier, however many roles the user holds there.
            .distinct()
        )
    ).all()
    by_user: dict[int, list[UserCarrierRef]] = {}
    for user_id, carrier_id, name, carrier_state in rows:
        by_user.setdefault(user_id, []).append(
            UserCarrierRef(id=carrier_id, name=name, status=carrier_state)
        )
    return {user_id: _live_first(refs) for user_id, refs in by_user.items()}


@router.get("/users", response_model=FleetPage[UserAdminRead])
async def list_users(
    db: AsyncSessionDep,
    current_user: AdminUser,
    sort: SortParams = Depends(),
    search: str | None = Query(None, max_length=200),
    role: list[SystemRoleEnum] | None = Query(None),
    is_active: bool | None = Query(None),
    carrier_id: int | None = Query(None, ge=1),
) -> Any:
    """List all users (admin only).

    ``search`` filters case-insensitively across email, first_name, and
    last_name using an ILIKE pattern (wildcard-escaped).

    ``role`` restricts results to the given system roles (repeatable, e.g.
    ``?role=admin&role=super_admin``). The super_admin visibility rule below
    still applies on top of it.

    ``is_active`` restricts results to active or to deactivated accounts;
    omitted, both are listed.

    ``carrier_id`` restricts results to that carrier's members, whichever role
    they hold there and whether the carrier is live, archived or deleted. An id
    no carrier has matches nobody.

    Each user comes with ``carriers``, the carriers they belong to.
    """
    stmt = select(User)
    # Non-super-admins cannot see super_admin users (RBV2.7: filter via users.role column).
    if current_user.role != SystemRoleEnum.super_admin:
        stmt = stmt.where(User.role != SystemRoleEnum.super_admin)

    if role:
        stmt = stmt.where(col(User.role).in_(role))

    if is_active is not None:
        stmt = stmt.where(col(User.is_active).is_(is_active))

    if carrier_id is not None:
        stmt = stmt.where(
            col(User.id).in_(
                select(UserCarrierRole.user_id).where(
                    UserCarrierRole.carrier_id == carrier_id
                )
            )
        )

    if search:
        search_term = f"%{escape_ilike(search)}%"
        stmt = stmt.where(
            col(User.email).ilike(search_term)
            | col(User.first_name).ilike(search_term)
            | col(User.last_name).ilike(search_term)
        )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": User.created_at,
            "email": User.email,
            "first_name": User.first_name,
            "last_active_at": User.last_active_at,
            "role": User.role,
            "is_active": User.is_active,
        },
        default_column=User.created_at,
    )

    async def transform(items: list) -> list:
        # RBV2.7: role is authoritative on users.role (system_role column).
        carriers = await _carriers_by_user(db, [u.id for u in items])
        ret = []
        for u in items:
            u_dict = u.model_dump()
            u_dict["has_google_login"] = u.google_id is not None
            u_dict.update(telegram_link_fields(u))
            u_dict["carriers"] = carriers.get(u.id, [])
            ret.append(UserAdminRead(**u_dict))
        return ret

    return await paginate(db, stmt, transformer=transform)


@router.get("/users/carriers", response_model=list[UserCarrierRef])
async def list_user_carriers(db: AsyncSessionDep, current_user: AdminUser) -> Any:
    """Carriers the listed users belong to: the user list's carrier filter options.

    Only carriers with a member the caller can list, so the options name no
    carrier the list's own ``carriers`` would not. An admin cannot see
    super_admin users, nor a carrier whose only members they are.
    """
    members = select(UserCarrierRole.carrier_id).join(
        User, User.id == UserCarrierRole.user_id
    )
    if current_user.role != SystemRoleEnum.super_admin:
        members = members.where(User.role != SystemRoleEnum.super_admin)

    rows = (
        await db.execute(
            select(Client.id, Client.name, _CARRIER_STATUS).where(
                col(Client.id).in_(members)
            )
        )
    ).all()
    return _live_first(
        [
            UserCarrierRef(id=carrier_id, name=name, status=carrier_state)
            for carrier_id, name, carrier_state in rows
        ]
    )


@router.post("/users", response_model=UserAdminRead)
async def create_user(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_in: UserAdminCreate,
    background_tasks: BackgroundTasks,
) -> Any:
    """Create a new user account (admin only)."""
    if await find_user_by_email(db, user_in.email):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists",
        )

    # RBV2: 'manager' is retired and can no longer be assigned to new/existing
    # users via the API. Existing rows with role == manager are grandfathered
    # until an admin downgrades them via PATCH.
    if user_in.role == SystemRoleEnum.manager:
        raise HTTPException(
            status_code=400,
            detail="The 'manager' role is retired and can no longer be assigned",
        )

    # An admin may invite another admin (or a user) but never a super_admin.
    if (
        user_in.role == SystemRoleEnum.super_admin
        and current_user.role != SystemRoleEnum.super_admin
    ):
        raise HTTPException(
            status_code=403,
            detail="Only super_admin can create super_admin users",
        )

    raw_password = user_in.password or generate_password()
    if user_in.password:
        try:
            validate_password_strength(raw_password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    hashed_pwd = get_password_hash(raw_password)
    user = User(
        email=user_in.email,
        first_name=user_in.first_name,
        last_name=user_in.last_name,
        role=user_in.role,
        hashed_password=hashed_pwd,
    )
    db.add(user)
    await db.flush()
    await audit_service.record(
        db,
        actor=current_user,
        action="user.created",
        target_type="user",
        target_id=user.id,
        metadata={"email": user.email, "role": user.role},
    )
    await db.refresh(user)

    # An invited "client" (system role ``user``) may carry an optional per-client
    # custom subscription price the super-admin negotiated.  Stored against the
    # user id so it's ready when they later become a carrier-owner and subscribe.
    if user_in.role == SystemRoleEnum.user and (
        user_in.custom_price_cents is not None
        or user_in.custom_quarterly_price_cents is not None
        or user_in.custom_annual_price_cents is not None
    ):
        await subscription_service.set_custom_price(
            db,
            user.id,
            monthly_cents=user_in.custom_price_cents,
            quarterly_cents=user_in.custom_quarterly_price_cents,
            annual_cents=user_in.custom_annual_price_cents,
            updated_by=current_user.id,
        )

    async def _send_invite() -> None:
        try:
            from fleetmule_core.integrations.email import get_email_service

            get_email_service().send_user_invite(
                to_email=user.email,
                first_name=user.first_name,
                temporary_password=raw_password,
                idempotency_key=f"admin:invite:{user.id}",
            )
        except Exception:
            log.exception("user_invite_email_failed", user_id=user.id)

    background_tasks.add_task(_send_invite)

    u_dict = user.model_dump()
    u_dict["has_google_login"] = user.google_id is not None
    u_dict.update(telegram_link_fields(user))
    # RBAC v2: system role is authoritative on users.system_role (user.role attr).
    u_dict["role"] = user.role.value if user.role else user_in.role.value
    return UserAdminRead(**u_dict)


@router.patch("/users/{user_id}", response_model=UserAdminRead)
async def update_user(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_id: int,
    user_in: UserAdminUpdate,
) -> Any:
    """Update user details (admin only)."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # RBV2: 'manager' is retired and can no longer be assigned. Existing rows
    # with role == manager are grandfathered until downgraded to another role
    # (that downgrade path itself must keep working, hence checked here rather
    # than on `user.role`).
    if user_in.role == SystemRoleEnum.manager:
        raise HTTPException(
            status_code=400,
            detail="The 'manager' role is retired and can no longer be assigned",
        )

    current_user_is_super_admin = current_user.role == SystemRoleEnum.super_admin
    current_user_is_admin = current_user.role in (
        SystemRoleEnum.super_admin,
        SystemRoleEnum.admin,
    )
    target_user_is_admin = user.role in (
        SystemRoleEnum.super_admin,
        SystemRoleEnum.admin,
    )
    target_user_is_super_admin = user.role == SystemRoleEnum.super_admin

    # Admin cannot modify admin-level users (except themselves for non-role fields)
    if current_user_is_admin and not current_user_is_super_admin:
        if target_user_is_admin and user.id != current_user.id:
            raise HTTPException(
                status_code=403,
                detail="Admins cannot modify other admin-level users",
            )

    # Only super_admin can promote to super_admin
    if user_in.role == SystemRoleEnum.super_admin and not current_user_is_super_admin:
        raise HTTPException(
            status_code=403,
            detail="Only super_admin can assign super_admin role",
        )

    # Admin cannot promote to admin
    if user_in.role == SystemRoleEnum.admin and not current_user_is_super_admin:
        raise HTTPException(
            status_code=403,
            detail="Only super_admin can assign admin role",
        )

    if user_in.role is not None and user_id == current_user.id:
        raise HTTPException(status_code=403, detail="Cannot change your own role")

    if target_user_is_super_admin and user_in.is_active is False:
        raise HTTPException(status_code=403, detail="Cannot deactivate super_admin")

    before = {
        "role": user.role,
        "is_active": user.is_active,
        "first_name": user.first_name,
        "last_name": user.last_name,
        "whatsapp_phone": user.whatsapp_phone,
    }

    if user_in.role is not None:
        user.role = user_in.role

    if user_in.is_active is not None:
        user.is_active = user_in.is_active
    if user_in.first_name is not None:
        user.first_name = user_in.first_name
    if user_in.last_name is not None:
        user.last_name = user_in.last_name
    if "whatsapp_phone" in user_in.model_fields_set:
        user.whatsapp_phone = user_in.whatsapp_phone

    # The form re-sends every field, so only what moved is recorded. Role and
    # active state carry their values; the rest are named, not copied.
    changed = sorted(f for f, old in before.items() if getattr(user, f) != old)
    db.add(user)
    if changed:
        metadata: dict = {"fields": changed}
        if "role" in changed:
            metadata["role"] = {"from": before["role"], "to": user.role}
        if "is_active" in changed:
            metadata["is_active"] = {"from": before["is_active"], "to": user.is_active}
        await audit_service.record(
            db,
            actor=current_user,
            action="user.updated",
            target_type="user",
            target_id=user.id,
            metadata=metadata,
        )
    else:
        await db.commit()
    await db.refresh(user)

    u_dict = user.model_dump()
    u_dict["has_google_login"] = user.google_id is not None
    u_dict.update(telegram_link_fields(user))
    # RBAC v2: system role is authoritative on users.system_role (user.role attr).
    u_dict["role"] = user.role.value if user.role else None
    u_dict["carriers"] = (await _carriers_by_user(db, [user.id])).get(user.id, [])
    return UserAdminRead(**u_dict)


@router.delete("/users/{user_id}")
async def delete_user(
    *, db: AsyncSessionDep, current_user: AdminUser, user_id: int
) -> Any:
    """Soft-delete a user account (admin only)."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if user_id == current_user.id:
        raise HTTPException(status_code=403, detail="Cannot delete yourself")

    target_is_super_admin = user.role == SystemRoleEnum.super_admin
    target_is_admin = user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    current_is_super_admin = current_user.role == SystemRoleEnum.super_admin

    if target_is_super_admin:
        raise HTTPException(status_code=403, detail="Cannot delete super_admin")

    if not current_is_super_admin and target_is_admin:
        raise HTTPException(
            status_code=403,
            detail="Admins cannot deactivate admin-level users",
        )

    was_active = user.is_active
    user.is_active = False
    db.add(user)
    if was_active:
        await audit_service.record(
            db,
            actor=current_user,
            action="user.deactivated",
            target_type="user",
            target_id=user.id,
        )
    else:
        await db.commit()
    log.info("user_deactivated", target_user_id=user.id, user_id=current_user.id)
    return {"message": "User deactivated"}


@router.post("/users/{user_id}/hard-delete")
async def hard_delete_user(
    *, db: AsyncSessionDep, current_user: AdminUser, user_id: int
) -> Any:
    """Permanently delete a user and all associated data (admin only)."""
    # Only super_admin can permanently delete
    if current_user.role != SystemRoleEnum.super_admin:
        raise HTTPException(
            status_code=403, detail="Only super admins can permanently delete users"
        )

    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user_id == current_user.id:
        raise HTTPException(status_code=403, detail="Cannot delete yourself")
    if user.role == SystemRoleEnum.super_admin:
        raise HTTPException(status_code=403, detail="Cannot delete super_admin users")

    # The row is gone afterwards, so the entry names who it was.
    deleted = {"email": user.email, "role": user.role}

    # Delete client memberships manually (FK has no ondelete clause)
    await db.execute(
        delete(UserClientMembership).where(UserClientMembership.user_id == user_id)
    )
    # A personal schedule is nothing without its owner, and the FK's SET NULL on
    # ``created_by`` would break ``ck_scheduled_tasks_scope``: remove them first
    # (their runs cascade). ``scope`` arrives with the core release carrying
    # personal schedules, so the pin window skips this.
    from fleetmule_core.models.scheduled_task import ScheduledTask  # noqa: PLC0415

    if hasattr(ScheduledTask, "scope"):
        await db.execute(
            delete(ScheduledTask).where(
                ScheduledTask.scope == "personal",
                ScheduledTask.created_by == user_id,
            )
        )
    # Hard delete — cascades to notifications, RBAC assignments; SET NULL on tasks, etc.
    await db.delete(user)
    await audit_service.record(
        db,
        actor=current_user,
        action="user.deleted",
        target_type="user",
        target_id=user_id,
        metadata=deleted,
    )
    return {"message": "User permanently deleted"}


def _body_is_empty(raw: bytes) -> bool:
    if not raw.strip():
        return True
    try:
        return json.loads(raw) in ({}, None)
    except ValueError:
        return False


@router.post(
    "/users/{user_id}/reset-password", response_model=AdminPasswordResetResponse
)
async def reset_password(
    *,
    request: Request,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_id: int,
    background_tasks: BackgroundTasks,
) -> AdminPasswordResetResponse:
    """Email a user a single-use link to choose a new password (admin only).

    Their current password stops working at once. The admin never chooses or
    sees the new one.
    """
    # CASA 1.1.2 (ENG-1069): this route used to take ``new_password`` and set
    # it, leaving a long-lived password the admin knew. A client still sending
    # one is told, rather than answered 200 over a password nobody set. An
    # empty object or ``null`` from a generic client asks for nothing.
    if not _body_is_empty(await request.body()):
        raise HTTPException(
            status_code=400,
            detail=(
                "Admins no longer set passwords: this emails the user a reset "
                "link. Reload the page and send the link instead."
            ),
        )
    settings = get_settings()
    # The link opens /auth/reset-password, which this switch turns off too: a
    # reset sent anyway would lock the user out with a link that cannot work.
    if not settings.PASSWORD_RESET_ENABLED:
        raise HTTPException(
            status_code=409,
            detail="Password reset links are switched off on this deployment.",
        )

    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # A reset link is the first step to a password, and a password is what
    # would let a service account sign in through the ordinary login route.
    # Refused here explicitly — this is an admin surface, so naming the reason
    # leaks nothing the caller lacks.
    if getattr(user, "is_service", False):
        raise HTTPException(
            status_code=403,
            detail="Service accounts have no password and cannot be given one.",
        )

    current_is_super_admin = current_user.role == SystemRoleEnum.super_admin
    target_is_admin = user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    if not current_is_super_admin and target_is_admin:
        raise HTTPException(
            status_code=403,
            detail="Admins cannot reset admin-level passwords",
        )

    # /auth/reset-password refuses a deactivated account, so its link would
    # not open.
    if not user.is_active:
        raise HTTPException(
            status_code=409,
            detail="This account is deactivated. Reactivate it before resetting "
            "its password.",
        )

    user.hashed_password = unusable_password_hash()
    db.add(user)
    # Minted from the new hash, so it stops working once a password is set.
    token = create_password_reset_token(
        user_id=user.id, hashed_password=user.hashed_password
    )
    email, first_name = user.email, user.first_name
    await audit_service.record(
        db,
        actor=current_user,
        action="user.password_reset",
        target_type="user",
        target_id=user.id,
    )
    background_tasks.add_task(
        send_password_reset_email,
        user_id=user_id,
        to=email,
        first_name=first_name,
        token=token,
        by_admin=True,
    )
    return AdminPasswordResetResponse(
        detail=(
            f"Their old password no longer works. A reset link is on its way to "
            f"{email}; it works once and expires in "
            f"{settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES} minutes."
        )
    )


# ---------- User-Client Membership ----------


@router.get("/users/{user_id}/clients", response_model=list[UserClientMembershipRead])
async def list_user_clients(
    *, db: AsyncSessionDep, current_user: AdminUser, user_id: int
) -> Any:
    """List all client memberships for a user."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    result = await db.exec(
        select(UserClientMembership).where(UserClientMembership.user_id == user_id)
    )
    return result.all()


@router.post(
    "/users/{user_id}/clients",
    response_model=list[UserClientMembershipRead],
    status_code=status.HTTP_201_CREATED,
)
async def assign_user_to_clients(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_id: int,
    data: UserClientAssign,
) -> Any:
    """Assign a user to one or more clients."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Validate all client_ids exist
    for cid in data.client_ids:
        client = await db.get(Client, cid)
        if not client:
            raise HTTPException(status_code=404, detail=f"Client {cid} not found")

    created = []
    for cid in data.client_ids:
        # Check for existing membership
        existing = await db.exec(
            select(UserClientMembership).where(
                UserClientMembership.user_id == user_id,
                UserClientMembership.client_id == cid,
            )
        )
        if existing.one_or_none():
            log.info(
                "membership_already_exists",
                user_id=user_id,
                client_id=cid,
            )
            continue

        membership = UserClientMembership(
            user_id=user_id,
            client_id=cid,
            access_scope=data.access_scope or "full",
        )
        db.add(membership)
        created.append(membership)

    # The first entry commits every membership with it; one per carrier, so
    # each carrier's own history shows the change.
    for m in created:
        await audit_service.record(
            db,
            actor=current_user,
            action="user.carrier_membership_added",
            target_type="user",
            target_id=user_id,
            metadata={"access_scope": m.access_scope},
            client_id=m.client_id,
        )
    await db.commit()
    for m in created:
        await db.refresh(m)

    # Return all memberships for the user (including pre-existing)
    result = await db.exec(
        select(UserClientMembership).where(UserClientMembership.user_id == user_id)
    )
    return result.all()


@router.delete(
    "/users/{user_id}/clients/{client_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_user_from_client(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_id: int,
    client_id: int,
) -> None:
    """Remove a user's membership from a client."""
    result = await db.exec(
        select(UserClientMembership).where(
            UserClientMembership.user_id == user_id,
            UserClientMembership.client_id == client_id,
        )
    )
    membership = result.one_or_none()
    if not membership:
        raise HTTPException(status_code=404, detail="Membership not found")

    await db.delete(membership)
    await audit_service.record(
        db,
        actor=current_user,
        action="user.carrier_membership_removed",
        target_type="user",
        target_id=user_id,
        client_id=client_id,
    )
    return None
