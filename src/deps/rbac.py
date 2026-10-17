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
from dataclasses import dataclass
from typing import Annotated

import structlog
from fastapi import HTTPException, Query, Request, status
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.system_permission import SystemPermission
from fleetmule_core.models.system_role import SystemRole
from fleetmule_core.models.system_role_permission import SystemRolePermission
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.rbac.system_role_service import has_system_permission
from sqlalchemy import func
from sqlmodel import select

from src.api.deps import (
    MFA_REQUIRED_DETAIL,
    AsyncSessionDep,
    CurrentUser,
    admin_mfa_missing,
)

# Defined where the workers can import it without the request layer; the routes
# import it from here.
from src.utils.service_accounts import not_service_account  # noqa: F401

log = structlog.get_logger()

# Built-in carrier role whose holders own a prepaid billing balance.
CARRIER_OWNER_ROLE = "carrier_owner"
# Built-in carrier roles that, held together on the same carrier, let a
# non-owner team member act on their owner's billing (top-up + subscribe).
CARRIER_ADMIN_ROLE = "carrier_admin"
BILLING_MANAGER_ROLE = "billing_manager"
#: Molly's own service role. Mirrors
#: ``fleetmule_core.services.agent_identity_service.MOLLY_SERVICE_ROLE``, which
#: the pinned core does not carry yet — spelled here so the routes that refuse
#: it can do so at either pin. ``test_agent_policy`` asserts the two agree once
#: the pin moves.
MOLLY_SERVICE_ROLE = "molly_agent"


async def require_carrier_owner(
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> User:
    """Dependency: allow only users who own at least one carrier.

    Billing (``/users/me/billing/*``) is global — not nested under a carrier —
    so it cannot use :func:`require_carrier_permission`.  Only carrier-owner
    users have a prepaid balance; everyone else gets 403.  Returns the user so
    handlers can declare ``owner: CarrierOwnerDep``.

    The ``carrier_owner`` role must be held on a **non-deleted** carrier: a
    soft-deleted carrier's role row survives (deletion only sets
    ``carriers.deleted_at``), so without this filter an owner whose only carrier
    was deleted would keep passing the gate and keep seeing the billing surface.
    """
    stmt = (
        select(UserCarrierRole.id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .join(Client, Client.id == UserCarrierRole.carrier_id)
        .where(
            UserCarrierRole.user_id == current_user.id,
            CarrierRole.name == CARRIER_OWNER_ROLE,
            Client.deleted_at.is_(None),
        )
        .limit(1)
    )
    result = await db.exec(stmt)
    if result.first() is None:
        log.warning("billing.not_carrier_owner", user_id=current_user.id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only carrier owners have a balance",
        )
    return current_user


async def _resolve_billing_actor_owner(
    db: AsyncSessionDep,
    user: User,
) -> User | None:
    """Resolve the billing-account owner that *user* is allowed to act on.

    Returns the owner :class:`User` whose prepaid balance / subscription the
    caller may manage (top-up + subscribe), or ``None`` if the caller has no
    billing authority:

    1. If *user* holds ``carrier_owner`` on any **non-deleted** carrier, they
       own a balance — return *user* themselves (mirrors
       :func:`require_carrier_owner`).
    2. Otherwise, if *user* holds **both** ``carrier_admin`` and
       ``billing_manager`` on the *same* **non-deleted** carrier, resolve that
       carrier's billing owner via ``carriers.owner_id`` and return it.  A
       member spanning several
       qualifying carriers (rare) resolves deterministically to the
       lowest-``carrier_id`` carrier's owner.
    3. Otherwise return ``None``.

    Balance and subscription are keyed on the owner ``user_id``, so returning
    the resolved owner lets every handler keep using ``owner.id`` unchanged — a
    delegated top-up credits the owner's balance, not the actor's.
    """
    # 1. Owner path — the caller has their own balance.  Only counts an owner
    #    role on a non-deleted carrier: soft-delete leaves the role row behind,
    #    so an owner whose carriers are all deleted must no longer resolve here.
    owner_stmt = (
        select(UserCarrierRole.id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .join(Client, Client.id == UserCarrierRole.carrier_id)
        .where(
            UserCarrierRole.user_id == user.id,
            CarrierRole.name == CARRIER_OWNER_ROLE,
            Client.deleted_at.is_(None),
        )
        .limit(1)
    )
    if (await db.exec(owner_stmt)).first() is not None:
        return user

    # 2. Admin + billing_manager on the SAME carrier → act on that carrier's
    #    owner.  Group the caller's role rows per carrier and keep only carriers
    #    where both role names are present (distinct-count == 2).
    combo_stmt = (
        select(UserCarrierRole.carrier_id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .where(
            UserCarrierRole.user_id == user.id,
            CarrierRole.name.in_([CARRIER_ADMIN_ROLE, BILLING_MANAGER_ROLE]),
        )
        .group_by(UserCarrierRole.carrier_id)
        .having(func.count(func.distinct(CarrierRole.name)) == 2)
        .order_by(UserCarrierRole.carrier_id)
    )
    carrier_ids = (await db.exec(combo_stmt)).all()
    for carrier_id in carrier_ids:
        carrier = await Client.find(db, carrier_id)
        # Skip soft-deleted carriers: the delegate's authority came via this
        # carrier, so once it's deleted they no longer manage that owner's
        # billing through it (Client.find still returns soft-deleted rows).
        if (
            carrier is None
            or carrier.deleted_at is not None
            or carrier.owner_id is None
        ):
            continue
        owner = await User.find(db, carrier.owner_id)
        if owner is not None:
            return owner
    return None


async def resolve_carrier_billing_owner(
    db: AsyncSessionDep,
    user: User,
    carrier: Client,
) -> User | None:
    """Resolve the billing owner *user* may manage **for this specific carrier**.

    Carrier-scoped counterpart to :func:`_resolve_billing_actor_owner`: the
    authority must come from *this* carrier, not merely any carrier the user
    happens to manage.  Returns the carrier's billing owner
    (``carriers.owner_id`` resolved to a :class:`User`) when *user*:

    1. is that owner themselves (``carrier.owner_id == user.id``), or
    2. holds **both** ``carrier_admin`` and ``billing_manager`` on this carrier.

    Otherwise returns ``None``.  A soft-deleted carrier or one without an
    ``owner_id`` never resolves.  The subscription + prepaid balance are keyed on
    ``owner.id``, so callers use the returned owner for those lookups.
    """
    if carrier.deleted_at is not None or carrier.owner_id is None:
        return None

    # 1. The carrier's own owner manages its billing directly.
    if carrier.owner_id == user.id:
        return user

    # 2. Delegated: Admin + Billing Manager held together on THIS carrier
    #    (distinct-count of the two role names == 2 for this carrier_id).
    combo_stmt = (
        select(UserCarrierRole.carrier_id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == carrier.id,
            CarrierRole.name.in_([CARRIER_ADMIN_ROLE, BILLING_MANAGER_ROLE]),
        )
        .group_by(UserCarrierRole.carrier_id)
        .having(func.count(func.distinct(CarrierRole.name)) == 2)
    )
    if (await db.exec(combo_stmt)).first() is not None:
        return await User.find(db, carrier.owner_id)
    return None


@dataclass(frozen=True)
class BillingAccount:
    """One billing account a user may act on, with the carriers it covers.

    ``owner`` is the :class:`User` whose prepaid balance / subscription /
    permit-card pool the caller may manage; ``carriers`` are the non-deleted
    carriers that give the caller that authority (for the caller's own account,
    every carrier they fund).  ``is_self`` distinguishes the caller's own
    account from one they manage on someone else's behalf.
    """

    owner: User
    carriers: list[Client]
    is_self: bool


async def list_billing_accounts(
    db: AsyncSessionDep,
    user: User,
) -> list[BillingAccount]:
    """Every billing account *user* may act on, in the UI's display order.

    A member who holds ``carrier_admin`` + ``billing_manager`` under two
    different owners manages two *separate* balances/subscriptions/card pools,
    and the settings UI must let them choose which one it is showing — hence
    this listing.  Order matches :func:`_resolve_billing_actor_owner`'s implicit
    default: the caller's own account first (when they own a carrier), then
    delegated accounts by their lowest qualifying carrier id, so
    ``accounts[0]`` is the account the API picks when no ``owner_id`` is sent.
    """
    accounts: list[BillingAccount] = []

    # 1. The caller's own account — gated exactly like `require_carrier_owner`
    #    (a `carrier_owner` role on a non-deleted carrier), listed with the
    #    carriers they actually fund (`carriers.owner_id`), which is what the
    #    balance and permit-card surfaces are keyed on.
    owner_role_stmt = (
        select(UserCarrierRole.id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .join(Client, Client.id == UserCarrierRole.carrier_id)
        .where(
            UserCarrierRole.user_id == user.id,
            CarrierRole.name == CARRIER_OWNER_ROLE,
            Client.deleted_at.is_(None),
        )
        .limit(1)
    )
    if (await db.exec(owner_role_stmt)).first() is not None:
        own_stmt = (
            select(Client)
            .where(Client.owner_id == user.id, Client.deleted_at.is_(None))
            .order_by(Client.id)
        )
        accounts.append(
            BillingAccount(
                owner=user,
                carriers=list((await db.exec(own_stmt)).all()),
                is_self=True,
            )
        )

    # 2. Delegated accounts — Admin + Billing Manager held together on the same
    #    non-deleted carrier, grouped by that carrier's billing owner.  Several
    #    carriers can share one owner, so they collapse into a single account.
    combo_stmt = (
        select(Client)
        .join(UserCarrierRole, UserCarrierRole.carrier_id == Client.id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .where(
            UserCarrierRole.user_id == user.id,
            CarrierRole.name.in_([CARRIER_ADMIN_ROLE, BILLING_MANAGER_ROLE]),
            Client.deleted_at.is_(None),
            Client.owner_id.is_not(None),
            Client.owner_id != user.id,
        )
        .group_by(Client.id)
        .having(func.count(func.distinct(CarrierRole.name)) == 2)
        .order_by(Client.id)
    )
    by_owner: dict[int, list[Client]] = {}
    for carrier in (await db.exec(combo_stmt)).all():
        by_owner.setdefault(carrier.owner_id, []).append(carrier)

    # Lowest qualifying carrier id first — the old single-owner fallback order.
    for owner_id in sorted(by_owner, key=lambda oid: by_owner[oid][0].id):
        owner = await User.find(db, owner_id)
        if owner is None:
            continue
        accounts.append(
            BillingAccount(owner=owner, carriers=by_owner[owner_id], is_self=False)
        )
    return accounts


async def _resolve_selected_billing_owner(
    db: AsyncSessionDep,
    user: User,
    owner_id: int,
) -> User | None:
    """Resolve an explicitly requested billing account, or ``None`` if denied.

    Carrier-scoped counterpart to :func:`_resolve_billing_actor_owner` for the
    case where the caller names the account: same two authority paths, but
    checked against *that* owner instead of picking one.  Kept as a single
    targeted query so naming an account costs no more than defaulting to one.
    """
    if owner_id == user.id:
        own_stmt = (
            select(UserCarrierRole.id)
            .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
            .join(Client, Client.id == UserCarrierRole.carrier_id)
            .where(
                UserCarrierRole.user_id == user.id,
                CarrierRole.name == CARRIER_OWNER_ROLE,
                Client.deleted_at.is_(None),
            )
            .limit(1)
        )
        return user if (await db.exec(own_stmt)).first() is not None else None

    combo_stmt = (
        select(Client.id)
        .join(UserCarrierRole, UserCarrierRole.carrier_id == Client.id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .where(
            UserCarrierRole.user_id == user.id,
            CarrierRole.name.in_([CARRIER_ADMIN_ROLE, BILLING_MANAGER_ROLE]),
            Client.owner_id == owner_id,
            Client.deleted_at.is_(None),
        )
        .group_by(Client.id)
        .having(func.count(func.distinct(CarrierRole.name)) == 2)
        .limit(1)
    )
    if (await db.exec(combo_stmt)).first() is None:
        return None
    return await User.find(db, owner_id)


async def require_billing_manager(
    current_user: CurrentUser,
    db: AsyncSessionDep,
    owner_id: Annotated[
        int | None,
        Query(
            description=(
                "Billing account to act on, when the caller manages more than "
                "one (see GET /users/me/billing/accounts). Defaults to the "
                "caller's own account, else their lowest-carrier-id delegated "
                "account."
            ),
        ),
    ] = None,
) -> User:
    """Dependency: gate the global billing surface (top-up + subscribe).

    Allows the carrier owner, or a team member who holds **both** the
    ``carrier_admin`` and ``billing_manager`` carrier roles on the same carrier
    (many large owners delegate day-to-day payments).  Everyone else gets 403 —
    the surface is hidden from them in the UI too.

    A delegate can hold that role pair under **several** owners, each with its
    own balance, subscription and permit-card pool.  ``owner_id`` selects which
    of those accounts the request acts on; omitting it keeps the historical
    behaviour of resolving one implicitly, so existing callers are unaffected.
    An ``owner_id`` the caller has no authority over is a 403, not a silent
    fallback — falling back would show them another account's money.

    Returns the resolved billing-account **owner** ``User`` (which may differ
    from ``current_user`` for a delegated manager), so handlers keep declaring
    ``owner: BillingManagerDep`` and operate on the owner's account.  Handlers
    that need to record *who* acted should also read ``current_user``.
    """
    if owner_id is None:
        owner = await _resolve_billing_actor_owner(db, current_user)
    else:
        owner = await _resolve_selected_billing_owner(db, current_user, owner_id)
    if owner is None:
        log.warning(
            "billing.not_billing_manager",
            user_id=current_user.id,
            requested_owner_id=owner_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Only the account owner or a member with both the Admin and "
                "Billing Manager roles can manage billing"
            ),
        )
    return owner


async def _base_role_permissions(db) -> set[str]:
    """The system permissions the ``user`` role holds, as seeded."""
    result = await db.exec(
        select(SystemPermission.key)
        .join(
            SystemRolePermission,
            SystemRolePermission.system_permission_id == SystemPermission.id,
        )
        .join(SystemRole, SystemRole.id == SystemRolePermission.system_role_id)
        .where(SystemRole.name == SystemRoleEnum.user.value)
    )
    return set(result.all())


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
        # An admin on a token minted without a second factor keeps what every
        # account holds (creating and deleting its own carriers) and nothing
        # the admin role adds.
        if admin_mfa_missing(current_user):
            if permission_key in await _base_role_permissions(db):
                return
            log.warning(
                "rbac.system_permission_mfa_required",
                user_id=current_user.id,
                permission=permission_key,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail=MFA_REQUIRED_DETAIL
            )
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

    All users — including super_admin and admin — must have explicit
    ``user_carrier_roles`` membership to pass this check.  There is no admin
    bypass.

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

    # Read by the agent policy middleware: whoever approves a held request must
    # hold the permission the route it replays enforces.
    _check.permission_key = permission_key  # type: ignore[attr-defined]
    return _check
