from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import get_carrier_permissions_for
from fleetmule_core.rbac.seed import _CARRIER_PERMISSIONS
from fleetmule_core.rbac.system_role_service import get_system_permissions_for
from fleetmule_core.services import user_service
from fleetmule_core.services.billing import delinquency_service, subscription_service
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.core import sessions, two_factor
from src.core.security import (
    get_password_hash,
    validate_password_strength,
    verify_password,
)
from src.deps.rbac import _resolve_billing_actor_owner
from src.schemas.two_factor import (
    TwoFactorBackupCodesResponse,
    TwoFactorCodeRequest,
    TwoFactorEnabled,
    TwoFactorSetupResponse,
    TwoFactorStatus,
    TwoFactorStatusChanged,
)
from src.schemas.user import UserPublic, UserPublicUpdated, UserUpdate
from src.settings import get_settings
from src.utils.email_address import normalize_email

router = APIRouter()  # Self-management (write) — UNTAGGED for agents
context_router = APIRouter()  # Context-only (read) — agent:hiring tagged


async def _build_user_response(user: User, db: AsyncSession) -> dict:
    """
    Assemble the full user response dict with system permissions, carrier
    memberships, and per-carrier roles/permissions.

    This is the single source of truth for the shape returned by both
    GET /me and PATCH /me so that both endpoints stay consistent.
    """
    is_admin = user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    sys_perms = sorted(await get_system_permissions_for(db, user))

    user_data = UserPublic.model_validate(user).model_dump()
    # Legacy ``permissions`` flat list kept for FE back-compat; mirrors system_permissions.
    user_data["permissions"] = sys_perms
    user_data["system_permissions"] = sys_perms
    user_data["is_admin"] = is_admin
    user_data["system_role"] = user.role.value if user.role else None
    user_data["roles"] = [user.role.value] if user.role else []
    user_data["totp_enabled"] = bool(user.totp_enabled)
    user_data["totp_configured"] = bool(user.totp_secret)

    # RBV2.6: build carriers list with carrier-tier roles
    # Exclude soft-deleted carriers so /me matches the carriers list endpoint
    # (list_clients_for_user also filters Client.deleted_at IS NULL). Without
    # this, a soft-deleted carrier the user still holds a role for resurfaces.
    carrier_roles_stmt = (
        select(UserCarrierRole.carrier_id, Client.name, CarrierRole.name)
        .join(Client, Client.id == UserCarrierRole.carrier_id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .where(
            UserCarrierRole.user_id == user.id,
            Client.deleted_at.is_(None),
        )
    )
    carrier_roles_result = await db.execute(carrier_roles_stmt)
    carrier_map: dict[int, dict] = {}
    for carrier_id, carrier_name, role_name in carrier_roles_result.all():
        if carrier_id not in carrier_map:
            carrier_map[carrier_id] = {
                "carrier_id": carrier_id,
                "carrier_name": carrier_name,
                "roles": [],
                "permissions": [],
            }
        carrier_map[carrier_id]["roles"].append(role_name)

    # Populate per-carrier permissions (RBV2 task #9).
    # Admin/super_admin bypass: return all carrier permission keys for every carrier.
    if is_admin:
        all_carrier_perms = sorted(p["key"] for p in _CARRIER_PERMISSIONS)
        for entry in carrier_map.values():
            entry["permissions"] = all_carrier_perms
    else:
        for cid, entry in carrier_map.items():
            perms = await get_carrier_permissions_for(db, user, cid)
            entry["permissions"] = sorted(perms)

    # Per-carrier delinquency status: each carrier reflects ONLY its own billing
    # owner's account step.  Delinquency is scoped to the carrier the owner funds
    # and is never propagated onto a member's account — a member on several
    # carriers gets an independent status per carrier, so a suspended owner locks
    # only that carrier while the member's other carriers stay unaffected.  Drives
    # the web per-carrier charge-gating + suspended gate.
    carrier_statuses = await delinquency_service.evaluate_carrier_statuses(db, user)
    for cid, entry in carrier_map.items():
        entry["delinquency"] = carrier_statuses.get(cid)

    user_data["carriers"] = list(carrier_map.values())

    # Top-level delinquency = the user's OWN billing account step (owners only;
    # members are always Active here).  Display-only — drives the owner's stage
    # badge.  It is NOT derived from any other owner's balance, so a member is
    # never marked delinquent/suspended by their carrier's owner.
    user_data["delinquency"] = await delinquency_service.evaluate_own_status(db, user)

    # App-wide feature flags so the web client can hide disabled feature surfaces
    # (subscription/usage/billing pages, onboarding plan step) instead of hitting
    # 404s.  Global toggles, not user-specific.
    settings = get_settings()
    user_data["feature_flags"] = {
        "subscription_enabled": settings.SUBSCRIPTION_ENABLED,
    }

    # Per-owner free-use window: while active the owner may use the platform
    # without a subscription, so the web hides the onboarding plan step + shows a
    # billing notice.  Resolved against the *billing owner* the caller acts on
    # (self for an owner; the delegated owner for an admin+billing_manager on the
    # same carrier) — the free-use window lives on the OWNER's client_discounts
    # row, so a delegate must read the owner's window or they'd be wrongly bounced
    # to the onboarding plan step.  Falls back to the caller for plain members
    # with no billing authority: they have no discount row, so it reads inactive.
    billing_owner = await _resolve_billing_actor_owner(db, user) or user
    pricing = await subscription_service.get_discount(db, billing_owner.id)
    user_data["free_use"] = {
        "active": subscription_service.free_use_active(pricing),
        "until": subscription_service.free_use_until(pricing),
    }

    return user_data


@context_router.get("/me", response_model=UserPublic)
async def read_user_me(current_user: CurrentUser, db: AsyncSessionDep) -> Any:
    """
    Get current logged-in user with their permissions.
    """
    current_user.last_active_at = datetime.now(UTC)
    await current_user.save(db)

    return await _build_user_response(current_user, db)


@router.patch("/me", response_model=UserPublicUpdated)
async def update_user_me(
    *, db: AsyncSessionDep, user_in: UserUpdate, current_user: CurrentUser
) -> Any:
    """
    Update own user profile.

    The email address and the Telegram chat id are not changed here: a request
    naming a different one is refused with 400, and one repeating the stored
    value is accepted and changes nothing. ``telegram_chat_id: null``
    disconnects Telegram, as ``DELETE /users/me/telegram`` does.

    A new password ends every session the account has, this one included, and
    the response carries this device's new ``access_token``.
    """
    update_data = user_in.model_dump(exclude_unset=True)

    # Both identify the account to something outside it, so a session alone
    # cannot move them. An email is the sign-in and reset address, nothing here
    # proves the new one belongs to whoever is signed in, and no other route
    # changes it, so support does (ENG-1017). A chat id set here skipped
    # fleetmule-core's link flow — the token proving the Telegram account opened
    # it, the move off any other holder, the dead-link marker — so any chat id
    # could be attached to any account (ENG-1016). Removing one's own link
    # needs no proof. A form re-sending the stored value is not a change.
    if "email" in update_data:
        sent = update_data.pop("email")
        if sent is None or normalize_email(sent) != normalize_email(current_user.email):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your email address can't be changed here. "
                "Contact Fleetmule support to change it.",
            )
    disconnect_telegram = False
    if "telegram_chat_id" in update_data:
        sent = update_data.pop("telegram_chat_id")
        if sent is None:
            disconnect_telegram = current_user.telegram_chat_id is not None
        elif sent != current_user.telegram_chat_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Telegram can't be connected here. Use Settings > "
                "Integrations to connect it.",
            )

    if "password" in update_data:
        if not update_data.get("current_password"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is required to set a new password",
            )
        if not verify_password(
            update_data["current_password"], current_user.hashed_password
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Incorrect current password",
            )
        try:
            validate_password_strength(update_data["password"])
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        current_user.hashed_password = get_password_hash(update_data["password"])

    # After every refusal above, since it commits: a request refused for its
    # password must not have disconnected anything.
    if disconnect_telegram:
        await user_service.disconnect_telegram(db, current_user)

    for field, value in update_data.items():
        if field not in ["password", "current_password"]:
            setattr(current_user, field, value)

    # A new password is a credential change: every other session ends, and
    # this device carries on with the token returned (CASA 2.2.2, ENG-1070).
    access_token = None
    if "password" in update_data:
        access_token = await sessions.end_sessions_keeping_this_one(db, current_user)

    await current_user.save(db)

    response = await _build_user_response(current_user, db)
    response["access_token"] = access_token
    return response


class TelegramLinkResponse(BaseModel):
    deep_link: str
    expires_at: datetime


@router.post("/me/telegram/link-token", response_model=TelegramLinkResponse)
async def create_telegram_link(
    current_user: CurrentUser, db: AsyncSessionDep
) -> TelegramLinkResponse:
    """Mint a one-time deep link the user taps to connect their Telegram account.

    Opening the returned ``deep_link`` starts the bot with a ``/start <token>``
    command; the bot consumes the token and links the user's Telegram chat id
    automatically — no manual chat-id entry required.
    """
    settings = get_settings()
    bot_username = settings.TELEGRAM_BOT_USERNAME
    if not bot_username:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Telegram connection is not configured",
        )
    token = await user_service.generate_telegram_link_token(db, current_user)
    return TelegramLinkResponse(
        deep_link=f"https://t.me/{bot_username}?start={token}",
        expires_at=current_user.telegram_link_token_expires_at,
    )


@router.delete("/me/telegram", response_model=UserPublic)
async def disconnect_telegram_me(current_user: CurrentUser, db: AsyncSessionDep) -> Any:
    """Unlink the current user's Telegram account."""
    await user_service.disconnect_telegram(db, current_user)
    return await _build_user_response(current_user, db)


# ---------------------------------------------------------------------------
# Account 2FA (TOTP) — self-management
# ---------------------------------------------------------------------------


@router.get("/me/2fa", response_model=TwoFactorStatus)
async def get_2fa_status(current_user: CurrentUser) -> TwoFactorStatus:
    """Report whether 2FA is configured and enforced for the current user."""
    return TwoFactorStatus(
        enabled=bool(current_user.totp_enabled),
        configured=bool(current_user.totp_secret),
        backup_codes_remaining=two_factor.backup_codes_remaining(
            current_user.totp_backup_codes
        ),
    )


@router.post("/me/2fa/setup", response_model=TwoFactorSetupResponse)
async def setup_2fa(
    current_user: CurrentUser, db: AsyncSessionDep
) -> TwoFactorSetupResponse:
    """Begin 2FA setup: generate a pending secret and return its otpauth URI.

    The secret is stored immediately but stays inactive (``totp_enabled`` is
    not set) until the user confirms a code via ``/me/2fa/enable``. Rejected
    if 2FA is already active — disable it first to re-provision.
    """
    # A service account has no password to pair a second factor with, and
    # provisioning one is a step towards giving it a credential.
    if getattr(current_user, "is_service", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Service accounts cannot set up two-factor authentication.",
        )

    if current_user.totp_enabled:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="2FA is already enabled. Disable it before setting up again.",
        )

    secret = two_factor.generate_secret()
    current_user.totp_secret = secret
    await current_user.save(db)

    return TwoFactorSetupResponse(
        secret=secret,
        otpauth_uri=two_factor.provisioning_uri(secret, current_user.email),
    )


@router.post("/me/2fa/enable", response_model=TwoFactorEnabled)
async def enable_2fa(
    *, db: AsyncSessionDep, body: TwoFactorCodeRequest, current_user: CurrentUser
) -> TwoFactorEnabled:
    """Verify a code against the pending secret and turn 2FA on.

    Backup codes are minted on the first activation and returned exactly once;
    re-enabling later keeps the existing codes (empty list returned). Every
    session the account has ends — none of them passed the second factor —
    and the response carries this device's new ``access_token``.
    """
    if not current_user.totp_secret:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Run 2FA setup before enabling.",
        )
    if not two_factor.verify_totp(current_user.totp_secret, body.code):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid authentication code.",
        )

    current_user.totp_enabled = True
    new_codes: list[str] = []
    if not current_user.totp_backup_codes:
        new_codes = two_factor.generate_backup_codes()
        current_user.totp_backup_codes = two_factor.hash_backup_codes(new_codes)
    access_token = await sessions.end_sessions_keeping_this_one(db, current_user)
    await current_user.save(db)

    return TwoFactorEnabled(backup_codes=new_codes, access_token=access_token)


@router.post("/me/2fa/disable", response_model=TwoFactorStatusChanged)
async def disable_2fa(
    *, db: AsyncSessionDep, body: TwoFactorCodeRequest, current_user: CurrentUser
) -> TwoFactorStatusChanged:
    """Turn 2FA off for login while keeping the secret so it can be re-enabled.

    Requires a valid current code (or backup code) so a hijacked session can't
    silently weaken the account. Every session the account has ends, and the
    response carries this device's new ``access_token``.
    """
    if not current_user.totp_enabled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="2FA is not enabled.",
        )

    matched = two_factor.verify_totp(current_user.totp_secret, body.code)
    if not matched:
        ok, updated = two_factor.verify_and_consume_backup_code(
            current_user.totp_backup_codes, body.code
        )
        if ok:
            current_user.totp_backup_codes = updated
            matched = True
    if not matched:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid authentication code.",
        )

    current_user.totp_enabled = False
    access_token = await sessions.end_sessions_keeping_this_one(db, current_user)
    await current_user.save(db)
    return TwoFactorStatusChanged(
        enabled=False,
        configured=bool(current_user.totp_secret),
        backup_codes_remaining=two_factor.backup_codes_remaining(
            current_user.totp_backup_codes
        ),
        access_token=access_token,
    )


@router.post("/me/2fa/backup-codes", response_model=TwoFactorBackupCodesResponse)
async def regenerate_backup_codes(
    *, db: AsyncSessionDep, body: TwoFactorCodeRequest, current_user: CurrentUser
) -> TwoFactorBackupCodesResponse:
    """Replace all backup codes with a fresh set (old codes stop working)."""
    if not current_user.totp_enabled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Enable 2FA before generating backup codes.",
        )
    if not two_factor.verify_totp(current_user.totp_secret, body.code):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid authentication code.",
        )

    codes = two_factor.generate_backup_codes()
    current_user.totp_backup_codes = two_factor.hash_backup_codes(codes)
    await current_user.save(db)
    return TwoFactorBackupCodesResponse(backup_codes=codes)


@router.delete("/me/2fa", response_model=TwoFactorStatusChanged)
async def remove_2fa(
    *, db: AsyncSessionDep, body: TwoFactorCodeRequest, current_user: CurrentUser
) -> TwoFactorStatusChanged:
    """Fully remove 2FA — clears the secret and backup codes.

    Requires a valid current code (or backup code) to confirm ownership. Every
    session the account has ends, and the response carries this device's new
    ``access_token``.
    """
    if not current_user.totp_secret:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="2FA is not configured.",
        )

    matched = two_factor.verify_totp(current_user.totp_secret, body.code)
    if not matched:
        ok, _ = two_factor.verify_and_consume_backup_code(
            current_user.totp_backup_codes, body.code
        )
        matched = ok
    if not matched:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid authentication code.",
        )

    current_user.totp_secret = None
    current_user.totp_enabled = False
    current_user.totp_backup_codes = None
    access_token = await sessions.end_sessions_keeping_this_one(db, current_user)
    await current_user.save(db)
    return TwoFactorStatusChanged(
        enabled=False,
        configured=False,
        backup_codes_remaining=0,
        access_token=access_token,
    )
