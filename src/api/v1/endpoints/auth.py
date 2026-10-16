import math
from typing import Annotated

import jwt
import structlog
from authlib.integrations.starlette_client import OAuth
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
    status,
)
from fastapi.responses import RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from fleetmule_core.models.user import User
from slowapi import Limiter

from src.api.deps import AsyncSessionDep
from src.core import security, two_factor
from src.db.crud.user import find_user_by_email, sync_user_with_db
from src.deps.feature_flags import require_password_reset_enabled
from src.schemas.password_reset import (
    ForgotPasswordRequest,
    ForgotPasswordResponse,
    ResetPasswordRequest,
    ResetPasswordResponse,
)
from src.schemas.two_factor import LoginVerifyRequest
from src.services import login_throttle
from src.services.password_reset_email import send_password_reset_email
from src.settings import get_settings

logger = structlog.get_logger(__name__)

settings = get_settings()
router = APIRouter()

# Rate limiter keyed on the client IP, per process. ProxyHeadersMiddleware
# (main.py) sets ``request.client.host`` from X-Forwarded-For — and while
# PROXY_TRUSTED_HOSTS is "*" that is the leftmost entry, which the client
# writes itself. So this slows a careless script; the per-account lock in
# ``services/login_throttle`` is what stops guessing at one account.
limiter = Limiter(key_func=lambda request: request.client.host)


oauth = OAuth()
oauth.register(
    name="google",
    client_id=settings.GOOGLE_CLIENT_ID,
    client_secret=settings.GOOGLE_CLIENT_SECRET.get_secret_value(),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    # Written out rather than as the "email profile" shorthands Google also
    # accepts: OAuth verification string-matches the authorize URI against the
    # project's Data Access list, where these are only ever spelled in full.
    # ``userinfo.profile`` earns its place — ``sync_user_with_db`` reads
    # ``given_name`` and ``picture`` from the resulting claims.
    client_kwargs={
        "scope": (
            "openid"
            " https://www.googleapis.com/auth/userinfo.email"
            " https://www.googleapis.com/auth/userinfo.profile"
        )
    },
)


async def _count_attempt(throttle_key: str) -> None:
    """Count this attempt; 429 once *throttle_key* has used up the window."""
    wait = await login_throttle.admit(throttle_key)
    if wait is None:
        return
    logger.warning("login_locked", throttle_key=throttle_key, retry_after=wait)
    minutes = max(1, math.ceil(wait / 60))
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=(
            "Too many failed sign-in attempts. "
            f"Try again in {minutes} minute{'s' if minutes != 1 else ''}."
        ),
        headers={"Retry-After": str(wait)},
    )


@router.post("/login")
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_LOGIN)
async def login(
    request: Request,
    db: AsyncSessionDep,
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
):
    """Authenticate with email and password, returns JWT tokens."""
    # Counted, and refused, before anything is checked: a locked address is not
    # an oracle for its password, and parallel guesses are each counted.
    throttle_key = login_throttle.password_key(form_data.username)
    await _count_attempt(throttle_key)

    user = await find_user_by_email(db, form_data.username)

    # A service account (Molly) answers exactly like a wrong password: it has
    # no credential to sign in with, and a distinct response would confirm the
    # account exists. ``getattr`` because the pinned core may predate the
    # column, and a bare attribute access would break every login.
    # Every branch spends one hash check, so timing does not tell the cases
    # apart either.
    checkable = (
        user is not None
        and not getattr(user, "is_service", False)
        and bool(user.hashed_password)
    )
    if checkable:
        password_ok = security.verify_password(form_data.password, user.hashed_password)
    else:
        security.spend_password_check(form_data.password)
        password_ok = False
    if not password_ok:
        logger.warning(
            "login_failed",
            email_hash=security.email_fingerprint(form_data.username),
            reason="invalid_credentials",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )

    assert user is not None  # password_ok implies a user with a hash
    await login_throttle.clear(throttle_key)

    # Issue #1: prevent deactivated users from obtaining a JWT.
    # A distinct 403 here does confirm the password to whoever typed it. Kept
    # on purpose: it is the only place a deactivated person learns why they
    # cannot sign in, and the account it confirms cannot be signed in to.
    if not user.is_active:
        logger.warning("login_failed", user_id=user.id, reason="inactive_account")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is inactive",
        )

    assert user.id is not None  # persisted user always has a PK

    # If the account has login 2FA switched on, don't hand out an access token
    # yet — return a short-lived MFA token the client exchanges for the real
    # token once it submits a valid TOTP/backup code. A configured-but-disabled
    # secret deliberately does NOT trigger this step.
    if user.totp_enabled and user.totp_secret:
        logger.info("login_mfa_required", user_id=user.id)
        return {
            "mfa_required": True,
            "mfa_token": security.create_mfa_token(subject=user.id),
        }

    # DP.7b: junction is the authoritative role source. No sync needed at login.
    access_token = security.create_access_token(subject=user.id)

    return {"access_token": access_token, "token_type": "bearer"}


# The two ways the 2FA step refuses, with a code a client can branch on: one
# keeps the user on the code step, the other sends them back to the password.
_MFA_INVALID_CODE = {"code": "invalid_code", "message": "Invalid authentication code"}
_MFA_SESSION_EXPIRED = {
    "code": "mfa_session_expired",
    "message": "Invalid or expired verification session. Please sign in again.",
}


@router.post("/login/verify")
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_LOGIN)
async def login_verify(
    request: Request,
    db: AsyncSessionDep,
    body: LoginVerifyRequest,
):
    """Second step of password login: exchange an MFA token + code for a JWT.

    Accepts either a 6-digit TOTP code or a single-use backup code. The MFA
    token (from ``/login``) proves the password step already passed.
    """
    try:
        user_id = security.decode_mfa_token(body.mfa_token)
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=_MFA_SESSION_EXPIRED
        ) from None

    throttle_key = login_throttle.mfa_key(user_id)
    await _count_attempt(throttle_key)

    user = await User.find(db, user_id)
    if (
        not user
        or getattr(user, "is_service", False)
        or not user.is_active
        or not user.totp_enabled
        or not user.totp_secret
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=_MFA_SESSION_EXPIRED
        )

    # Try TOTP first, then fall back to consuming a one-time backup code.
    matched = two_factor.verify_totp(user.totp_secret, body.code)
    if not matched:
        ok, updated = two_factor.verify_and_consume_backup_code(
            user.totp_backup_codes, body.code
        )
        if ok:
            user.totp_backup_codes = updated
            await user.save(db)
            matched = True

    if not matched:
        logger.warning("login_mfa_failed", user_id=user.id)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=_MFA_INVALID_CODE
        )

    await login_throttle.clear(throttle_key)
    access_token = security.create_access_token(subject=user.id)
    return {"access_token": access_token, "token_type": "bearer"}


@router.get("/google/login")
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_OAUTH)
async def google_login(request: Request):
    """Initiate Google OAuth login flow."""
    redirect_uri = request.url_for("auth_callback")
    return await oauth.google.authorize_redirect(request, redirect_uri)


@router.get("/google/callback", name="auth_callback")
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_OAUTH)
async def auth_callback(request: Request, db: AsyncSessionDep):
    """Handle Google OAuth callback and issue JWT tokens."""
    try:
        token = await oauth.google.authorize_access_token(request)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="OAuth error") from exc

    user_info = token.get("userinfo")
    if not user_info:
        raise HTTPException(status_code=400, detail="Failed to fetch user info")

    user = await sync_user_with_db(db, user_info)

    request.session.clear()

    # Auto-provisioning is disabled. Unknown emails or deactivated accounts
    # are bounced back to the frontend with an error code so the SPA can
    # show a friendly message instead of a raw JSON 403.
    # A service account bounces exactly like an unknown address: it has no
    # Google identity to sign in with, and a distinct error would confirm it
    # exists.
    if user is None or getattr(user, "is_service", False):
        return RedirectResponse(
            url=f"{settings.FRONTEND_BASE_URL}/login?error=access_denied"
        )

    if not user.is_active:
        return RedirectResponse(
            url=f"{settings.FRONTEND_BASE_URL}/login?error=account_inactive"
        )

    # Mirror the password-login 2FA branch: if the account has TOTP enabled,
    # do not issue a full access token yet.  Instead redirect with a short-lived
    # MFA token so the SPA can prompt for the second factor before exchanging it
    # for a real access token via POST /auth/login/verify.
    if user.totp_enabled and user.totp_secret:
        logger.info("oauth_callback_mfa_required", user_id=user.id)
        mfa_token = security.create_mfa_token(subject=user.id)
        frontend_url = (
            f"{settings.FRONTEND_BASE_URL}/auth/callback#mfa_token={mfa_token}"
        )
        return RedirectResponse(url=frontend_url)

    jwt_token = security.create_access_token(subject=user.id)

    # Use URL fragment (#) instead of query parameter (?) to avoid leaking
    # the JWT in server logs, referrer headers, and browser history (issue #3).
    frontend_url = f"{settings.FRONTEND_BASE_URL}/auth/callback#token={jwt_token}"
    return RedirectResponse(url=frontend_url)


# Password reset by emailed link.  /forgot-password sends one to whoever asks;
# POST /admin/users/{id}/reset-password sends the same link to someone an admin
# reset.  /reset-password completes either.
_BAD_RESET_LINK = "Invalid or expired reset link. Please request a new one."
_FORGOT_ACK = "If that email is registered, a password reset link has been sent."


@router.post(
    "/forgot-password",
    response_model=ForgotPasswordResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_password_reset_enabled)],
)
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_LOGIN)
async def forgot_password(
    request: Request,
    db: AsyncSessionDep,
    body: ForgotPasswordRequest,
    background_tasks: BackgroundTasks,
) -> ForgotPasswordResponse:
    """Always returns 202 with a generic acknowledgement so the caller cannot
    enumerate registered accounts.
    """
    user = await find_user_by_email(db, body.email)

    # Skip Google-OAuth-only accounts (no hashed_password) so we do not silently
    # create a password-auth path they never opted into.  Skip inactive accounts
    # — those go through support.
    # Service accounts get the same silent acknowledgement as an unknown
    # address — never a reset link, which is the first step to giving one a
    # password.
    if (
        user is None
        or getattr(user, "is_service", False)
        or not user.is_active
        or not user.hashed_password
    ):
        logger.info(
            "password_reset_requested_no_send",
            email_hash=security.email_fingerprint(body.email),
            has_user=user is not None,
        )
        return ForgotPasswordResponse(detail=_FORGOT_ACK)

    assert user.id is not None  # persisted user always has a PK
    token = security.create_password_reset_token(
        user_id=user.id, hashed_password=user.hashed_password
    )
    # Sent after the response, never inside it: a real account would otherwise
    # answer only once the provider call returned, and that difference in
    # timing says which addresses are registered.
    background_tasks.add_task(
        send_password_reset_email,
        user_id=user.id,
        to=user.email,
        first_name=user.first_name,
        token=token,
        by_admin=False,
    )

    return ForgotPasswordResponse(detail=_FORGOT_ACK)


@router.post(
    "/reset-password",
    response_model=ResetPasswordResponse,
    dependencies=[Depends(require_password_reset_enabled)],
)
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_LOGIN)
async def reset_password(
    request: Request,
    db: AsyncSessionDep,
    body: ResetPasswordRequest,
) -> ResetPasswordResponse:
    """Complete a password reset using an emailed reset link's token."""
    try:
        user_id, pwh_claim = security.decode_password_reset_token(body.token)
    except jwt.InvalidTokenError:
        logger.warning("password_reset_invalid_token")
        raise HTTPException(400, _BAD_RESET_LINK) from None

    user = await User.find(db, user_id)
    if not user or getattr(user, "is_service", False) or not user.is_active:
        logger.warning("password_reset_user_missing_or_inactive", user_id=user_id)
        raise HTTPException(400, _BAD_RESET_LINK)

    if pwh_claim != security.password_reset_fingerprint(user.hashed_password):
        logger.warning("password_reset_token_stale", user_id=user_id)
        raise HTTPException(400, _BAD_RESET_LINK)

    try:
        security.validate_password_strength(body.new_password)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    user.hashed_password = security.get_password_hash(body.new_password)
    await user.save(db)
    # Someone locked out by failed sign-ins who resets their password must be
    # able to use it now, not when the window ends.
    await login_throttle.clear_account(user.id, user.email)
    logger.info("password_reset_completed", user_id=user.id)

    return ResetPasswordResponse(detail="Your password has been reset.")
