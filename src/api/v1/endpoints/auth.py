import hashlib
import html
import math
import urllib.parse
from typing import Annotated

import jwt
import structlog
from authlib.integrations.starlette_client import OAuth
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)
from fastapi.responses import RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from fleetmule_core.models.user import User
from slowapi import Limiter

from src.api.deps import PLATFORM_ADMIN_ROLES, AsyncSessionDep
from src.core import security, two_factor
from src.db.crud.user import find_user_by_email, sync_user_with_db
from src.deps.feature_flags import require_password_reset_enabled
from src.schemas.password_reset import (
    ForgotPasswordRequest,
    ForgotPasswordResponse,
    ResetPasswordRequest,
    ResetPasswordResponse,
)
from src.schemas.two_factor import (
    LoginEnrollRequest,
    LoginEnrollResponse,
    LoginEnrollSetupRequest,
    LoginVerifyRequest,
    TwoFactorSetupResponse,
)
from src.services import login_throttle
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

    # An admin account does not sign in without 2FA: it sets 2FA up first.
    if user.role in PLATFORM_ADMIN_ROLES:
        logger.info("login_mfa_enrollment_required", user_id=user.id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=_mfa_enrollment_required(user.id),
        )

    # DP.7b: junction is the authoritative role source. No sync needed at login.
    access_token = security.create_access_token(subject=user.id, mfa=False)

    return {"access_token": access_token, "token_type": "bearer"}


# The two ways the 2FA step refuses, with a code a client can branch on: one
# keeps the user on the code step, the other sends them back to the password.
# The enrolment step below refuses with the same two.
_MFA_INVALID_CODE = {"code": "invalid_code", "message": "Invalid authentication code"}
_MFA_SESSION_EXPIRED = {
    "code": "mfa_session_expired",
    "message": "Invalid or expired verification session. Please sign in again.",
}


def _mfa_enrollment_required(user_id: int) -> dict:
    """The 403 an admin without 2FA gets in place of a session.

    A 403 rather than a 200 without ``access_token``: a client that does not
    know the code shows a refusal instead of storing no token (ENG-1018).
    """
    return {
        "code": "mfa_enrollment_required",
        "message": "Admin accounts must set up two-factor authentication to sign in.",
        "enrollment_token": security.create_mfa_enrollment_token(subject=user_id),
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
    access_token = security.create_access_token(subject=user.id, mfa=True)
    return {"access_token": access_token, "token_type": "bearer"}


async def _enrolling_user(db, enrollment_token: str) -> User:
    """The admin an enrolment token was issued to, while enrolment still applies.

    Anything else — a bad or expired token, an account deactivated or turned
    into a service account since, one that finished enrolling in another tab —
    sends the client back to sign in.
    """
    try:
        user_id = security.decode_mfa_enrollment_token(enrollment_token)
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=_MFA_SESSION_EXPIRED
        ) from None
    user = await User.find(db, user_id)
    if (
        not user
        or getattr(user, "is_service", False)
        or not user.is_active
        or user.totp_enabled
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=_MFA_SESSION_EXPIRED
        )
    return user


@router.post("/login/enroll/setup", response_model=TwoFactorSetupResponse)
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_LOGIN)
async def login_enroll_setup(
    request: Request,
    db: AsyncSessionDep,
    body: LoginEnrollSetupRequest,
) -> TwoFactorSetupResponse:
    """Forced enrolment, first step: a new secret for the authenticator app.

    For an admin whose sign-in answered ``mfa_enrollment_required``. Each call
    replaces the pending secret, as ``/users/me/2fa/setup`` does.
    """
    user = await _enrolling_user(db, body.enrollment_token)
    secret = two_factor.generate_secret()
    user.totp_secret = secret
    await user.save(db)
    return TwoFactorSetupResponse(
        secret=secret, otpauth_uri=two_factor.provisioning_uri(secret, user.email)
    )


@router.post("/login/enroll", response_model=LoginEnrollResponse)
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_LOGIN)
async def login_enroll(
    request: Request,
    db: AsyncSessionDep,
    body: LoginEnrollRequest,
) -> LoginEnrollResponse:
    """Forced enrolment, second step: confirm a code, turn 2FA on, sign in.

    Codes count against the same per-account lock as ``/login/verify``.
    """
    user = await _enrolling_user(db, body.enrollment_token)
    assert user.id is not None  # persisted user always has a PK
    throttle_key = login_throttle.mfa_key(user.id)
    await _count_attempt(throttle_key)

    if not user.totp_secret:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=_MFA_SESSION_EXPIRED
        )
    if not two_factor.verify_totp(user.totp_secret, body.code):
        logger.warning("login_mfa_enrollment_failed", user_id=user.id)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=_MFA_INVALID_CODE
        )

    backup_codes = two_factor.activate(user)
    await user.save(db)
    await login_throttle.clear(throttle_key)
    logger.info("login_mfa_enrolled", user_id=user.id)
    return LoginEnrollResponse(
        access_token=security.create_access_token(subject=user.id, mfa=True),
        token_type="bearer",
        backup_codes=backup_codes,
    )


# The SPA's half of the Google sign-in binding (ENG-1071). fm-web stores a random
# nonce before it sends the browser here, and accepts the token the callback
# hands back only when the same nonce comes back with it. Without that, a
# callback URL carrying one person's token signs in whoever opens it (login
# CSRF). The nonce rides in the signed session cookie beside authlib's ``state``
# and is echoed, never checked, here: whoever starts a flow may pick any nonce,
# so only the browser that stored it can tell its own callback from a planted
# one. Base64url, so echoing it cannot add a parameter to the fragment.
_SPA_NONCE_SESSION_KEY = "fm_spa_nonce"
_SPA_NONCE_PATTERN = r"^[A-Za-z0-9_-]{22,128}$"


@router.get("/google/login")
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_OAUTH)
async def google_login(
    request: Request,
    nonce: Annotated[
        str | None, Query(pattern=_SPA_NONCE_PATTERN, max_length=128)
    ] = None,
):
    """Initiate Google OAuth login flow."""
    # Set or cleared on every start, so a nonce from an abandoned attempt is
    # never echoed into a later one.
    if nonce:
        request.session[_SPA_NONCE_SESSION_KEY] = nonce
    else:
        request.session.pop(_SPA_NONCE_SESSION_KEY, None)
    redirect_uri = request.url_for("auth_callback")
    return await oauth.google.authorize_redirect(request, redirect_uri)


def _spa_callback_url(fragment: dict[str, str], nonce: str | None) -> str:
    """``/auth/callback#…`` carrying *fragment*, plus the SPA's nonce if it sent one."""
    if nonce:
        fragment = {**fragment, "nonce": nonce}
    return (
        f"{settings.FRONTEND_BASE_URL}/auth/callback#{urllib.parse.urlencode(fragment)}"
    )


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

    spa_nonce = request.session.get(_SPA_NONCE_SESSION_KEY)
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
        return RedirectResponse(
            url=_spa_callback_url({"mfa_token": mfa_token}, spa_nonce)
        )

    if user.role in PLATFORM_ADMIN_ROLES:
        logger.info("oauth_callback_mfa_enrollment_required", user_id=user.id)
        enrollment_token = security.create_mfa_enrollment_token(subject=user.id)
        return RedirectResponse(
            url=(
                f"{settings.FRONTEND_BASE_URL}/auth/callback"
                f"#mfa_enrollment_token={enrollment_token}"
            )
        )

    jwt_token = security.create_access_token(subject=user.id, mfa=False)

    # Use URL fragment (#) instead of query parameter (?) to avoid leaking
    # the JWT in server logs, referrer headers, and browser history (issue #3).
    return RedirectResponse(url=_spa_callback_url({"token": jwt_token}, spa_nonce))


# Self-service password reset.  Distinct from POST /admin/users/{id}/reset-password,
# which is an admin-initiated forced reset requiring an authenticated session.
_BAD_RESET_LINK = "Invalid or expired reset link. Please request a new one."
_FORGOT_ACK = "If that email is registered, a password reset link has been sent."


def _password_reset_email_html(first_name: str | None, reset_url: str) -> str:
    safe_first_name = html.escape(first_name or "there")
    safe_url = html.escape(reset_url)
    minutes = settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES
    return f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8"></head>
<body style="font-family:Arial,sans-serif;color:#333;max-width:600px;margin:0 auto;">
  <div style="padding:32px 24px;">
    <p style="margin:0 0 16px;">Hello {safe_first_name},</p>
    <p style="margin:0 0 16px;">
      We received a request to reset the password on your Fleetmule account.
      Click the button below to choose a new password. This link is valid for
      {minutes} minutes and can only be used once.
    </p>
    <div style="text-align:center;margin:32px 0;">
      <a href="{safe_url}"
         style="display:inline-block;background:#2563eb;color:#ffffff;
                text-decoration:none;padding:14px 28px;border-radius:8px;
                font-size:15px;font-weight:600;">
        Reset your password
      </a>
    </div>
    <p style="margin:0 0 16px;color:#4a5568;font-size:13px;">
      If you did not request a password reset you can safely ignore this
      email — your password will not change.
    </p>
    <p style="margin:0 0 4px;">Best,</p>
    <p style="margin:0;font-weight:600;">The Fleetmule Team</p>
  </div>
</body>
</html>"""


def _send_password_reset_email(
    *, user_id: int, to: str, first_name: str | None, token: str, reset_url: str
) -> None:
    """Send the reset email. Runs as a background task, so takes plain values."""
    from fleetmule_core.integrations.email import get_email_service

    try:
        # Each call mints a brand-new token (embeds its own `exp`), so this
        # key is effectively unique per request — it exists to stop
        # `resend_send_missing_idempotency_key` from firing here, not to
        # dedupe retries (there is nothing stable to dedupe on: a resend on
        # retry is the intended behavior for "forgot password").
        token_fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
        get_email_service().send_notification_email(
            to=to,
            subject="Reset your Fleetmule password",
            html=_password_reset_email_html(first_name, reset_url),
            idempotency_key=f"pwreset:{user_id}:{token_fingerprint}",
            # Account-recovery mail never carries List-Unsubscribe.
            unsubscribable=False,
        )
        logger.info("password_reset_email_sent", user_id=user_id)
    except Exception as exc:
        # The caller already has its generic 202. The type only: provider
        # errors quote the recipient.
        logger.error(
            "password_reset_email_failed",
            user_id=user_id,
            error_type=type(exc).__name__,
        )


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
    reset_url = (
        f"{settings.FRONTEND_BASE_URL}/reset-password"
        f"?token={urllib.parse.quote(token, safe='')}"
    )
    # Sent after the response, never inside it: a real account would otherwise
    # answer only once the provider call returned, and that difference in
    # timing says which addresses are registered.
    background_tasks.add_task(
        _send_password_reset_email,
        user_id=user.id,
        to=user.email,
        first_name=user.first_name,
        token=token,
        reset_url=reset_url,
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
    """Complete a password reset using the token emailed by ``/forgot-password``."""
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
