from typing import Annotated

import jwt
import structlog
from authlib.integrations.starlette_client import OAuth
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from fleetmule_core.models.user import User
from slowapi import Limiter
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.core import security, two_factor
from src.db.crud.user import sync_user_with_db
from src.schemas.two_factor import LoginVerifyRequest
from src.settings import get_settings

logger = structlog.get_logger(__name__)

settings = get_settings()
router = APIRouter()

# Rate limiter keyed on the real client IP.
# ProxyHeadersMiddleware (registered in main.py) already resolves the true IP
# from X-Forwarded-For before requests reach the route layer, so
# ``request.client.host`` always contains the correct client address in prod.
limiter = Limiter(key_func=lambda request: request.client.host)


oauth = OAuth()
oauth.register(
    name="google",
    client_id=settings.GOOGLE_CLIENT_ID,
    client_secret=settings.GOOGLE_CLIENT_SECRET.get_secret_value(),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)


@router.post("/login")
@limiter.limit(lambda: settings.AUTH_RATE_LIMIT_LOGIN)
async def login(
    request: Request,
    db: AsyncSessionDep,
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
):
    """Authenticate with email and password, returns JWT tokens."""
    statement = select(User).where(User.email == form_data.username)
    result = await db.exec(statement)
    user = result.one_or_none()

    if not user or not security.verify_password(
        form_data.password, user.hashed_password
    ):
        logger.warning(
            "login_failed", email=form_data.username, reason="invalid_credentials"
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )

    # Issue #1: prevent deactivated users from obtaining a JWT.
    if not user.is_active:
        logger.warning(
            "login_failed", email=form_data.username, reason="inactive_account"
        )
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
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired verification session. Please sign in again.",
        ) from None

    user = await User.find(db, user_id)
    if not user or not user.is_active or not user.totp_enabled or not user.totp_secret:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired verification session. Please sign in again.",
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
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication code",
        )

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
    if user is None:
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
