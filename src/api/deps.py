from typing import Annotated, Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import ADMIN_ROLES
from src.db.models.user import User
from src.db.session import get_db  # Import from session, NOT from api.deps
from src.services.rbac_service import get_user_permissions
from src.settings import Settings, get_settings

AsyncSessionDep = Annotated[AsyncSession, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings)]

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")
TokenDep = Annotated[str, Depends(oauth2_scheme)]


async def get_current_user(
    db: AsyncSessionDep,
    token: TokenDep,
    settings: SettingsDep,
) -> User:
    """
    Validates the JWT token and returns the current user from the DB.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        # Get secret (handling Pydantic SecretStr if necessary)
        secret = settings.SECRET_KEY
        if hasattr(secret, "get_secret_value"):
            secret = secret.get_secret_value()

        payload = jwt.decode(token, secret, algorithms=[settings.ALGORITHM])

        user_id: str = payload.get("sub")
        if user_id is None:
            raise credentials_exception

    except Exception:
        raise credentials_exception

    user = await User.find(db, id=int(user_id))

    if user is None:
        raise credentials_exception
    return user


async def get_current_active_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """
    Ensures the user is not only authenticated but also active.
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Inactive user"
        )
    return current_user


CurrentUser = Annotated[User, Depends(get_current_user)]
ActiveUser = Annotated[User, Depends(get_current_active_user)]


# ──────────────────────────────────────────────
# Permission enforcement dependencies
# ──────────────────────────────────────────────


def require_permission(permission: str) -> Callable:
    """
    Dependency factory that enforces a specific permission.
    Admin/super_admin roles bypass entirely.
    """

    async def _check(
        current_user: CurrentUser,
        db: AsyncSessionDep,
    ) -> User:
        # Admin bypass
        if current_user.role.value in ADMIN_ROLES:
            return current_user

        user_perms = await get_user_permissions(db, current_user.id)
        if permission not in user_perms:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permission denied",
            )
        return current_user

    return Depends(_check)


def require_admin() -> Callable:
    """
    Dependency that ensures the user is an admin or super_admin.
    """

    async def _check(current_user: CurrentUser) -> User:
        if current_user.role.value not in ADMIN_ROLES:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin access required",
            )
        return current_user

    return Depends(_check)
