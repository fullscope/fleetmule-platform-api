from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.user import User, UserRole
from src.services.rbac_service import sync_user_role
from src.settings import get_settings

settings = get_settings()


async def sync_user_with_db(db: AsyncSession, user_info: dict) -> User:
    """
    Finds a user by email, updates their Google info if they exist,
    or creates a new user if they don't.
    Also ensures the user has a corresponding RBAC role assignment.
    """
    email = user_info.get("email")
    google_id = user_info.get("sub")

    statement = select(User).where(User.email == email)
    result = await db.execute(statement)
    user = result.scalar_one_or_none()

    if user:
        user.google_id = google_id
        user.first_name = user.first_name or user_info.get("given_name")
        user.google_picture = user_info.get("picture")
    else:
        user = User(
            email=email,
            google_id=google_id,
            first_name=user_info.get("given_name"),
            google_picture=user_info.get("picture"),
            is_active=True,
        )

    if settings.DEBUG_GRANT_ADMIN_GOOGLE_LOGINS:
        user.role = UserRole.super_admin

    await user.save(db)

    # Ensure RBAC role assignment exists so permission checks work
    await sync_user_role(db, user.id, user.role.value)

    return user
