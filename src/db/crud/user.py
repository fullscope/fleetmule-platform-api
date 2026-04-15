import structlog
from fleetmule_core.models.user import User
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.settings import get_settings

settings = get_settings()
logger = structlog.get_logger(__name__)


async def sync_user_with_db(db: AsyncSession, user_info: dict) -> User | None:
    """
    Finds an existing user by email and refreshes their Google profile fields.

    Auto-provisioning is intentionally disabled: if no user exists for the
    given email, this function returns ``None`` and the caller is responsible
    for rejecting the login. New users must be created through an explicit
    admin/invite flow, not via Google OAuth self-signup.
    """
    email = user_info.get("email")
    google_id = user_info.get("sub")

    statement = select(User).where(User.email == email)
    result = await db.execute(statement)
    user = result.scalar_one_or_none()

    if user is None:
        logger.warning(
            "google_login_rejected_unknown_email",
            email=email,
            google_id=google_id,
        )
        return None

    user.google_id = google_id
    if not user.first_name:
        given_name = user_info.get("given_name")
        if given_name:
            user.first_name = given_name
    user.google_picture = user_info.get("picture")

    # if settings.DEBUG_GRANT_ADMIN_GOOGLE_LOGINS:
    #     user.role = UserRole.super_admin

    await user.save(db)
    assert user.id is not None  # save() always populates the PK

    # DP.7b: role assignments are read from the junction. The junction should
    # already exist from initial user creation. No sync needed here — the
    # junction is the authoritative source and was written by assign_role /
    # sync_user_role at creation time.

    return user
