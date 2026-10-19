import structlog
from fleetmule_core.models.user import User
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import email_fingerprint
from src.utils.email_address import normalize_email

logger = structlog.get_logger(__name__)


async def find_user_by_email(db: AsyncSession, email: str) -> User | None:
    """The user *email* names, whatever its case or surrounding whitespace.

    Every lookup by email in this repo goes through here (ENG-1023). Until the
    fleetmule-core release that normalises stored addresses has migrated, two
    rows may still differ only by case; the exact spelling wins, then the
    lowest id, so a lookup never fails on a pair it used to resolve. From that
    release on the stored address is unique whatever its case, and this is
    fleetmule-core's ``user_service.find_by_email`` — switch to it with the pin
    bump.
    """
    result = await db.exec(
        select(User)
        .where(func.lower(User.email) == normalize_email(email))
        .order_by((User.email == email.strip()).desc(), User.id)
        .limit(1)
    )
    return result.first()


async def sync_user_with_db(db: AsyncSession, user_info: dict) -> User | None:
    """
    Finds an existing user by email and refreshes their Google profile fields.

    Auto-provisioning is intentionally disabled: if no user exists for the
    given email, this function returns ``None`` and the caller is responsible
    for rejecting the login. New users must be created through an explicit
    admin/invite flow, not via Google OAuth self-signup.

    Also ``None`` when Google does not vouch for the address
    (``email_verified`` is not ``true``) or when the account is already linked
    to a different Google identity (``sub``).
    """
    email = user_info.get("email")
    google_id = user_info.get("sub")

    # Matching on email is only as good as Google's word that the address is
    # the signer's: anything but an explicit ``true`` is refused like an
    # unknown address. So is a token without the subject the account is
    # linked by below.
    if user_info.get("email_verified") is not True or not google_id:
        logger.warning(
            "google_login_rejected_unverified",
            email_hash=email_fingerprint(email),
            has_subject=bool(google_id),
        )
        return None

    user = await find_user_by_email(db, email) if email else None

    if user is None:
        logger.warning(
            "google_login_rejected_unknown_email",
            email_hash=email_fingerprint(email),
        )
        return None

    # Once an account is linked to a Google identity, a different identity
    # asserting the same address is not that person: refuse it rather than
    # silently re-link the account to whoever signed in last.
    if user.google_id and user.google_id != google_id:
        logger.warning("google_login_rejected_identity_mismatch", user_id=user.id)
        return None

    user.google_id = google_id
    if not user.first_name:
        given_name = user_info.get("given_name")
        if given_name:
            user.first_name = given_name
    user.google_picture = user_info.get("picture")

    await user.save(db)
    assert user.id is not None  # save() always populates the PK

    # RBAC v2: the system role lives on ``users.system_role`` (the ``role``
    # attribute) and is written at creation time.  No junction-table sync
    # is required.

    return user
