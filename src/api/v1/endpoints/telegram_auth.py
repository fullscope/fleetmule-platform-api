import structlog
from fastapi import APIRouter, Header, HTTPException, Request, status
from fleetmule_core.services import user_service
from pydantic import BaseModel

from src.api.deps import AsyncSessionDep
from src.core.security import create_access_token
from src.services import login_throttle
from src.settings import get_settings
from src.utils.secret_compare import secrets_equal

logger = structlog.get_logger()

router = APIRouter()


class TelegramTokenRequest(BaseModel):
    telegram_chat_id: str


class TelegramTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


@router.post("/telegram-token", response_model=TelegramTokenResponse)
async def get_telegram_token(
    request: Request,
    body: TelegramTokenRequest,
    db: AsyncSessionDep,
    x_bot_api_key: str | None = Header(default=None, alias="X-Bot-Api-Key"),
) -> TelegramTokenResponse:
    """Exchange a Telegram chat ID for a platform JWT.

    Requires the shared bot API key in the X-Bot-Api-Key header.
    Returns a JWT for the user linked to the given Telegram chat ID.
    """
    settings = get_settings()
    expected = settings.BOT_API_KEY.get_secret_value()

    # Only wrong keys are counted, per client address: the bot sends every
    # user's exchange from one address, so a plain per-IP limit would throttle
    # the bot itself. A wrong key is counted first and answered from its own
    # count (one atomic increment), so a burst of concurrent guesses cannot all
    # slip under the limit. Past the limit even the right key is refused until
    # the window ends, or the lock would only slow a guess down.
    throttle_key = login_throttle.bot_key_key(
        request.client.host if request.client else "unknown"
    )
    locked = HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail="Too many failed attempts. Try again later.",
    )

    if not secrets_equal(x_bot_api_key, expected):
        logger.warning("telegram_token_invalid_bot_key")
        if await login_throttle.admit(
            throttle_key,
            limit=settings.BOT_KEY_FAILURE_LIMIT,
            window=settings.BOT_KEY_FAILURE_WINDOW_SECONDS,
        ):
            raise locked
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid bot API key",
        )

    if await login_throttle.peek(throttle_key, limit=settings.BOT_KEY_FAILURE_LIMIT):
        logger.warning("telegram_token_bot_key_locked")
        raise locked

    # Resolved through the shared lookup: ``users.telegram_chat_id`` has no
    # unique constraint, so an account linked, deactivated and linked again
    # matches twice — and minting a session for whichever row came back first
    # is the difference between signing the person in and refusing them as
    # inactive.
    user = await user_service.find_by_telegram_id(db, body.telegram_chat_id)

    # A service account is answered as though nothing were linked: Molly's
    # runs authenticate through the bot key and ``external_user_id``, never
    # through a Telegram session, so there is no legitimate token to mint.
    if user is None or getattr(user, "is_service", False):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No user linked to this Telegram account",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )

    token = create_access_token(subject=str(user.id))
    logger.info("telegram_token_issued", user_id=user.id)
    return TelegramTokenResponse(access_token=token)
