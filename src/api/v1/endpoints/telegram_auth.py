import structlog
from fastapi import APIRouter, Header, HTTPException, status
from fleetmule_core.models.user import User
from pydantic import BaseModel
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.core.security import create_access_token
from src.settings import get_settings

logger = structlog.get_logger()

router = APIRouter()


class TelegramTokenRequest(BaseModel):
    telegram_chat_id: str


class TelegramTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


@router.post("/telegram-token", response_model=TelegramTokenResponse)
async def get_telegram_token(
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

    if not x_bot_api_key or not expected or x_bot_api_key != expected:
        logger.warning("telegram_token_invalid_bot_key")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid bot API key",
        )

    result = await db.exec(
        select(User).where(User.telegram_chat_id == body.telegram_chat_id)
    )
    user = result.first()

    if user is None:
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
