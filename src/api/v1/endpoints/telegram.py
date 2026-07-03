from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.services import group_connect_service
from pydantic import BaseModel

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.settings import get_settings

router = APIRouter()


class GroupConnectTokenResponse(BaseModel):
    deep_link: str
    code: str
    expires_at: datetime


@router.post(
    "/group-connect-token",
    response_model=GroupConnectTokenResponse,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="create_telegram_group_connect_token",
)
async def create_group_connect_token(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Mint a one-click deep link that connects Molly to a Telegram group.

    Opening the returned ``deep_link`` (or having a group admin tap it from
    Telegram's "Add to Group" picker) adds the bot to the chosen group and
    sends ``/start grp_<token>`` inside it; the bot resolves the token and
    registers the group to this carrier immediately — no picker, no account
    pre-linking, no permission surprise.

    The ``code`` is a short human-typeable fallback for the ``/connect CODE``
    command, used when the ``startgroup`` deep-link payload doesn't make it
    through. Both the token and the code redeem the same single-use record —
    whichever is used first wins.
    """
    settings = get_settings()
    bot_username = settings.TELEGRAM_BOT_USERNAME
    if not bot_username:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Telegram connection is not configured",
        )
    record = await group_connect_service.generate_group_connect_token(
        db, client_id=client.id, user_id=current_user.id
    )
    return GroupConnectTokenResponse(
        deep_link=f"https://t.me/{bot_username}?startgroup=grp_{record.token}",
        code=record.code,
        expires_at=record.expires_at,
    )
