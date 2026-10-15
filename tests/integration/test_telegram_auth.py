"""ENG-1031: no route exchanges a Telegram chat id for a session.

``POST /auth/telegram-token`` minted a full JWT for any linked chat id given
the shared bot key, compared with ``!=``. Nothing called it — the bot resolves
users from the database — so it was a session for any linked account, one
leaked key away. It is gone, not hardened.
"""

import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from pydantic import SecretStr
from sqlmodel.ext.asyncio.session import AsyncSession

_BOT_API_KEY = "test-telegram-bot-api-key-abcdefgh"


@pytest.mark.asyncio
async def test_a_linked_chat_id_and_the_bot_key_buy_no_session(
    client: AsyncClient, db: AsyncSession, test_user: User, test_settings
):
    test_user.telegram_chat_id = "123456789"
    await test_user.save(db)
    original = test_settings.BOT_API_KEY
    test_settings.BOT_API_KEY = SecretStr(_BOT_API_KEY)
    try:
        response = await client.post(
            "/api/v1/auth/telegram-token",
            headers={"X-Bot-Api-Key": _BOT_API_KEY},
            json={"telegram_chat_id": "123456789"},
        )
    finally:
        test_settings.BOT_API_KEY = original

    assert response.status_code == 404
    assert "access_token" not in response.text
