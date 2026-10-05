"""Unsigned RingCentral events are refused for inboxes RingCentral never
subscribed (ENG-993).

The route is keyed only by a sequential inbox id; before this, any inbox with
no verification token — every Twilio, email and Telegram inbox — accepted a
forged inbound SMS and wrote a contact, conversation and message into it.
"""

from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.uc_inbox import UcInbox
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_uc_db, get_uc_dispatcher
from src.api.v1.endpoints import uc_webhook_ringcentral
from src.main import app

_SMS_EVENT = {
    "event": "/restapi/v1.0/account/~/extension/~/message-store/instant?type=SMS",
    "uuid": "u-1",
    "body": {"direction": "Inbound", "from": {"phoneNumber": "+15550001111"}},
}


@pytest.fixture
async def rc_client(db: AsyncSession):
    async def override_db(request=None):
        yield db

    async def override_dispatcher(request=None):
        return AsyncMock()

    app.dependency_overrides[get_uc_db] = override_db
    app.dependency_overrides[get_uc_dispatcher] = override_dispatcher
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("creds", "header", "expected", "processed"),
    [
        ({}, None, 404, False),
        ({"ringcentral_client_id": "rc-app"}, None, 200, True),
        (
            {
                "ringcentral_client_id": "rc-app",
                "ringcentral_webhook_verification_token": "tok",
            },
            "wrong",
            403,
            False,
        ),
        (
            {
                "ringcentral_client_id": "rc-app",
                "ringcentral_webhook_verification_token": "tok",
            },
            "tok",
            200,
            True,
        ),
    ],
    ids=["not-ringcentral", "rc-unverified", "rc-bad-token", "rc-good-token"],
)
async def test_unsigned_events_reach_only_ringcentral_inboxes(
    rc_client: AsyncClient,
    db: AsyncSession,
    creds: dict,
    header: str | None,
    expected: int,
    processed: bool,
):
    inbox = UcInbox(name="Inbox", email="inbox@example.com")
    await inbox.save(db)
    headers = {"Verification-Token": header} if header else {}

    with (
        patch.object(
            uc_webhook_ringcentral, "get_ringcentral_credentials", return_value=creds
        ),
        patch.object(
            uc_webhook_ringcentral.RingCentralSmsIncomingService,
            "process",
            AsyncMock(),
        ) as process,
    ):
        resp = await rc_client.post(
            f"/api/v1/unifiedchat/webhooks/ringcentral/{inbox.id}",
            json=_SMS_EVENT,
            headers=headers,
        )

    assert resp.status_code == expected, resp.text
    assert process.await_count == (1 if processed else 0)
