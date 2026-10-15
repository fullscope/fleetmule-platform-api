"""Twilio's delivery reports for outbound SMS (``/webhooks/sms/status``)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlmodel.ext.asyncio.session import AsyncSession
from twilio.request_validator import RequestValidator

from src.api.deps import get_uc_db, get_uc_dispatcher
from src.api.v1.endpoints import uc_webhook_sms
from src.events.types import UcEventType

TOKEN = "platform-secret"
URL = "http://test/webhooks/sms/status"


@pytest_asyncio.fixture
async def db(committing_db):
    """The test's own session. The route opens its own, as it does in
    production: ``db`` shares the route's transaction, which the route's
    rollback before a wait would unwind with the test's rows."""
    async with committing_db() as session:
        yield session


@pytest.fixture
def route_sessions() -> list[AsyncSession]:
    return []


@pytest_asyncio.fixture
async def status_client(committing_db, route_sessions):
    app = FastAPI()
    app.include_router(uc_webhook_sms.router, prefix="/webhooks/sms")
    dispatcher = AsyncMock()

    async def _db():
        async with committing_db() as session:
            route_sessions.append(session)
            yield session

    app.dependency_overrides[get_uc_db] = _db
    app.dependency_overrides[get_uc_dispatcher] = lambda: dispatcher
    settings = MagicMock()
    settings.unifiedchat.twilio.auth_token = SecretStr(TOKEN)
    with (
        patch("src.utils.twilio_sig.get_settings", return_value=settings),
        patch.object(uc_webhook_sms, "_UNKNOWN_SID_RETRY_DELAYS", (0, 0)),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            yield ac, dispatcher


async def _sent_message(
    db: AsyncSession,
    sid: str = "SM1",
    *,
    carrier_id: int = 1,
    phone: str = "+15550000000",
) -> UcMessage:
    inbox = UcInbox(carrier_id=carrier_id, name="Ops", phone_number=phone)
    await inbox.save(db)
    conv = UcConversation(
        carrier_id=carrier_id, inbox_id=inbox.id, contact_id=1, display_id=1
    )
    await conv.save(db)
    message = UcMessage(
        carrier_id=carrier_id,
        conversation_id=conv.id,
        inbox_id=inbox.id,
        message_type="outgoing",
        channel_type="sms",
        content="hi",
        source_id=sid,
        status="sent",
    )
    await message.save(db)
    return message


async def _report(ac, *, signature: str | None = None, token: str = TOKEN, **fields):
    form = {
        "MessageSid": "SM1",
        "From": "+15550000000",
        "To": "+15555550100",
        **fields,
    }
    if signature is None:
        signature = RequestValidator(token).compute_signature(URL, form)
    return await ac.post(
        "/webhooks/sms/status", data=form, headers={"X-Twilio-Signature": signature}
    )


class TestSmsStatusCallback:
    async def test_delivered_is_recorded_and_announced(self, db, status_client):
        ac, dispatcher = status_client
        message = await _sent_message(db)

        response = await _report(ac, MessageStatus="delivered")

        assert response.status_code == 200
        await db.refresh(message)
        assert message.status == "delivered"
        event_type, payload = dispatcher.dispatch.await_args.args
        assert event_type == UcEventType.MESSAGE_UPDATED
        assert payload["message_id"] == message.id
        assert payload["status"] == "delivered"
        # A status flip is not new content for the analysis listeners.
        assert "content_attributes" not in payload

    async def test_undelivered_fails_the_message_with_its_error_code(
        self, db, status_client
    ):
        ac, _ = status_client
        message = await _sent_message(db)

        await _report(ac, MessageStatus="undelivered", ErrorCode="30007")

        await db.refresh(message)
        assert message.status == "failed"
        assert message.content_attributes["delivery_error_code"] == "30007"

    async def test_a_late_sent_does_not_undo_delivered(self, db, status_client):
        ac, dispatcher = status_client
        message = await _sent_message(db)

        await _report(ac, MessageStatus="delivered")
        await _report(ac, MessageStatus="sent")
        await _report(ac, MessageStatus="failed", ErrorCode="30003")

        await db.refresh(message)
        assert message.status == "delivered"
        assert "delivery_error_code" not in message.content_attributes
        assert dispatcher.dispatch.await_count == 1

    async def test_a_bad_signature_changes_nothing(self, db, status_client):
        ac, dispatcher = status_client
        message = await _sent_message(db)

        response = await _report(ac, signature="forged", MessageStatus="failed")

        assert response.status_code == 403
        await db.refresh(message)
        assert message.status == "sent"
        dispatcher.dispatch.assert_not_awaited()

    async def test_an_unknown_message_is_acknowledged(self, db, status_client):
        ac, dispatcher = status_client
        await _sent_message(db, sid="SM-other")

        response = await _report(ac, MessageStatus="failed")

        assert response.status_code == 200
        dispatcher.dispatch.assert_not_awaited()

    async def test_an_inbound_message_with_the_sid_is_not_touched(
        self, db, status_client
    ):
        ac, _ = status_client
        message = await _sent_message(db)
        message.message_type = "incoming"
        await message.save(db)

        await _report(ac, MessageStatus="failed")

        await db.refresh(message)
        assert message.status == "sent"


def _own_tokens(**by_phone: str):
    """Give the inboxes at these numbers their own Twilio account's token."""

    def credentials(inbox):
        return {"twilio_auth_token": by_phone.get(inbox.phone_number, "")}

    return patch(
        "src.services.unifiedchat_service.inbox_channels.get_phone_credentials",
        side_effect=credentials,
    )


A_PHONE, B_PHONE = "+15550000001", "+15550000002"


class TestTheReportMustComeFromTheSendersAccount:
    async def test_another_carriers_account_cannot_change_the_status(
        self, db, status_client
    ):
        # Carrier B signs a report with its own token, naming its own number
        # and carrier A's message sid.
        ac, dispatcher = status_client
        message = await _sent_message(db, carrier_id=1, phone=A_PHONE)
        await UcInbox(carrier_id=2, name="B", phone_number=B_PHONE).save(db)

        with _own_tokens(**{A_PHONE: "a-secret", B_PHONE: "b-secret"}):
            response = await _report(
                ac, token="b-secret", From=B_PHONE, MessageStatus="failed"
            )

        assert response.status_code == 200
        await db.refresh(message)
        assert message.status == "sent"
        dispatcher.dispatch.assert_not_awaited()

    async def test_the_platform_account_cannot_change_a_carrier_accounts_message(
        self, db, status_client
    ):
        ac, dispatcher = status_client
        message = await _sent_message(db, carrier_id=1, phone=A_PHONE)

        with _own_tokens(**{A_PHONE: "a-secret"}):
            response = await _report(ac, From="+15559999999", MessageStatus="failed")

        assert response.status_code == 200
        await db.refresh(message)
        assert message.status == "sent"
        dispatcher.dispatch.assert_not_awaited()

    async def test_the_token_is_chosen_by_from_not_to(self, db, status_client):
        # Carrier B puts its own number in ``To`` and signs with its token: the
        # report is checked against the account of ``From``, which sent it.
        ac, dispatcher = status_client
        message = await _sent_message(db, carrier_id=1, phone=A_PHONE)
        await UcInbox(carrier_id=2, name="B", phone_number=B_PHONE).save(db)

        with _own_tokens(**{A_PHONE: "a-secret", B_PHONE: "b-secret"}):
            response = await _report(
                ac, token="b-secret", From=A_PHONE, To=B_PHONE, MessageStatus="failed"
            )

        assert response.status_code == 403
        await db.refresh(message)
        assert message.status == "sent"
        dispatcher.dispatch.assert_not_awaited()

    async def test_the_senders_own_account_changes_the_status(self, db, status_client):
        ac, _ = status_client
        message = await _sent_message(db, carrier_id=1, phone=A_PHONE)

        with _own_tokens(**{A_PHONE: "a-secret"}):
            response = await _report(
                ac, token="a-secret", From=A_PHONE, MessageStatus="failed"
            )

        assert response.status_code == 200
        await db.refresh(message)
        assert message.status == "failed"


class TestAnEarlyReport:
    async def test_a_report_ahead_of_the_rows_commit_is_applied(
        self, db, status_client
    ):
        # Twilio answers the send before the row naming the sid commits; the
        # report waits for it rather than being dropped.
        ac, dispatcher = status_client
        written: list[UcMessage] = []

        async def _sleep(_delay):
            if not written:
                written.append(await _sent_message(db))

        with patch.object(uc_webhook_sms, "asyncio", SimpleNamespace(sleep=_sleep)):
            response = await _report(ac, MessageStatus="failed", ErrorCode="30003")

        assert response.status_code == 200
        [message] = written
        await db.refresh(message)
        assert message.status == "failed"
        assert dispatcher.dispatch.await_count == 1

    async def test_the_wait_holds_no_transaction(
        self, db, status_client, route_sessions
    ):
        ac, _ = status_client
        in_transaction: list[bool] = []

        async def _sleep(_delay):
            [session] = route_sessions
            in_transaction.append(session.in_transaction())

        with patch.object(uc_webhook_sms, "asyncio", SimpleNamespace(sleep=_sleep)):
            response = await _report(ac, MessageStatus="delivered")

        assert response.status_code == 200
        assert in_transaction == [False] * len(uc_webhook_sms._UNKNOWN_SID_RETRY_DELAYS)

    async def test_a_non_final_report_for_an_unknown_sid_is_dropped_at_once(
        self, db, status_client
    ):
        ac, dispatcher = status_client
        waits: list[float] = []

        async def _sleep(delay):
            waits.append(delay)

        with patch.object(uc_webhook_sms, "asyncio", SimpleNamespace(sleep=_sleep)):
            response = await _report(ac, MessageStatus="sent")

        assert response.status_code == 200
        assert waits == []
        dispatcher.dispatch.assert_not_awaited()
