"""Compliance mail routes through the carrier's default inbox when it has one.

Two regimes, and the difference is a security boundary:

* No default inbox → the shared global mailbox (``molly@fleetmule.com``), whose
  replies are cross-tenant and never enter UnifiedChat.
* A default inbox → that carrier's own address, so the outbound message and the
  reply both live in the carrier's channel, visible only to its members.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.db.session import get_db
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.insurance_contact import InsuranceContact
from fleetmule_core.models.insurance_notification import InsuranceNotification
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services import compliance_sender, insurance_notification_service
from fleetmule_core.services.uc_inbox_defaults import ensure_carrier_default
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import get_uc_db
from src.main import app
from src.services.unifiedchat_service import compliance_channel
from src.workers.tasks import uc_email

GLOBAL_MAILBOX = "molly@fleetmule.com"
CARRIER_ADDRESS = "recruiting@acme.example.com"

_usdot_counter = 9700


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


async def _make_carrier(db: AsyncSession, user: User) -> Client:
    carrier = Client(
        name="Acme Logistics",
        usdot_number=_next_usdot(),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_driver(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Jane",
        last_name="Hire",
        lifecycle_stage=LifecycleStage.onboarding,
    )
    await driver.save(db)
    return driver


async def _make_default_inbox(db: AsyncSession, carrier_id: int) -> UcInbox:
    inbox = UcInbox(
        name="Recruiting",
        type=UcInboxType.custom,
        carrier_id=carrier_id,
        email=CARRIER_ADDRESS,
    )
    await inbox.save(db)
    await ensure_carrier_default(db, carrier_id)
    return inbox


async def _make_contact(db: AsyncSession, client_id: int) -> InsuranceContact:
    contact = InsuranceContact(
        client_id=client_id,
        agent_name="Pat Agent",
        agent_email="agent@insureco.example.com",
        company_name="InsureCo",
    )
    await contact.save(db)
    return contact


async def _make_primary_inbox(db: AsyncSession) -> UcInbox:
    inbox = UcInbox(
        name="Fleetmule Platform",
        type=UcInboxType.primary,
        carrier_id=None,
        email=GLOBAL_MAILBOX,
    )
    await inbox.save(db)
    return inbox


@pytest.fixture
def channel_sender_spy():
    """Stand in for the UnifiedChat carrier-inbox sender core calls back into."""
    sender = AsyncMock(
        return_value={
            "id": "carrier-msg-1",
            "thread_id": None,
            "conversation_id": 4242,
            "uc_message_id": 77,
        }
    )
    compliance_sender.register_channel_sender(sender)
    yield sender
    compliance_sender.register_channel_sender(None)


@pytest.fixture
def wire_sender_resolver():
    """Install the real resolver, as ``compliance_channel.register()`` does."""
    compliance_sender.register_wire_sender_resolver(
        compliance_channel.resolve_wire_sender
    )
    yield
    compliance_sender.register_wire_sender_resolver(None)


class TestSenderSelection:
    @pytest.mark.asyncio
    async def test_insurance_notice_uses_the_carrier_default_inbox(
        self,
        db: AsyncSession,
        admin_user: User,
        channel_sender_spy,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_default_inbox(db, carrier.id)
        contact = await _make_contact(db, carrier.id)

        await insurance_notification_service.send_notices(
            db,
            carrier=carrier,
            candidate=driver,
            contacts=[contact],
            ins_config={},
            send_count=1,
        )

        channel_sender_spy.assert_awaited_once()
        kwargs = channel_sender_spy.await_args.kwargs
        assert kwargs["inbox_id"] == inbox.id
        assert kwargs["to_email"] == "agent@insureco.example.com"
        assert "Insurance Review Request" in kwargs["subject"]
        assert "Jane Hire" in kwargs["body_html"]

        notification = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).first()
        assert notification.success is True
        assert notification.sent_from_email == CARRIER_ADDRESS
        assert notification.uc_conversation_id == 4242
        assert notification.provider_message_id == "carrier-msg-1"

    @pytest.mark.asyncio
    async def test_without_a_default_inbox_it_uses_the_global_mailbox(
        self,
        db: AsyncSession,
        admin_user: User,
        channel_sender_spy,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        contact = await _make_contact(db, carrier.id)

        await insurance_notification_service.send_notices(
            db,
            carrier=carrier,
            candidate=driver,
            contacts=[contact],
            ins_config={},
            send_count=1,
        )

        channel_sender_spy.assert_not_awaited()

        notification = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).first()
        assert notification.success is True
        assert notification.sent_from_email == GLOBAL_MAILBOX
        assert notification.uc_conversation_id is None

    @pytest.mark.asyncio
    async def test_a_failing_carrier_send_is_recorded_not_silently_rerouted(
        self,
        db: AsyncSession,
        admin_user: User,
        channel_sender_spy,
    ):
        """Falling back to the global mailbox here would change the From
        address mid-flight and strand the reply outside the carrier's channel."""
        channel_sender_spy.side_effect = RuntimeError("smtp refused")

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_default_inbox(db, carrier.id)
        contact = await _make_contact(db, carrier.id)

        await insurance_notification_service.send_notices(
            db,
            carrier=carrier,
            candidate=driver,
            contacts=[contact],
            ins_config={},
            send_count=1,
        )

        notification = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).first()
        assert notification.success is False
        assert "smtp refused" in (notification.error_message or "")

    @pytest.mark.asyncio
    async def test_inbox_routing_email_through_the_platform_uses_global_mailbox(
        self,
        db: AsyncSession,
        admin_user: User,
        channel_sender_spy,
        wire_sender_resolver,
    ):
        """A default inbox is not enough — it has to send as *itself*.

        With ``use_system_default`` the mail leaves from molly@ whichever inbox
        composed it, so the agent replies to the shared compliance mailbox where
        no carrier scopes the reply. Routing the send there deliberately keeps
        the thread out of UnifiedChat and earns it the signed reply tag, which is
        the only thing that can correlate an answer arriving on that mailbox.
        """
        await _make_primary_inbox(db)
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_default_inbox(db, carrier.id)
        inbox.additional_attributes = {
            "channel_defaults": {"email": {"use_system_default": True}}
        }
        await inbox.save(db)
        contact = await _make_contact(db, carrier.id)

        await insurance_notification_service.send_notices(
            db,
            carrier=carrier,
            candidate=driver,
            contacts=[contact],
            ins_config={},
            send_count=1,
        )

        channel_sender_spy.assert_not_awaited()

        notification = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).first()
        assert notification.sent_from_email == GLOBAL_MAILBOX
        assert notification.uc_conversation_id is None

    @pytest.mark.asyncio
    async def test_inbox_with_its_own_transport_still_sends_as_itself(
        self,
        db: AsyncSession,
        admin_user: User,
        channel_sender_spy,
        wire_sender_resolver,
    ):
        """The resolver must not reroute an inbox that does send as itself."""
        await _make_primary_inbox(db)
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_default_inbox(db, carrier.id)
        contact = await _make_contact(db, carrier.id)

        await insurance_notification_service.send_notices(
            db,
            carrier=carrier,
            candidate=driver,
            contacts=[contact],
            ins_config={},
            send_count=1,
        )

        channel_sender_spy.assert_awaited_once()
        assert channel_sender_spy.await_args.kwargs["inbox_id"] == inbox.id

        notification = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).first()
        assert notification.sent_from_email == CARRIER_ADDRESS


@asynccontextmanager
async def _fake_db_ctx(db: AsyncSession):
    yield db, MagicMock()


def _reply_payload(to_address: str, **overrides) -> dict:
    payload = {
        "to_addresses": [to_address],
        "cc_addresses": [],
        "from_address": "agent@insureco.example.com",
        "subject": "Re: New Driver Hire - Insurance Review Request",
        "body_text": "Driver approved and added to the policy.",
        "body_html": "",
        "message_id": "reply-msg-1",
        "thread_id": "",
        "in_reply_to": "carrier-msg-1",
        "attachments": [],
        "inbox_id": None,
        "preview": "",
    }
    payload.update(overrides)
    return payload


class TestCarrierInboxReplyIsBothCapturedAndVisible:
    @pytest.fixture
    def incoming_email_spy(self):
        service = MagicMock()
        service.return_value.process = AsyncMock()
        with patch(
            "src.services.unifiedchat_service.email.incoming.IncomingEmailService",
            service,
        ):
            yield service

    @pytest.mark.asyncio
    async def test_reply_to_carrier_inbox_is_captured_and_reaches_unifiedchat(
        self,
        db: AsyncSession,
        admin_user: User,
        incoming_email_spy,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_default_inbox(db, carrier.id)

        notification = InsuranceNotification(
            driver_id=driver.id,
            client_id=carrier.id,
            contact_email="agent@insureco.example.com",
            contact_name="Pat Agent",
            method="manual",
            send_count=1,
            success=True,
            sent_from_email=CARRIER_ADDRESS,
            provider_message_id="carrier-msg-1",
        )
        await notification.save(db)

        with patch.object(
            uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
        ):
            await uc_email._process_inbound_email_async(_reply_payload(inbox.email))

        # Captured against the notification …
        from fleetmule_core.models.insurance_notification import InsuranceResponse

        responses = (
            await db.exec(
                select(InsuranceResponse).where(
                    InsuranceResponse.insurance_notification_id == notification.id
                )
            )
        ).all()
        assert len(responses) == 1

        # … and still delivered to the carrier's channel, unlike global mail.
        incoming_email_spy.assert_called_once()

    @pytest.mark.asyncio
    async def test_reply_correlates_when_no_id_matches(
        self,
        db: AsyncSession,
        admin_user: User,
        incoming_email_spy,
    ):
        """AgentMail/Resend carrier inboxes never store a quotable Message-ID.

        Without the (inbox, counterparty) fallback the reply would land in the
        carrier's channel with no InsuranceResponse and no Molly task — the
        tracking silently dead for those transports.
        """
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_default_inbox(db, carrier.id)

        notification = InsuranceNotification(
            driver_id=driver.id,
            client_id=carrier.id,
            contact_email="agent@insureco.example.com",
            method="manual",
            send_count=1,
            success=True,
            sent_from_email=CARRIER_ADDRESS,
            # Provider id that a replying client will never quote.
            provider_message_id="agentmail-internal-id-xyz",
        )
        await notification.save(db)

        payload = _reply_payload(inbox.email, in_reply_to=None, thread_id="")
        with patch.object(
            uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
        ):
            await uc_email._process_inbound_email_async(payload)

        from fleetmule_core.models.insurance_notification import InsuranceResponse

        responses = (
            await db.exec(
                select(InsuranceResponse).where(
                    InsuranceResponse.insurance_notification_id == notification.id
                )
            )
        ).all()
        assert len(responses) == 1
        assert responses[0].task_id is not None

    @pytest.mark.asyncio
    async def test_fallback_never_matches_across_carriers(
        self,
        db: AsyncSession,
        admin_user: User,
        incoming_email_spy,
    ):
        """The same agency emails many carriers — a match must stay in-tenant."""
        other = await _make_carrier(db, admin_user)
        other_driver = await _make_driver(db, other.id)
        other_notification = InsuranceNotification(
            driver_id=other_driver.id,
            client_id=other.id,
            contact_email="agent@insureco.example.com",
            method="manual",
            send_count=1,
            success=True,
            sent_from_email="recruiting@rival.example.com",
            provider_message_id="rival-id",
        )
        await other_notification.save(db)

        carrier = await _make_carrier(db, admin_user)
        inbox = await _make_default_inbox(db, carrier.id)

        payload = _reply_payload(inbox.email, in_reply_to=None, thread_id="")
        with patch.object(
            uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
        ):
            await uc_email._process_inbound_email_async(payload)

        from fleetmule_core.models.insurance_notification import InsuranceResponse

        responses = (await db.exec(select(InsuranceResponse))).all()
        assert responses == []

    @pytest.mark.asyncio
    async def test_same_reply_on_the_global_mailbox_stays_out_of_unifiedchat(
        self,
        db: AsyncSession,
        admin_user: User,
        incoming_email_spy,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)

        notification = InsuranceNotification(
            driver_id=driver.id,
            client_id=carrier.id,
            contact_email="agent@insureco.example.com",
            method="manual",
            send_count=1,
            success=True,
            sent_from_email=GLOBAL_MAILBOX,
            provider_message_id="carrier-msg-1",
        )
        await notification.save(db)

        inbox = UcInbox(
            name="Fleetmule Platform",
            type=UcInboxType.primary,
            carrier_id=None,
            email=GLOBAL_MAILBOX,
        )
        await inbox.save(db)

        with patch.object(
            uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
        ):
            await uc_email._process_inbound_email_async(_reply_payload(GLOBAL_MAILBOX))

        from fleetmule_core.models.insurance_notification import InsuranceResponse

        responses = (
            await db.exec(
                select(InsuranceResponse).where(
                    InsuranceResponse.insurance_notification_id == notification.id
                )
            )
        ).all()
        assert len(responses) == 1
        incoming_email_spy.assert_not_called()


@pytest_asyncio.fixture
async def uc_client(db: AsyncSession):
    """AsyncClient wired to the test session for the UnifiedChat endpoints.

    ``get_uc_db`` reads its factory off ``app.state``, which the lifespan never
    populates under test, so it must be overridden explicitly.
    """

    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac
    app.dependency_overrides.clear()


class TestInboxDefaultEndpoints:
    @pytest.mark.asyncio
    async def test_first_inbox_is_default_second_is_not(
        self,
        uc_client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        headers = {"Authorization": f"Bearer {admin_token}"}

        first = await uc_client.post(
            "/api/v1/unifiedchat/inboxes/",
            headers=headers,
            json={"name": "Support", "carrier_id": carrier.id},
        )
        assert first.status_code in (200, 201), first.text
        assert first.json()["is_default"] is True

        second = await uc_client.post(
            "/api/v1/unifiedchat/inboxes/",
            headers=headers,
            json={"name": "Recruiting", "carrier_id": carrier.id},
        )
        assert second.status_code in (200, 201), second.text
        assert second.json()["is_default"] is False

    @pytest.mark.asyncio
    async def test_set_default_moves_the_flag(
        self,
        uc_client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        headers = {"Authorization": f"Bearer {admin_token}"}

        first_id = (
            await uc_client.post(
                "/api/v1/unifiedchat/inboxes/",
                headers=headers,
                json={"name": "Support", "carrier_id": carrier.id},
            )
        ).json()["id"]
        second_id = (
            await uc_client.post(
                "/api/v1/unifiedchat/inboxes/",
                headers=headers,
                json={"name": "Recruiting", "carrier_id": carrier.id},
            )
        ).json()["id"]

        resp = await uc_client.post(
            f"/api/v1/unifiedchat/inboxes/{second_id}/set-default", headers=headers
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["is_default"] is True

        listed = (
            await uc_client.get("/api/v1/unifiedchat/inboxes/", headers=headers)
        ).json()
        by_id = {i["id"]: i for i in listed}
        assert by_id[first_id]["is_default"] is False
        assert by_id[second_id]["is_default"] is True

    @pytest.mark.asyncio
    async def test_deleting_the_default_promotes_the_other(
        self,
        uc_client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        headers = {"Authorization": f"Bearer {admin_token}"}

        first_id = (
            await uc_client.post(
                "/api/v1/unifiedchat/inboxes/",
                headers=headers,
                json={"name": "Support", "carrier_id": carrier.id},
            )
        ).json()["id"]
        second_id = (
            await uc_client.post(
                "/api/v1/unifiedchat/inboxes/",
                headers=headers,
                json={"name": "Recruiting", "carrier_id": carrier.id},
            )
        ).json()["id"]

        deleted = await uc_client.delete(
            f"/api/v1/unifiedchat/inboxes/{first_id}", headers=headers
        )
        assert deleted.status_code == 204, deleted.text

        listed = (
            await uc_client.get("/api/v1/unifiedchat/inboxes/", headers=headers)
        ).json()
        remaining = {i["id"]: i for i in listed}
        assert remaining[second_id]["is_default"] is True
