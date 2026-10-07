"""Compliance tracking across the Gmail-API and Graph-API mailbox transports.

A carrier inbox connected by consent sends its PEV requests and insurance
notices through the provider's own mail API — not IMAP/SMTP — and its replies
come back through the same API on the poll. Both halves have to keep the
compliance record correlatable, so these tests drive the real
``compliance_channel`` send against a stubbed provider and then feed the reply
back through the poll worker.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.insurance_contact import InsuranceContact
from fleetmule_core.models.insurance_notification import (
    InsuranceNotification,
    InsuranceResponse,
)
from fleetmule_core.models.pev import PevRequest, PevRequestStatus, PevResponse
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services import compliance_sender, insurance_notification_service
from fleetmule_core.services.agent_identity_service import MOLLY_DISPLAY_NAME
from fleetmule_core.services.uc_inbox_defaults import ensure_carrier_default
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.unifiedchat_service import compliance_channel, email_oauth
from src.workers.tasks import uc_imap_poll

_TASK_MODULE = "src.workers.tasks.uc_imap_poll"
_INCOMING = "src.services.unifiedchat_service.email.incoming"
_GMAIL = "src.services.unifiedchat_service.providers.gmail_provider"
_GRAPH = "src.services.unifiedchat_service.providers.graph_provider"

CARRIER_ADDRESS = "dispatch@carrier.example.com"
AGENT_ADDRESS = "agent@insureco.example.com"
GMAIL_DELIVERED_ID = "<CAF-delivered-by-gmail@mail.gmail.com>"
GMAIL_THREAD_ID = "18f0c0ffee"
GRAPH_CONVERSATION_ID = "AAQkAGconversation="
GRAPH_DELIVERED_ID = "<delivered-by-exchange@carrier.example.com>"

_usdot_counter = 9900


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


async def _make_carrier(db: AsyncSession, user: User) -> Client:
    carrier = Client(
        name="Vendor API Carrier",
        usdot_number=_next_usdot(),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_driver(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Gina",
        last_name="Grant",
        status=DriverStatus.onboarding,
    )
    await driver.save(db)
    return driver


async def _make_connected_inbox(
    db: AsyncSession, carrier_id: int, provider_key: str
) -> UcInbox:
    inbox = UcInbox(
        name="Dispatch",
        type=UcInboxType.custom,
        carrier_id=carrier_id,
        additional_attributes={},
    )
    email_oauth.store_tokens(
        inbox,
        provider_key=provider_key,
        tokens={
            "access_token": "access-1",
            "refresh_token": "refresh-1",
            "expires_in": 3600,
        },
        account_email=CARRIER_ADDRESS,
    )
    await inbox.save(db)
    await ensure_carrier_default(db, carrier_id)
    return inbox


async def _make_contact(db: AsyncSession, client_id: int) -> InsuranceContact:
    contact = InsuranceContact(
        client_id=client_id,
        agent_name="Pat Agent",
        agent_email=AGENT_ADDRESS,
        company_name="InsureCo",
    )
    await contact.save(db)
    return contact


@pytest.fixture
def real_compliance_channel():
    """Register the actual UnifiedChat sender, as app startup does."""
    compliance_channel.register()
    yield
    compliance_sender.register_channel_sender(None)
    compliance_sender.register_wire_sender_resolver(None)


def _gmail_request(method: str, path: str, *args, **kwargs) -> dict:
    """Stub for ``gmail_provider._request`` covering send + read-back."""
    if path == "/messages/send":
        return {"id": "gmail-msg-1", "threadId": GMAIL_THREAD_ID}
    if path.startswith("/messages/"):
        return {
            "payload": {
                "headers": [{"name": "Message-ID", "value": GMAIL_DELIVERED_ID}]
            }
        }
    return {}


async def _send_notice(db: AsyncSession, carrier, driver, contact) -> None:
    await insurance_notification_service.send_notices(
        db,
        carrier=carrier,
        candidate=driver,
        contacts=[contact],
        ins_config={},
        send_count=1,
    )


async def _notification(db: AsyncSession, driver_id: int) -> InsuranceNotification:
    return (
        await db.exec(
            select(InsuranceNotification).where(
                InsuranceNotification.driver_id == driver_id
            )
        )
    ).first()


def _reply_payload(**overrides) -> dict:
    payload = {
        "to_addresses": [CARRIER_ADDRESS],
        "cc_addresses": [],
        "from_address": AGENT_ADDRESS,
        "subject": "Re: New Driver Hire - Insurance Review Request",
        "body_text": "Driver is on the policy.",
        "body_html": "",
        "message_id": "<reply-1@insureco.example.com>",
        "in_reply_to": None,
        "thread_id": "",
    }
    payload.update(overrides)
    return payload


async def _poll(db: AsyncSession, inbox: UcInbox, payload: dict) -> MagicMock:
    service = MagicMock()
    service.process = AsyncMock()
    with (
        patch(f"{_TASK_MODULE}.asyncio.to_thread", AsyncMock(return_value=[payload])),
        patch(f"{_INCOMING}.IncomingEmailService", return_value=service),
    ):
        await uc_imap_poll._poll_one_inbox(db, AsyncMock(), inbox)
    return service


class TestGmailApiCarrierInbox:
    @pytest.mark.asyncio
    async def test_notice_records_the_delivered_message_id_and_thread(
        self, db: AsyncSession, admin_user: User, real_compliance_channel
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_connected_inbox(db, carrier.id, "google")
        contact = await _make_contact(db, carrier.id)

        with (
            patch(f"{_GMAIL}.ensure_access_token", return_value=("access-1", False)),
            patch(f"{_GMAIL}._request", side_effect=_gmail_request),
        ):
            await _send_notice(db, carrier, driver, contact)

        notification = await _notification(db, driver.id)
        assert notification.success is True
        assert notification.sent_from_email == CARRIER_ADDRESS
        assert notification.uc_conversation_id is not None
        # The id a replying client will actually quote.
        assert notification.provider_message_id == GMAIL_DELIVERED_ID
        # Gmail reports a thread for the send and for every inbound message on
        # it, which is a stronger correlation route than (inbox, counterparty).
        assert notification.provider_thread_id == GMAIL_THREAD_ID
        assert inbox.id is not None

    @pytest.mark.asyncio
    async def test_reply_from_another_address_still_correlates_by_thread(
        self, db: AsyncSession, admin_user: User, real_compliance_channel
    ):
        """A colleague answering from their own address keeps the Gmail thread."""
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_connected_inbox(db, carrier.id, "google")
        contact = await _make_contact(db, carrier.id)

        with (
            patch(f"{_GMAIL}.ensure_access_token", return_value=("access-1", False)),
            patch(f"{_GMAIL}._request", side_effect=_gmail_request),
        ):
            await _send_notice(db, carrier, driver, contact)
        notification = await _notification(db, driver.id)

        await _poll(
            db,
            inbox,
            _reply_payload(
                from_address="assistant@insureco.example.com",
                thread_id=GMAIL_THREAD_ID,
                gmail_history_id=99,
            ),
        )

        responses = (
            await db.exec(
                select(InsuranceResponse).where(
                    InsuranceResponse.insurance_notification_id == notification.id
                )
            )
        ).all()
        assert len(responses) == 1


class TestComplianceMailNamesItsSender:
    """The Inbox labels a compliance email with who sent it (ENG-1039).

    The message used to be recorded without a name, and every viewer saw it as
    sent by themselves.
    """

    async def _sent_message(
        self, db: AsyncSession, admin_user: User, triggered_by_user_id: int | None
    ) -> UcMessage:
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_connected_inbox(db, carrier.id, "google")
        contact = await _make_contact(db, carrier.id)

        with (
            patch(f"{_GMAIL}.ensure_access_token", return_value=("access-1", False)),
            patch(f"{_GMAIL}._request", side_effect=_gmail_request),
        ):
            await insurance_notification_service.send_notices(
                db,
                carrier=carrier,
                candidate=driver,
                contacts=[contact],
                ins_config={},
                send_count=1,
                triggered_by_user_id=triggered_by_user_id,
            )

        notification = await _notification(db, driver.id)
        return (
            await db.exec(
                select(UcMessage).where(
                    UcMessage.conversation_id == notification.uc_conversation_id
                )
            )
        ).one()

    @pytest.mark.asyncio
    async def test_an_automatic_notice_is_sent_by_molly(
        self, db: AsyncSession, admin_user: User, real_compliance_channel
    ):
        message = await self._sent_message(db, admin_user, None)

        assert message.sender_id is None
        assert message.sender_name == MOLLY_DISPLAY_NAME

    @pytest.mark.asyncio
    async def test_a_notice_someone_sent_carries_their_name(
        self, db: AsyncSession, admin_user: User, real_compliance_channel
    ):
        message = await self._sent_message(db, admin_user, admin_user.id)

        assert message.sender_id == admin_user.id
        assert message.sender_name == "Admin User"
        assert message.sender_email == admin_user.email


class TestDeadMailboxGrant:
    @pytest.mark.asyncio
    async def test_failed_notice_says_the_mailbox_needs_reconnecting(
        self, db: AsyncSession, admin_user: User, real_compliance_channel
    ):
        """ENG-1013: Gmail refusing the refresh token (``invalid_grant``) failed
        every notice with "502: Failed to send email", which gave the recruiter
        nothing to act on. The notice now records what will fix it."""
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_connected_inbox(db, carrier.id, "google")
        contact = await _make_contact(db, carrier.id)
        # Access token lapsed, so the send has to renew it first.
        email_oauth.store_tokens(
            inbox,
            provider_key="google",
            tokens={"access_token": "access-1", "expires_in": 1},
        )
        await inbox.save(db)

        refused = MagicMock(status_code=400)
        refused.json.return_value = {
            "error": "invalid_grant",
            "error_description": "Token has been expired or revoked.",
        }
        with (
            patch("src.services.unifiedchat_service.email_oauth.httpx.Client") as http,
            patch(f"{_GMAIL}._request") as gmail_api,
        ):
            http.return_value.__enter__.return_value.post.return_value = refused
            await _send_notice(db, carrier, driver, contact)

        gmail_api.assert_not_called()
        notification = await _notification(db, driver.id)
        assert notification.success is False
        assert (
            f"The {CARRIER_ADDRESS} mailbox needs to be reconnected"
            in notification.error_message
        )


class TestPevThreadCorrelation:
    @pytest.mark.asyncio
    async def test_employer_reply_correlates_on_the_mailbox_thread(
        self, db: AsyncSession, admin_user: User
    ):
        """The same route insurance uses, for a PEV request off a Gmail inbox.

        The employer's HR system answers from a shared address and strips the
        threading headers, so only the mailbox's own thread ties the reply to
        the request that produced it.
        """
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_connected_inbox(db, carrier.id, "google")
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employer_name="Old Trucking Co",
            employer_email="hr@oldtrucking.example.com",
            status=PevRequestStatus.sent,
            sent_from_email=CARRIER_ADDRESS,
            provider_message_id=GMAIL_DELIVERED_ID,
            provider_thread_id=GMAIL_THREAD_ID,
        )
        await pev.save(db)

        await _poll(
            db,
            inbox,
            _reply_payload(
                from_address="verifications@oldtrucking.example.com",
                subject="Fleetmule PEV Request",
                thread_id=GMAIL_THREAD_ID,
                gmail_history_id=101,
            ),
        )

        response = (
            await db.exec(
                select(PevResponse).where(PevResponse.pev_request_id == pev.id)
            )
        ).first()
        assert response is not None
        assert response.task_id is not None


class TestThreadIdStaysInTenant:
    @pytest.mark.asyncio
    async def test_a_thread_id_never_matches_another_carriers_notice(
        self, db: AsyncSession, admin_user: User, real_compliance_channel
    ):
        """Gmail and Exchange mint thread ids per mailbox, not per platform.

        Two carriers' mailboxes are free to hand us the same identifier, and
        the reply is in one carrier's mailbox — so it can only ever answer that
        carrier's notice.
        """
        other = await _make_carrier(db, admin_user)
        other_driver = await _make_driver(db, other.id)
        other_notification = InsuranceNotification(
            driver_id=other_driver.id,
            client_id=other.id,
            contact_email=AGENT_ADDRESS,
            method="manual",
            send_count=1,
            success=True,
            sent_from_email="dispatch@other.example.com",
            provider_thread_id=GMAIL_THREAD_ID,
        )
        await other_notification.save(db)

        carrier = await _make_carrier(db, admin_user)
        inbox = await _make_connected_inbox(db, carrier.id, "google")

        await _poll(
            db,
            inbox,
            _reply_payload(thread_id=GMAIL_THREAD_ID, gmail_history_id=7),
        )

        assert (
            await db.exec(
                select(InsuranceResponse).where(
                    InsuranceResponse.insurance_notification_id == other_notification.id
                )
            )
        ).first() is None


class TestGraphApiCarrierInbox:
    @pytest.mark.asyncio
    async def test_notice_records_the_graph_conversation(
        self, db: AsyncSession, admin_user: User, real_compliance_channel
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_connected_inbox(db, carrier.id, "microsoft")
        contact = await _make_contact(db, carrier.id)

        with (
            patch(f"{_GRAPH}.ensure_access_token", return_value=("access-1", False)),
            patch(f"{_GRAPH}._send_request", return_value=MagicMock(content=b"")),
            patch(
                f"{_GRAPH}._sent_message_facts",
                return_value=(GRAPH_DELIVERED_ID, GRAPH_CONVERSATION_ID),
            ),
        ):
            await _send_notice(db, carrier, driver, contact)

        notification = await _notification(db, driver.id)
        assert notification.success is True
        assert notification.sent_from_email == CARRIER_ADDRESS
        # Read back from the Sent Items copy: /sendMail reports neither.
        assert notification.provider_message_id == GRAPH_DELIVERED_ID
        assert notification.provider_thread_id == GRAPH_CONVERSATION_ID

    @pytest.mark.asyncio
    async def test_reply_from_another_address_still_correlates_by_conversation(
        self, db: AsyncSession, admin_user: User, real_compliance_channel
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        inbox = await _make_connected_inbox(db, carrier.id, "microsoft")
        contact = await _make_contact(db, carrier.id)

        with (
            patch(f"{_GRAPH}.ensure_access_token", return_value=("access-1", False)),
            patch(f"{_GRAPH}._send_request", return_value=MagicMock(content=b"")),
            patch(
                f"{_GRAPH}._sent_message_facts",
                return_value=(GRAPH_DELIVERED_ID, GRAPH_CONVERSATION_ID),
            ),
        ):
            await _send_notice(db, carrier, driver, contact)
        notification = await _notification(db, driver.id)

        await _poll(
            db,
            inbox,
            _reply_payload(
                from_address="assistant@insureco.example.com",
                thread_id=GRAPH_CONVERSATION_ID,
                graph_received_at="2026-08-12T10:00:00Z",
                graph_message_id="graph-msg-2",
            ),
        )

        responses = (
            await db.exec(
                select(InsuranceResponse).where(
                    InsuranceResponse.insurance_notification_id == notification.id
                )
            )
        ).all()
        assert len(responses) == 1
