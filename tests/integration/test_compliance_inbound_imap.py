"""Compliance replies that arrive over IMAP must be captured too.

A carrier inbox with its own mail server sends PEV requests / insurance notices
through it, so the answer comes back to that mailbox and is fetched by the IMAP
poller — never by the AgentMail/Resend webhook. The poller used to hand payloads
straight to ``IncomingEmailService``, so those replies showed up in UnifiedChat
but produced no ``PevResponse`` / ``InsuranceResponse`` and no follow-up task:
the candidate's PEV and insurance blocks stayed empty. Both inbound paths now
run the same correlation.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.insurance_notification import (
    InsuranceNotification,
    InsuranceResponse,
)
from fleetmule_core.models.pev import (
    PevAttempt,
    PevAttemptMethod,
    PevRequest,
    PevRequestStatus,
    PevResponse,
)
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.workers.tasks import uc_imap_poll

_TASK_MODULE = "src.workers.tasks.uc_imap_poll"
_INCOMING = "src.services.unifiedchat_service.email.incoming"
_CHANNELS = "src.services.unifiedchat_service.inbox_channels"

CARRIER_INBOX_EMAIL = "dispatch@carrier.example.com"
OUTBOUND_MESSAGE_ID = "<178619260584.851283.7137374417191773460@carrier.example.com>"

_usdot_counter = 9500


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


async def _make_carrier_inbox(db: AsyncSession, user: User) -> tuple[Client, UcInbox]:
    carrier = Client(
        name="IMAP Reply Carrier",
        usdot_number=_next_usdot(),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)

    inbox = UcInbox(
        name="Carrier Inbox",
        type=UcInboxType.custom,
        carrier_id=carrier.id,
        email=CARRIER_INBOX_EMAIL,
        is_default=True,
    )
    await inbox.save(db)
    return carrier, inbox


async def _make_driver(db: AsyncSession, client_id: int, user: User) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Ivan",
        last_name="Imap",
        lifecycle_stage=LifecycleStage.screening,
        recruiter_user_id=user.id,
    )
    await driver.save(db)
    return driver


def _imap_payload(
    *,
    from_address: str,
    in_reply_to: str | None,
    message_id: str,
    subject: str = "Re: Fleetmule PEV Request - Ivan Imap",
) -> dict:
    """The canonical shape ``imap_provider._parse_message`` produces."""
    return {
        "provider": "imap",
        "inbox_id": "",
        "from_address": from_address,
        "to_addresses": [CARRIER_INBOX_EMAIL],
        "cc_addresses": [],
        "message_id": message_id,
        "thread_id": "",
        "subject": subject,
        "body_text": "Yes, Ivan drove for us from 2021 to 2024.",
        "body_html": "",
        "body_url": "",
        "preview": "",
        "in_reply_to": in_reply_to,
        "attachments": [],
        "imap_uid": 42,
    }


async def _poll(db: AsyncSession, inbox: UcInbox, payload: dict) -> MagicMock:
    """Run one poll cycle over ``payload`` with all I/O stubbed out."""
    service = MagicMock()
    service.process = AsyncMock()
    with (
        patch(f"{_TASK_MODULE}.asyncio.to_thread", AsyncMock(return_value=[payload])),
        patch(f"{_INCOMING}.IncomingEmailService", return_value=service),
        patch(f"{_CHANNELS}.set_email_imap_uid"),
    ):
        await uc_imap_poll._poll_one_inbox(db, AsyncMock(), inbox)
    return service


class TestImapPevReplyCapture:
    @pytest.mark.asyncio
    async def test_reply_correlates_via_in_reply_to_and_still_reaches_unifiedchat(
        self, db: AsyncSession, admin_user: User
    ):
        carrier, inbox = await _make_carrier_inbox(db, admin_user)
        driver = await _make_driver(db, carrier.id, admin_user)
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employer_name="Old Trucking Co",
            employer_email="hr@oldtrucking.example.com",
            status=PevRequestStatus.sent,
            sent_from_email=CARRIER_INBOX_EMAIL,
            provider_message_id=OUTBOUND_MESSAGE_ID,
        )
        await pev.save(db)

        service = await _poll(
            db,
            inbox,
            _imap_payload(
                from_address="hr@oldtrucking.example.com",
                in_reply_to=OUTBOUND_MESSAGE_ID,
                message_id="<reply-1@mail.example.com>",
            ),
        )

        result = await db.exec(
            select(PevResponse).where(PevResponse.pev_request_id == pev.id)
        )
        response = result.first()
        assert response is not None
        assert response.from_email == "hr@oldtrucking.example.com"
        # A carrier inbox is already carrier-scoped, so the recruiter sees the
        # reply in the thread as well as on the PEV record.
        service.process.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reply_correlates_via_carrier_inbox_when_ids_all_miss(
        self, db: AsyncSession, admin_user: User
    ):
        """Resend/AgentMail transports store ids no replying client ever quotes."""
        carrier, inbox = await _make_carrier_inbox(db, admin_user)
        driver = await _make_driver(db, carrier.id, admin_user)
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employer_name="Old Trucking Co",
            employer_email="hr@oldtrucking.example.com",
            status=PevRequestStatus.sent,
            sent_from_email=CARRIER_INBOX_EMAIL,
            provider_message_id="1b833899-a42c-4c8b-9f48-13675bb9b25b",
        )
        await pev.save(db)

        await _poll(
            db,
            inbox,
            _imap_payload(
                from_address="hr@oldtrucking.example.com",
                in_reply_to=None,
                message_id="<reply-2@mail.example.com>",
            ),
        )

        result = await db.exec(
            select(PevResponse).where(PevResponse.pev_request_id == pev.id)
        )
        assert result.first() is not None

    @pytest.mark.asyncio
    async def test_unrelated_email_creates_no_response(
        self, db: AsyncSession, admin_user: User
    ):
        carrier, inbox = await _make_carrier_inbox(db, admin_user)
        driver = await _make_driver(db, carrier.id, admin_user)
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employer_name="Old Trucking Co",
            employer_email="hr@oldtrucking.example.com",
            status=PevRequestStatus.sent,
            sent_from_email=CARRIER_INBOX_EMAIL,
            provider_message_id=OUTBOUND_MESSAGE_ID,
        )
        await pev.save(db)

        service = await _poll(
            db,
            inbox,
            _imap_payload(
                from_address="newsletter@example.org",
                in_reply_to=None,
                message_id="<unrelated-1@example.org>",
            ),
        )

        result = await db.exec(
            select(PevResponse).where(PevResponse.pev_request_id == pev.id)
        )
        assert result.first() is None
        service.process.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_capture_failure_does_not_block_unifiedchat_or_watermark(
        self, db: AsyncSession, admin_user: User
    ):
        """A correlation bug must not stall the inbox behind a stuck watermark."""
        _carrier, inbox = await _make_carrier_inbox(db, admin_user)
        payload = _imap_payload(
            from_address="hr@oldtrucking.example.com",
            in_reply_to=OUTBOUND_MESSAGE_ID,
            message_id="<reply-3@mail.example.com>",
        )

        service = MagicMock()
        service.process = AsyncMock()
        with (
            patch(
                f"{_TASK_MODULE}.asyncio.to_thread", AsyncMock(return_value=[payload])
            ),
            patch(f"{_INCOMING}.IncomingEmailService", return_value=service),
            patch(f"{_CHANNELS}.set_email_imap_uid") as set_uid,
            patch(
                "src.services.unifiedchat_service.compliance_inbound"
                ".capture_compliance_reply",
                AsyncMock(side_effect=RuntimeError("correlation exploded")),
            ),
            patch(f"{_TASK_MODULE}.logger") as logger,
        ):
            await uc_imap_poll._poll_one_inbox(db, AsyncMock(), inbox)

        assert [c.args[0] for c in logger.warning.call_args_list] == [
            "imap_poll_compliance_capture_failed"
        ]
        service.process.assert_awaited_once()
        set_uid.assert_called_once_with(inbox, 42)


class TestImapInsuranceReplyCapture:
    @pytest.mark.asyncio
    async def test_agent_reply_correlates_via_in_reply_to(
        self, db: AsyncSession, admin_user: User
    ):
        carrier, inbox = await _make_carrier_inbox(db, admin_user)
        driver = await _make_driver(db, carrier.id, admin_user)
        notification = InsuranceNotification(
            driver_id=driver.id,
            client_id=carrier.id,
            contact_email="agent@insurance.example.com",
            contact_name="Agent Smith",
            method="manual",
            send_count=1,
            sent_at=datetime.now(UTC),
            success=True,
            sent_from_email=CARRIER_INBOX_EMAIL,
            provider_message_id=OUTBOUND_MESSAGE_ID,
        )
        await notification.save(db)

        await _poll(
            db,
            inbox,
            _imap_payload(
                from_address="agent@insurance.example.com",
                in_reply_to=OUTBOUND_MESSAGE_ID,
                message_id="<ins-reply-1@mail.example.com>",
            ),
        )

        result = await db.exec(
            select(InsuranceResponse).where(
                InsuranceResponse.insurance_notification_id == notification.id
            )
        )
        assert result.first() is not None


PEV_SUBJECT = "Fleetmule PEV Request - Ivan Imap"
INSURANCE_SUBJECT = "IMAP Reply Carrier - New Driver Hire - Insurance Review Request"
SHARED_COUNTERPARTY = "office@shared.example.com"


class TestSharedCounterpartyAddress:
    """One address that is both the employer and the insurance agent.

    On a carrier inbox the usual correlation is the pair (inbox we sent from,
    address we wrote to) — the ids the other routes need are absent or, on an
    SMTP relay that rewrites ``Message-ID``, no longer the ones a reply quotes.
    When the same address received both a PEV request and an insurance notice
    from that inbox, both features have an equally good claim on every reply,
    and asking PEV first filed all of them as PEV responses.
    """

    async def _both_sent(
        self,
        db: AsyncSession,
        admin_user: User,
        *,
        pev_subject: str | None = PEV_SUBJECT,
        insurance_subject: str | None = INSURANCE_SUBJECT,
        pev_message_id: str | None = None,
        insurance_message_id: str | None = None,
        pev_sent_at: datetime | None = None,
        insurance_sent_at: datetime | None = None,
    ) -> tuple[UcInbox, PevRequest, InsuranceNotification]:
        carrier, inbox = await _make_carrier_inbox(db, admin_user)
        driver = await _make_driver(db, carrier.id, admin_user)

        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employer_name="Shared Office",
            employer_email=SHARED_COUNTERPARTY,
            status=PevRequestStatus.sent,
            sent_from_email=CARRIER_INBOX_EMAIL,
            provider_message_id=pev_message_id,
            subject=pev_subject,
        )
        await pev.save(db)
        attempt = PevAttempt(
            pev_request_id=pev.id,
            email_sent_to=SHARED_COUNTERPARTY,
            method=PevAttemptMethod.manual,
            sent_at=pev_sent_at or datetime(2026, 1, 1, tzinfo=UTC),
            success=True,
        )
        await attempt.save(db)

        notification = InsuranceNotification(
            driver_id=driver.id,
            client_id=carrier.id,
            contact_email=SHARED_COUNTERPARTY,
            contact_name="Shared Office",
            method="manual",
            send_count=1,
            sent_at=insurance_sent_at or datetime(2026, 2, 1, tzinfo=UTC),
            success=True,
            sent_from_email=CARRIER_INBOX_EMAIL,
            provider_message_id=insurance_message_id,
            subject=insurance_subject,
        )
        await notification.save(db)
        return inbox, pev, notification

    async def _responses(
        self, db: AsyncSession, pev: PevRequest, notification: InsuranceNotification
    ) -> tuple[PevResponse | None, InsuranceResponse | None]:
        pev_result = await db.exec(
            select(PevResponse).where(PevResponse.pev_request_id == pev.id)
        )
        ins_result = await db.exec(
            select(InsuranceResponse).where(
                InsuranceResponse.insurance_notification_id == notification.id
            )
        )
        return pev_result.first(), ins_result.first()

    @pytest.mark.asyncio
    async def test_insurance_reply_is_not_filed_as_a_pev_response(
        self, db: AsyncSession, admin_user: User
    ):
        inbox, pev, notification = await self._both_sent(db, admin_user)

        await _poll(
            db,
            inbox,
            _imap_payload(
                from_address=SHARED_COUNTERPARTY,
                in_reply_to=None,
                message_id="<shared-ins-reply@example.com>",
                subject=f"Re: {INSURANCE_SUBJECT}",
            ),
        )

        pev_response, ins_response = await self._responses(db, pev, notification)
        assert ins_response is not None
        assert pev_response is None

    @pytest.mark.asyncio
    async def test_pev_reply_from_the_same_address_still_lands_on_the_pev(
        self, db: AsyncSession, admin_user: User
    ):
        inbox, pev, notification = await self._both_sent(db, admin_user)

        await _poll(
            db,
            inbox,
            _imap_payload(
                from_address=SHARED_COUNTERPARTY,
                in_reply_to=None,
                message_id="<shared-pev-reply@example.com>",
                subject=f"Re: {PEV_SUBJECT}",
            ),
        )

        pev_response, ins_response = await self._responses(db, pev, notification)
        assert pev_response is not None
        assert ins_response is None

    @pytest.mark.asyncio
    async def test_in_reply_to_beats_the_other_feature_s_address_match(
        self, db: AsyncSession, admin_user: User
    ):
        """An id names one message; the address pair only names a counterparty."""
        inbox, pev, notification = await self._both_sent(
            db,
            admin_user,
            insurance_message_id=OUTBOUND_MESSAGE_ID,
            # Nothing to separate them on subject — the rank has to decide.
            pev_subject=None,
            insurance_subject=None,
        )

        await _poll(
            db,
            inbox,
            _imap_payload(
                from_address=SHARED_COUNTERPARTY,
                in_reply_to=OUTBOUND_MESSAGE_ID,
                message_id="<shared-threaded-reply@example.com>",
                subject="Re: your note",
            ),
        )

        pev_response, ins_response = await self._responses(db, pev, notification)
        assert ins_response is not None
        assert pev_response is None

    @pytest.mark.asyncio
    async def test_unrecognisable_subject_falls_back_to_the_latest_send(
        self, db: AsyncSession, admin_user: User
    ):
        """Older rows predate the stored subject; recency is all that's left."""
        inbox, pev, notification = await self._both_sent(
            db,
            admin_user,
            pev_subject=None,
            insurance_subject=None,
            pev_sent_at=datetime(2026, 3, 1, tzinfo=UTC),
            insurance_sent_at=datetime(2026, 2, 1, tzinfo=UTC),
        )

        await _poll(
            db,
            inbox,
            _imap_payload(
                from_address=SHARED_COUNTERPARTY,
                in_reply_to=None,
                message_id="<shared-bare-reply@example.com>",
                subject="following up",
            ),
        )

        pev_response, ins_response = await self._responses(db, pev, notification)
        assert pev_response is not None
        assert ins_response is None
