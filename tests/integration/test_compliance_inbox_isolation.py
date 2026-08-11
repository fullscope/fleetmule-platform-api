"""The PEV / insurance inboxes must never spill into UnifiedChat.

Those mailboxes are platform-owned and shared by every carrier. A reply that
lands there but correlates to no request used to fall through to
``IncomingEmailService``, which files the thread onto whichever carrier already
claims the sender as a contact — exposing one carrier's compliance reply to
another. The worker now fails closed instead.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from sqlalchemy.ext.asyncio import AsyncSession

from src.workers.tasks import uc_email

COMPLIANCE_ADDRESS = "molly@fleetmule.com"


@asynccontextmanager
async def _fake_db_ctx(db: AsyncSession):
    """Stand in for the worker's own engine/session with the test session."""
    yield db, MagicMock()


def _payload(to_address: str) -> dict:
    return {
        "to_addresses": [to_address],
        "cc_addresses": [],
        "from_address": "hr@oldtrucking.example.com",
        "subject": "Re: Fleetmule PEV Request",
        "body_text": "Yes, they worked here.",
        "body_html": "",
        "message_id": "msg-uncorrelated-1",
        "thread_id": "",
        "in_reply_to": None,
        "attachments": [],
        "inbox_id": None,
        "preview": "",
    }


@pytest.fixture
def incoming_email_spy():
    """Patch IncomingEmailService so we can assert whether UnifiedChat ran."""
    service = MagicMock()
    service.return_value.process = AsyncMock()
    with patch(
        "src.services.unifiedchat_service.email.incoming.IncomingEmailService",
        service,
    ):
        yield service


@pytest.fixture
def reserved_compliance_inbox():
    """Configure exactly one compliance inbox, independent of env settings."""
    with patch(
        "fleetmule_core.services.compliance_inbox.compliance_inbox_addresses",
        return_value={COMPLIANCE_ADDRESS},
    ):
        yield


class TestUncorrelatedComplianceReplyIsDropped:
    @pytest.mark.asyncio
    async def test_uncorrelated_reply_to_compliance_inbox_never_reaches_unifiedchat(
        self,
        db: AsyncSession,
        incoming_email_spy,
        reserved_compliance_inbox,
    ):
        # The compliance address is also a real UnifiedChat inbox — exactly the
        # situation that made the leak possible.
        inbox = UcInbox(
            name="Fleetmule Platform",
            type=UcInboxType.primary,
            carrier_id=None,
            email=COMPLIANCE_ADDRESS,
        )
        await inbox.save(db)

        with patch.object(
            uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
        ):
            await uc_email._process_inbound_email_async(_payload(COMPLIANCE_ADDRESS))

        incoming_email_spy.assert_not_called()

    @pytest.mark.asyncio
    async def test_plus_tagged_compliance_address_is_also_dropped(
        self,
        db: AsyncSession,
        incoming_email_spy,
        reserved_compliance_inbox,
    ):
        """A reply-tag whose signature no longer verifies still must not leak."""
        inbox = UcInbox(
            name="Fleetmule Platform",
            type=UcInboxType.primary,
            carrier_id=None,
            email=COMPLIANCE_ADDRESS,
        )
        await inbox.save(db)

        with patch.object(
            uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
        ):
            await uc_email._process_inbound_email_async(
                _payload("molly+pev-999-deadbeef@fleetmule.com")
            )

        incoming_email_spy.assert_not_called()

    @pytest.mark.asyncio
    async def test_ordinary_carrier_email_still_routes_to_unifiedchat(
        self,
        db: AsyncSession,
        incoming_email_spy,
        reserved_compliance_inbox,
    ):
        """The guard is scoped to compliance inboxes — normal mail is untouched."""
        inbox = UcInbox(
            name="Carrier Support",
            type=UcInboxType.custom,
            email="support@carrier.example.com",
        )
        await inbox.save(db)

        with patch.object(
            uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
        ):
            await uc_email._process_inbound_email_async(
                _payload("support@carrier.example.com")
            )

        incoming_email_spy.assert_called_once()
        incoming_email_spy.return_value.process.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_empty_reserved_set_falls_through(
        self,
        db: AsyncSession,
        incoming_email_spy,
    ):
        """Proves the guard — not something else — is what stops the leak.

        Only the reserved set is emptied; the identical message then reaches
        UnifiedChat. Real deployments can't hit this: ``Settings.email_inboxes``
        hard-codes ``pev=molly@fleetmule.com``, which the core-side
        ``TestGuardIsArmedByDefault`` pins.
        """
        inbox = UcInbox(
            name="Fleetmule Platform",
            type=UcInboxType.primary,
            carrier_id=None,
            email=COMPLIANCE_ADDRESS,
        )
        await inbox.save(db)

        with (
            patch(
                "fleetmule_core.services.compliance_inbox.compliance_inbox_addresses",
                return_value=set(),
            ),
            patch.object(
                uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
            ),
        ):
            await uc_email._process_inbound_email_async(_payload(COMPLIANCE_ADDRESS))

        incoming_email_spy.assert_called_once()

    @pytest.mark.asyncio
    async def test_compliance_cc_does_not_block_a_carrier_addressed_email(
        self,
        db: AsyncSession,
        incoming_email_spy,
        reserved_compliance_inbox,
    ):
        """Only the delivery (To) addresses gate the drop, not a CC."""
        inbox = UcInbox(
            name="Carrier Support",
            type=UcInboxType.custom,
            email="support@carrier.example.com",
        )
        await inbox.save(db)

        payload = _payload("support@carrier.example.com")
        payload["cc_addresses"] = [COMPLIANCE_ADDRESS]

        with patch.object(
            uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)
        ):
            await uc_email._process_inbound_email_async(payload)

        incoming_email_spy.assert_called_once()
