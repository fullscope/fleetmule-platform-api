"""Inbound email reaches every inbox it was delivered to.

The inbox used to be matched on the first ``To`` address only, case-sensitively,
so mail on which the inbox was Cc'd, Bcc'd, second in ``To``, or spelled in
another case was dropped as addressed to no inbox.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from sqlalchemy.ext.asyncio import AsyncSession
from structlog.testing import capture_logs

from src.workers.tasks import uc_email

COMPLIANCE_ADDRESS = "molly@fleetmule.com"


@asynccontextmanager
async def _fake_db_ctx(db: AsyncSession):
    yield db, MagicMock()


def _payload(**fields) -> dict:
    """A flat AgentMail-style payload; extra fields use AgentMail's own keys."""
    payload = {
        "to_addresses": [],
        "cc_addresses": [],
        "from_address": "broker@shipper.com",
        "subject": "Load 42",
        "body_text": "Ready at 3.",
        "body_html": "",
        "message_id": "<m1@shipper.com>",
        "thread_id": "",
        "in_reply_to": None,
        "attachments": [],
        "inbox_id": None,
        "preview": "",
    }
    payload.update(fields)
    return payload


@pytest.fixture
def ingested():
    """The inboxes ``IncomingEmailService`` was run for, in order."""
    seen: list[int] = []

    def build(*, db, inbox, dispatcher):
        seen.append(inbox.id)
        service = MagicMock()
        service.process = AsyncMock()
        return service

    with (
        patch(
            "src.services.unifiedchat_service.email.incoming.IncomingEmailService",
            side_effect=build,
        ),
        patch(
            "fleetmule_core.services.compliance_inbox.compliance_inbox_addresses",
            return_value={COMPLIANCE_ADDRESS},
        ),
    ):
        yield seen


async def _inbox(db: AsyncSession, email: str, **fields) -> UcInbox:
    inbox = UcInbox(name=email, type=UcInboxType.custom, email=email, **fields)
    await inbox.save(db)
    return inbox


async def _route(db: AsyncSession, payload: dict, provider: str = "agentmail"):
    with patch.object(uc_email, "get_async_db_with_factory", lambda: _fake_db_ctx(db)):
        await uc_email._process_inbound_email_async(payload, provider)


class TestEveryRecipientIsMatched:
    async def test_an_inbox_on_cc(self, db: AsyncSession, ingested):
        inbox = await _inbox(db, "dispatch@carrier.example.com")

        await _route(
            db,
            _payload(
                to_addresses=["someone@shipper.com"],
                cc_addresses=["dispatch@carrier.example.com"],
            ),
        )

        assert ingested == [inbox.id]

    async def test_an_inbox_on_bcc(self, db: AsyncSession, ingested):
        inbox = await _inbox(db, "dispatch@carrier.example.com")

        await _route(
            db,
            _payload(
                to_addresses=["someone@shipper.com"],
                bcc=["dispatch@carrier.example.com"],
            ),
        )

        assert ingested == [inbox.id]

    async def test_an_inbox_named_only_by_the_delivering_server(
        self, db: AsyncSession, ingested
    ):
        inbox = await _inbox(db, "dispatch@carrier.example.com")

        await _route(
            db,
            _payload(
                to_addresses=["undisclosed-recipients:;"],
                headers={"Delivered-To": "dispatch@carrier.example.com"},
            ),
        )

        assert ingested == [inbox.id]

    async def test_an_inbox_second_in_to(self, db: AsyncSession, ingested):
        inbox = await _inbox(db, "dispatch@carrier.example.com")

        await _route(
            db,
            _payload(
                to_addresses=["someone@shipper.com", "dispatch@carrier.example.com"]
            ),
        )

        assert ingested == [inbox.id]

    async def test_an_address_in_another_case(self, db: AsyncSession, ingested):
        inbox = await _inbox(db, "Dispatch@Carrier.example.com")

        await _route(db, _payload(to_addresses=["DISPATCH@carrier.EXAMPLE.com"]))

        assert ingested == [inbox.id]

    async def test_two_inboxes_each_get_the_message(self, db: AsyncSession, ingested):
        first = await _inbox(db, "dispatch@carrier.example.com")
        second = await _inbox(db, "safety@carrier.example.com")

        await _route(
            db,
            _payload(
                to_addresses=["safety@carrier.example.com"],
                cc_addresses=["dispatch@carrier.example.com"],
            ),
        )

        # In the order the message names them.
        assert ingested == [second.id, first.id]

    async def test_agentmail_names_the_mailbox_it_delivered_to(
        self, db: AsyncSession, ingested
    ):
        await _inbox(db, "someone-else@carrier.example.com")
        inbox = await _inbox(
            db,
            "dispatch@carrier.example.com",
            agentmail_mailbox_id="dispatch@agentmail.to",
        )

        await _route(
            db,
            _payload(
                to_addresses=["list@shipper.com"], inbox_id="dispatch@agentmail.to"
            ),
        )

        assert ingested == [inbox.id]

    async def test_the_shared_compliance_mailbox_on_cc_is_not_an_inbox(
        self, db: AsyncSession, ingested
    ):
        # The compliance mailbox serves every carrier; mail reaching it is
        # answered through the record it correlates to, never filed as a
        # conversation.
        await UcInbox(
            name="Platform",
            type=UcInboxType.primary,
            carrier_id=None,
            email=COMPLIANCE_ADDRESS,
        ).save(db)
        inbox = await _inbox(db, "dispatch@carrier.example.com")

        await _route(
            db,
            _payload(
                to_addresses=["dispatch@carrier.example.com"],
                cc_addresses=[COMPLIANCE_ADDRESS],
            ),
        )

        assert ingested == [inbox.id]

    async def test_mail_for_no_inbox_is_logged_by_domain_only(
        self, db: AsyncSession, ingested
    ):
        with capture_logs() as logs:
            await _route(db, _payload(to_addresses=["gone@carrier.example.com"]))

        assert ingested == []
        [dropped] = [e for e in logs if e["event"] == "email_ignored_no_inbox"]
        assert dropped["log_level"] == "warning"
        assert dropped["recipient_domains"] == ["carrier.example.com"]
        assert "gone@carrier.example.com" not in str(dropped)


class TestRecipientsAreNormalized:
    def test_agentmail_bcc_and_delivered_to(self):
        payload = uc_email._normalize_payload(
            {
                "message": {
                    "from": "Broker <broker@shipper.com>",
                    "to": ["list@shipper.com"],
                    "bcc": ["Dispatch <dispatch@carrier.example.com>"],
                    "headers": {"Delivered-To": "safety@carrier.example.com"},
                }
            }
        )

        assert payload["bcc_addresses"] == ["dispatch@carrier.example.com"]
        assert payload["envelope_recipients"] == ["safety@carrier.example.com"]

    def test_resend_bcc(self):
        payload = uc_email._normalize_resend_payload(
            {
                "data": {
                    "to": ["list@shipper.com"],
                    "bcc": ["dispatch@carrier.example.com"],
                }
            }
        )

        assert payload["bcc_addresses"] == ["dispatch@carrier.example.com"]
