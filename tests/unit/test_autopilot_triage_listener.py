"""Tests for the listener that decides when a message gets triaged.

The interesting case is the phone call, because a call is two events: it is
persisted when it rings, carrying a placeholder, and updated minutes later when
its transcript lands. Getting this wrong is silent — the run happens, reads an
empty body, files an ``unclassified`` verdict, and the call is never looked at
again — so these pin down which event actually schedules the work.

Redis and Celery are mocked; the database is real, because every guard here is a
question about a row.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from fleetmule_core.models.autopilot import MessageCategory, MessageClassification
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services.autopilot import config_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.events.dispatcher import UcEventContext
from src.events.listeners.autopilot_triage import (
    TRIAGE_TASK_NAME,
    on_message_event_for_triage,
)
from src.events.types import UcEventType
from src.settings.settings import get_settings

pytestmark = pytest.mark.asyncio


class _AllowEveryCarrier(frozenset):
    """A stand-in for the pilot allowlist that answers yes to every carrier.

    A real ``set[int]`` cannot express "all", and the only thing the listener
    asks is ``carrier_id in ...`` — so answering that one question is the whole
    contract *here*. Subclasses ``frozenset`` so it stays the type the setting
    declares.

    It answers nothing else: ``pilot.pilot_carrier_ids`` copies the setting for
    its SQL caller, and copying this yields the empty set it really is. A test
    that drives the SLA sweep needs a real set of ids, which is what
    ``test_claim_autopilot`` uses.
    """

    def __contains__(self, item: object) -> bool:
        return True


_ALLOW_EVERY_CARRIER = _AllowEveryCarrier()


@pytest.fixture(autouse=True)
def _pilot_allowlist(monkeypatch):
    """Every carrier these tests create is in the pilot.

    What this file is about is the *eligibility* pre-flight — message type,
    readable content, already-read. The allowlist is a separate gate with its
    own tests in ``test_autopilot_pilot.py``, and left empty here every one of
    these would pass for the wrong reason: nothing enqueued, because nobody is
    in the pilot.
    """
    monkeypatch.setattr(
        get_settings(), "AUTOPILOT_CARRIER_ALLOWLIST", _ALLOW_EVERY_CARRIER
    )


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────


def _ctx(
    db: AsyncSession, *, event_type: UcEventType
) -> tuple[UcEventContext, MagicMock]:
    redis = AsyncMock()
    redis.set = AsyncMock(return_value=True)

    @asynccontextmanager
    async def _factory():
        yield db

    celery = MagicMock()
    celery.send_task = MagicMock()
    return (
        UcEventContext(
            redis=redis,
            db_session_factory=_factory,
            celery=celery,
            event_type=event_type,
        ),
        celery,
    )


async def _call_message(
    db: AsyncSession, usdot: str, *, transcript: str | None = None, summary: str = ""
) -> UcMessage:
    """A voice_call message in whatever state the call is currently in."""
    carrier = Client(name="Call Carrier", usdot_number=usdot)
    await carrier.save(db)
    await config_service.upsert(db, carrier.id, {"enabled": True})
    inbox = UcInbox(
        carrier_id=carrier.id, name="+15550000000", channel_type="phone_call"
    )
    await inbox.save(db)
    contact = UcContact(carrier_id=carrier.id, name="Adjuster", phone_number="+1555")
    await contact.save(db)
    conversation = UcConversation(
        carrier_id=carrier.id, inbox_id=inbox.id, contact_id=contact.id, display_id=1
    )
    await conversation.save(db)

    data: dict = {"call_sid": "CA1", "status": "ringing"}
    if transcript is not None:
        data["transcript"] = {"status": "ready", "dialogue": transcript}
    if summary:
        data["summary"] = {"summary": summary}

    message = UcMessage(
        carrier_id=carrier.id,
        conversation_id=conversation.id,
        inbox_id=inbox.id,
        message_type="incoming",
        channel_type="phone_call",
        content_type="voice_call",
        content="Incoming call from +15551234567",
        content_attributes={"data": data},
    )
    await message.save(db)
    return message


def _payload(message: UcMessage) -> dict:
    return {
        "message_id": message.id,
        "conversation_id": message.conversation_id,
        "message_type": "incoming",
    }


# ──────────────────────────────────────────────
# Calls
# ──────────────────────────────────────────────


class TestCallsWaitForTheirTranscript:
    async def test_a_ringing_call_is_not_triaged(self, db: AsyncSession):
        # The message exists from the moment the phone rings, and its content is
        # a placeholder. Classifying it here spends the message's one triage on
        # an empty body.
        message = await _call_message(db, "9910001")
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_not_called()

    async def test_the_transcript_landing_schedules_the_run(self, db: AsyncSession):
        message = await _call_message(
            db,
            "9910002",
            transcript="Adjuster: calling about claim CLM-4471, we need a statement.",
        )
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_UPDATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_called_once()
        args, kwargs = celery.send_task.call_args
        assert args[0] == TRIAGE_TASK_NAME
        assert kwargs["args"][0]["message_id"] == message.id

    async def test_a_summary_alone_is_enough(self, db: AsyncSession):
        # Transcription can fail. "The adjuster called about claim X" is still
        # something to classify.
        message = await _call_message(
            db, "9910003", summary="Adjuster called about the Rivera claim."
        )
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_UPDATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_called_once()


# ──────────────────────────────────────────────
# One triage per message
# ──────────────────────────────────────────────


class TestAMessageIsOnlyReadOnce:
    async def test_an_already_classified_message_is_not_re_triaged(
        self, db: AsyncSession
    ):
        # Status flips, read receipts and the summary arriving after the
        # transcript all dispatch MESSAGE_UPDATED. None of them is a second
        # piece of correspondence.
        message = await _call_message(
            db, "9910004", transcript="…the claim number is 4471."
        )
        row = MessageClassification(
            carrier_id=message.carrier_id,
            message_id=message.id,
            conversation_id=message.conversation_id,
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            confidence=0.9,
            model_version="test",
            above_confidence_floor=True,
        )
        await row.save(db)
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_UPDATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_not_called()

    async def test_an_unclassified_verdict_earns_a_second_look(self, db: AsyncSession):
        # "Unclassified" is the marker for a message we could not read — which
        # is exactly what a call triaged while it was ringing left behind. When
        # the transcript arrives, that message deserves another pass.
        message = await _call_message(
            db, "9910005", transcript="Adjuster: claim CLM-9."
        )
        row = MessageClassification(
            carrier_id=message.carrier_id,
            message_id=message.id,
            conversation_id=message.conversation_id,
            category=MessageCategory.unclassified,
            subtype="unknown",
            confidence=0.0,
            model_version="test",
            above_confidence_floor=False,
        )
        await row.save(db)
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_UPDATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_called_once()

    async def test_the_enqueue_key_stops_a_second_event(self, db: AsyncSession):
        message = await _call_message(
            db, "9910006", transcript="Adjuster: claim CLM-9."
        )
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_UPDATED)
        ctx.redis.set = AsyncMock(return_value=False)  # key already held

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_not_called()


# ──────────────────────────────────────────────
# The pilot allowlist
# ──────────────────────────────────────────────


class TestThePilotAllowlist:
    """The pre-flight refuses a carrier nobody is paying to read.

    Only a cost optimisation — ``triage_service`` re-checks all three gates and
    is the authority — but it is what keeps a carrier the service would refuse
    from costing a queued Celery task, and a log line, per inbound message.
    Both refusals are covered here, because they are refused for different
    reasons: ops has not put the carrier in the pilot, or the carrier has not
    switched autopilot on.
    """

    async def _message(self, db: AsyncSession, usdot: str) -> UcMessage:
        carrier = Client(name="Pilot Carrier", usdot_number=usdot)
        await carrier.save(db)
        await config_service.upsert(db, carrier.id, {"enabled": True})
        inbox = UcInbox(carrier_id=carrier.id, name="ops", channel_type="sms")
        await inbox.save(db)
        contact = UcContact(carrier_id=carrier.id, name="Adjuster")
        await contact.save(db)
        conversation = UcConversation(
            carrier_id=carrier.id,
            inbox_id=inbox.id,
            contact_id=contact.id,
            display_id=1,
        )
        await conversation.save(db)
        message = UcMessage(
            carrier_id=carrier.id,
            conversation_id=conversation.id,
            inbox_id=inbox.id,
            message_type="incoming",
            channel_type="sms",
            content="We are opening a claim for yesterday's collision.",
        )
        await message.save(db)
        return message

    async def test_a_carrier_outside_the_pilot_is_not_enqueued(
        self, db: AsyncSession, monkeypatch
    ):
        monkeypatch.setattr(get_settings(), "AUTOPILOT_CARRIER_ALLOWLIST", set())
        message = await self._message(db, "9930001")
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_not_called()

    async def test_a_carrier_inside_it_is(self, db: AsyncSession, monkeypatch):
        """The exemption's other side — a pre-flight that refuses everyone is
        not an optimisation, it is the feature switched off."""
        message = await self._message(db, "9930002")
        monkeypatch.setattr(
            get_settings(), "AUTOPILOT_CARRIER_ALLOWLIST", {message.carrier_id}
        )
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_called_once()

    async def test_a_carrier_that_has_not_switched_it_on_is_not_enqueued(
        self, db: AsyncSession, monkeypatch
    ):
        """Allowlisted by ops, switched off by the carrier.

        The state a pilot sits in between those two edits, and the one the
        allowlist check alone does not cover: the task would be queued, run,
        and do nothing but log — once per inbound message, for as long as the
        carrier leaves the switch alone.
        """
        message = await self._message(db, "9930003")
        await config_service.upsert(db, message.carrier_id, {"enabled": False})
        monkeypatch.setattr(
            get_settings(), "AUTOPILOT_CARRIER_ALLOWLIST", {message.carrier_id}
        )
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_not_called()


# ──────────────────────────────────────────────
# The other channels
# ──────────────────────────────────────────────


class TestTextChannels:
    async def _text_message(
        self, db: AsyncSession, usdot: str, *, channel: str, content: str
    ) -> UcMessage:
        carrier = Client(name="Text Carrier", usdot_number=usdot)
        await carrier.save(db)
        await config_service.upsert(db, carrier.id, {"enabled": True})
        inbox = UcInbox(carrier_id=carrier.id, name="ops", channel_type=channel)
        await inbox.save(db)
        contact = UcContact(carrier_id=carrier.id, name="Adjuster")
        await contact.save(db)
        conversation = UcConversation(
            carrier_id=carrier.id,
            inbox_id=inbox.id,
            contact_id=contact.id,
            display_id=1,
        )
        await conversation.save(db)
        message = UcMessage(
            carrier_id=carrier.id,
            conversation_id=conversation.id,
            inbox_id=inbox.id,
            message_type="incoming",
            channel_type=channel,
            content=content,
        )
        await message.save(db)
        return message

    @pytest.mark.parametrize("channel", ["sms", "telegram"])
    async def test_a_text_is_triaged_on_arrival(self, db: AsyncSession, channel: str):
        message = await self._text_message(
            db,
            f"992000{len(channel)}",
            channel=channel,
            content="We are opening a claim for yesterday's collision.",
        )
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_called_once()

    async def test_an_empty_message_is_not_triaged(self, db: AsyncSession):
        message = await self._text_message(db, "9920003", channel="sms", content="")
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_not_called()

    async def test_a_blocked_senders_reply_is_not_triaged(self, db: AsyncSession):
        # A sender rule blocks them, but the thread was already live, so the
        # reply is published — flagged, for this listener to leave alone.
        message = await self._text_message(
            db, "9920005", channel="email", content="We are opening a claim."
        )
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)

        payload = _payload(message) | {"sender_filtered": True}
        await on_message_event_for_triage(payload, ctx)

        celery.send_task.assert_not_called()

    async def test_an_outgoing_message_is_not_triaged(self, db: AsyncSession):
        message = await self._text_message(
            db, "9920004", channel="sms", content="We will call you back."
        )
        message.message_type = "outgoing"
        await message.save(db)
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)

        payload = _payload(message) | {"message_type": "outgoing"}
        await on_message_event_for_triage(payload, ctx)

        celery.send_task.assert_not_called()


class TestThePlatformSwitch:
    """``APP_AUTOPILOT_ENABLED`` off means Molly does not read the inbox.

    Checked here as well as in the triage service, and first: the listener runs
    on every inbound message platform-wide, so the cheap exit belongs ahead of
    the DB round-trip and the Redis write, not after them.
    """

    async def _text_message(self, db: AsyncSession, usdot: str) -> UcMessage:
        carrier = Client(name="Switch Carrier", usdot_number=usdot)
        await carrier.save(db)
        await config_service.upsert(db, carrier.id, {"enabled": True})
        inbox = UcInbox(carrier_id=carrier.id, name="ops", channel_type="sms")
        await inbox.save(db)
        contact = UcContact(carrier_id=carrier.id, name="Adjuster")
        await contact.save(db)
        conversation = UcConversation(
            carrier_id=carrier.id,
            inbox_id=inbox.id,
            contact_id=contact.id,
            display_id=1,
        )
        await conversation.save(db)
        message = UcMessage(
            carrier_id=carrier.id,
            conversation_id=conversation.id,
            inbox_id=inbox.id,
            message_type="incoming",
            channel_type="sms",
            content="We are opening a claim for yesterday's collision.",
        )
        await message.save(db)
        return message

    async def test_nothing_is_enqueued_while_the_switch_is_off(
        self, db: AsyncSession, monkeypatch
    ):
        from src.settings import get_settings

        message = await self._text_message(db, "9921001")
        ctx, celery = _ctx(db, event_type=UcEventType.MESSAGE_CREATED)
        monkeypatch.setattr(get_settings(), "AUTOPILOT_ENABLED", False)

        await on_message_event_for_triage(_payload(message), ctx)

        celery.send_task.assert_not_called()
        # Not even the idempotency key: an exit this early leaves no trace, so
        # flipping the switch on does not have to wait out a 15-minute TTL.
        ctx.redis.set.assert_not_called()
