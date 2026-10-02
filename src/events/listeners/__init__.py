from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType

from .appointment_reply import on_message_event_for_appointment_reply
from .autopilot_triage import on_message_event_for_triage
from .chains_outreach_reply import on_message_event_for_chains_reply
from .conversation_analysis import on_message_event_for_analysis
from .uc_realtime_listener import on_realtime_event


def register_listeners(dispatcher: UcEventDispatcher):
    """Register all event listeners with the dispatcher."""
    for event_type in (UcEventType.MESSAGE_CREATED, UcEventType.CONVERSATION_CREATED):
        dispatcher.register(event_type, on_realtime_event)

    dispatcher.register(UcEventType.CONVERSATION_STATUS_CHANGED, on_realtime_event)
    dispatcher.register(UcEventType.CONVERSATION_UPDATED, on_realtime_event)
    dispatcher.register(UcEventType.CONTACT_UPDATED, on_realtime_event)
    dispatcher.register(UcEventType.INBOX_UPDATED, on_realtime_event)
    dispatcher.register(UcEventType.MESSAGE_UPDATED, on_realtime_event)
    dispatcher.register(UcEventType.CALL_STATUS_UPDATED, on_realtime_event)

    # AI conversation-analysis trigger: schedule a single debounced Celery task
    # (summary + task creation in one pass) whenever new message content appears
    # in a conversation with a carrier or a linked driver.
    dispatcher.register(UcEventType.MESSAGE_CREATED, on_message_event_for_analysis)
    dispatcher.register(UcEventType.MESSAGE_UPDATED, on_message_event_for_analysis)

    # Molly Autopilot triage: classify each inbound message and act as far as
    # the carrier's policy allows. Registered on updates as well as creation
    # because a phone call is persisted while it is still ringing and only gains
    # a readable body when its transcript lands on a MESSAGE_UPDATED. The
    # listener's own guards keep that from re-running on status flips and read
    # receipts — a message with a real classification is never triaged twice.
    dispatcher.register(UcEventType.MESSAGE_CREATED, on_message_event_for_triage)
    dispatcher.register(UcEventType.MESSAGE_UPDATED, on_message_event_for_triage)

    # Winter-chain outreach: a driver asked about chains has their next inbound
    # message read as the answer. Updates too, for a driver who calls back: the
    # call's transcript lands on a MESSAGE_UPDATED, as for triage above.
    dispatcher.register(UcEventType.MESSAGE_CREATED, on_message_event_for_chains_reply)
    dispatcher.register(UcEventType.MESSAGE_UPDATED, on_message_event_for_chains_reply)

    # Orientation and road-test confirmations: a driver reminded of one has
    # their next inbound message read as the answer. Updates too, for a call
    # back, as above.
    dispatcher.register(
        UcEventType.MESSAGE_CREATED, on_message_event_for_appointment_reply
    )
    dispatcher.register(
        UcEventType.MESSAGE_UPDATED, on_message_event_for_appointment_reply
    )
