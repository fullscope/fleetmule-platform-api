from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType

from .autopilot_triage import on_message_created_for_triage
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
    # the carrier's policy allows. MESSAGE_CREATED only — unlike the analysis
    # pass, this is per-message and must not re-run on status/read-receipt
    # updates.
    dispatcher.register(UcEventType.MESSAGE_CREATED, on_message_created_for_triage)
