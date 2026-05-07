from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType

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
