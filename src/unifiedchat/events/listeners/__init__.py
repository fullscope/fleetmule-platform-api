from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType

from .automation_rule_listener import on_automation_event
from .notification_listener import on_notification_event
from .realtime_listener import on_realtime_event
from .reporting_listener import on_reporting_event
from .channel_delivery_listener import on_channel_delivery_event
from .webhook_listener import on_webhook_event


def register_listeners(dispatcher: EventDispatcher):
    """Register all event listeners with the dispatcher."""
    for event_type in (EventType.MESSAGE_CREATED, EventType.CONVERSATION_CREATED):
        dispatcher.register(event_type, on_automation_event)
        dispatcher.register(event_type, on_webhook_event)
        dispatcher.register(event_type, on_realtime_event)
        dispatcher.register(event_type, on_notification_event)
        dispatcher.register(event_type, on_reporting_event)

    dispatcher.register(EventType.MESSAGE_CREATED, on_channel_delivery_event)

    dispatcher.register(EventType.CONVERSATION_STATUS_CHANGED, on_realtime_event)
    dispatcher.register(EventType.CONVERSATION_UPDATED, on_realtime_event)
    dispatcher.register(EventType.INBOX_UPDATED, on_realtime_event)
    dispatcher.register(EventType.MESSAGE_UPDATED, on_realtime_event)
    dispatcher.register(EventType.CALL_STATUS_UPDATED, on_realtime_event)
