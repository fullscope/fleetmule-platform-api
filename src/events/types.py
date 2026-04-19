from enum import StrEnum


class UcEventType(StrEnum):
    MESSAGE_CREATED = "unifiedchat.message.created"
    CONVERSATION_CREATED = "unifiedchat.conversation.created"
    CONVERSATION_UPDATED = "unifiedchat.conversation.updated"
    CONVERSATION_STATUS_CHANGED = "unifiedchat.conversation.status_changed"
    INBOX_UPDATED = "unifiedchat.inbox.updated"
    CONTACT_UPDATED = "unifiedchat.contact.updated"
    MESSAGE_UPDATED = "unifiedchat.message.updated"
    CALL_STATUS_UPDATED = "unifiedchat.call.status_updated"
