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


class AgentEventType(StrEnum):
    """What changed about an agent action, for a browser to refetch.

    The channels ``fleetmule_core.services.agent_actions.events`` publishes on,
    from this API and from the Telegram bot. Declared here as well so the socket
    subscribes at a core pin that predates them; a unit test holds the two equal.
    """

    ACTION_PROPOSED = "agent.action.proposed"
    ACTION_DECIDED = "agent.action.decided"
    ACTION_EXECUTED = "agent.action.executed"
    ACTION_UNDONE = "agent.action.undone"
    DIGEST_READY = "agent.digest.ready"
