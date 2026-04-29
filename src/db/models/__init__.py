# UC models — re-exported from fleetmule-core so SQLModel.metadata discovers them.
from fleetmule_core.models.uc_automation_rule import UcAutomationRule
from fleetmule_core.models.uc_channel_phone import ChannelPhone
from fleetmule_core.models.uc_channel_telegram import ChannelTelegram
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from fleetmule_core.models.uc_conversation import (
    ConversationStatus,
    UcConversation,
)
from fleetmule_core.models.uc_conversation_participant import (
    UcConversationParticipant,
)
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxMember
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)

__all__ = [
    "ChannelPhone",
    "ChannelTelegram",
    "ChannelType",
    "ContentType",
    "ConversationStatus",
    "MessageStatus",
    "MessageType",
    "UcAutomationRule",
    "UcContact",
    "UcContactInbox",
    "UcConversation",
    "UcConversationParticipant",
    "UcInbox",
    "UcInboxMember",
    "UcMessage",
]
