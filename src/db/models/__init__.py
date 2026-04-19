"""UC models — imported here so SQLModel.metadata discovers them.

All non-UC models live in fleetmule_core.  The UC tables are
managed by this repo's alembic-free setup and are discovered
by the conftest.py SQLModel.metadata.create_all() call in tests.
"""

from src.db.models.uc_automation_rule import UcAutomationRule  # noqa: F401
from src.db.models.uc_channel_phone import ChannelPhone  # noqa: F401
from src.db.models.uc_channel_telegram import ChannelTelegram  # noqa: F401
from src.db.models.uc_contact import UcContact  # noqa: F401
from src.db.models.uc_contact_inbox import UcContactInbox  # noqa: F401
from src.db.models.uc_conversation import (  # noqa: F401
    ConversationStatus,
    UcConversation,
)
from src.db.models.uc_conversation_participant import (
    UcConversationParticipant,  # noqa: F401
)
from src.db.models.uc_inbox import UcInbox, UcInboxMember  # noqa: F401
from src.db.models.uc_message import (  # noqa: F401
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)

__all__ = [
    "UcAutomationRule",
    "ChannelPhone",
    "ChannelTelegram",
    "UcContact",
    "UcContactInbox",
    "UcConversation",
    "ConversationStatus",
    "UcConversationParticipant",
    "UcInbox",
    "UcInboxMember",
    "UcMessage",
    "ChannelType",
    "ContentType",
    "MessageStatus",
    "MessageType",
]
