# UC models — re-exported from fleetmule-core so SQLModel.metadata discovers them.
from fleetmule_core.models.document_request import DocumentRequest  # noqa: F401
from fleetmule_core.models.irp_data import VehicleIrpData  # noqa: F401
from fleetmule_core.models.uc_automation_rule import UcAutomationRule  # noqa: F401
from fleetmule_core.models.uc_channel_phone import ChannelPhone  # noqa: F401
from fleetmule_core.models.uc_channel_telegram import ChannelTelegram  # noqa: F401
from fleetmule_core.models.uc_contact import UcContact  # noqa: F401
from fleetmule_core.models.uc_contact_inbox import UcContactInbox  # noqa: F401
from fleetmule_core.models.uc_conversation import (  # noqa: F401
    ConversationStatus,
    UcConversation,
)
from fleetmule_core.models.uc_conversation_member import (
    UcConversationMember,  # noqa: F401
)
from fleetmule_core.models.uc_conversation_participant import (
    UcConversationParticipant,  # noqa: F401
)
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxMember  # noqa: F401
from fleetmule_core.models.uc_message import (  # noqa: F401
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)

# Usage tracking models — available once fleetmule-core feat/usage-limits is merged.
try:
    from fleetmule_core.models.carrier_usage_limit import (
        CarrierUsageLimit,  # noqa: F401
    )
    from fleetmule_core.models.usage_record import UsageRecord  # noqa: F401

    _USAGE_MODELS_AVAILABLE = True
except ImportError:
    _USAGE_MODELS_AVAILABLE = False

__all__ = [
    "DocumentRequest",
    "VehicleIrpData",
    "UcAutomationRule",
    "ChannelPhone",
    "ChannelTelegram",
    "UcContact",
    "UcContactInbox",
    "UcConversation",
    "ConversationStatus",
    "UcConversationMember",
    "UcConversationParticipant",
    "UcInbox",
    "UcInboxMember",
    "UcMessage",
    "ChannelType",
    "ContentType",
    "MessageStatus",
    "MessageType",
]
