from datetime import datetime

from fleetmule_core.models.uc_conversation import ConversationStatus
from pydantic import BaseModel, ConfigDict

from src.schemas.uc_contact import ContactRead
from src.schemas.uc_inbox import InboxRead
from src.schemas.uc_message import MessageRead


class ConversationCreate(BaseModel):
    inbox_id: int
    contact_id: int
    status: str = ConversationStatus.pending
    assignee_id: int | None = None
    additional_attributes: dict | None = None


class ConversationUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str | None = None
    assignee_id: int | None = None
    team_id: int | None = None
    priority: int | None = None
    snoozed_until: str | None = None
    # Carrier owner/admin only — enforced in the update endpoint.
    ai_task_creation_enabled: bool | None = None


class ConversationMemberRead(BaseModel):
    """A staff user assigned to a conversation, with display info for avatars."""

    model_config = ConfigDict(from_attributes=True)

    user_id: int
    first_name: str | None = None
    last_name: str | None = None
    email: str | None = None
    avatar_url: str | None = None


class ConversationMemberCreate(BaseModel):
    user_id: int


class ConversationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    carrier_id: int | None
    inbox_id: int
    contact_id: int
    assignee_id: int | None
    display_id: int
    status: str
    identifier: str | None
    additional_attributes: dict
    priority: int | None
    created_at: datetime
    updated_at: datetime | None
    unread_count: int = 0
    last_message: MessageRead | None = None
    contact: ContactRead | None = None
    inbox: InboxRead | None = None
    telegram_chat_type: str | None = None
    telegram_chat_title: str | None = None
    ai_task_creation_enabled: bool = True
    members: list[ConversationMemberRead] = []
