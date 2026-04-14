from datetime import datetime

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.unifiedchat.models.conversation import ConversationStatus
from src.unifiedchat.schemas.contact import ContactRead
from src.unifiedchat.schemas.inbox import InboxRead
from src.unifiedchat.schemas.message import MessageRead


class ConversationCreate(SQLModel):
    inbox_id: int
    contact_id: int
    status: str = ConversationStatus.pending
    assignee_id: int | None = None
    additional_attributes: dict | None = None


class ConversationUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    status: str | None = None
    assignee_id: int | None = None
    team_id: int | None = None
    priority: int | None = None
    snoozed_until: str | None = None


class ConversationRead(SQLModel):
    id: int
    account_id: int | None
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
