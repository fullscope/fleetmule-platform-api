from sqlmodel import SQLModel


class InboxRead(SQLModel):
    id: int
    name: str
    greeting_enabled: bool
    enable_auto_assignment: bool
    lock_to_single_conversation: bool
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
