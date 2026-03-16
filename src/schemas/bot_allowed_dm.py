from pydantic import ConfigDict
from sqlmodel import SQLModel


class BotAllowedDMCreate(SQLModel):
    telegram_user_id: str
    display_name: str | None = None


class BotAllowedDMRead(SQLModel):
    id: int
    telegram_user_id: str
    display_name: str | None
    client_id: int
    added_by_user_id: int | None
    is_active: bool


class BotAllowedDMUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    display_name: str | None = None
    is_active: bool | None = None
