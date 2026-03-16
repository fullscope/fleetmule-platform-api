from pydantic import ConfigDict
from sqlmodel import SQLModel


class BotAllowedGroupCreate(SQLModel):
    telegram_group_id: str
    telegram_group_title: str | None = None


class BotAllowedGroupRead(SQLModel):
    id: int
    telegram_group_id: str
    telegram_group_title: str | None
    client_id: int
    added_by_user_id: int | None
    is_active: bool


class BotAllowedGroupUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    telegram_group_title: str | None = None
    is_active: bool | None = None
