"""Dependencies for cron agent execution."""

from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession


@dataclass
class CronAgentDeps:
    db: AsyncSession
    client_id: int
    client_name: str
    telegram_chat_ids: list[str] | None = None
    email_recipients: list[str] | None = None
    agent_delivered_channels: set[str] = field(default_factory=set)
