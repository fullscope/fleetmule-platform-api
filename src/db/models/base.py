from datetime import UTC, datetime
from typing import Any, TypeVar

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import Field, SQLModel, select

T = TypeVar("T", bound="SQLModel")


class TimestampMixin(SQLModel):
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        nullable=False,
        sa_type=sa.DateTime(timezone=True),
    )
    updated_at: datetime | None = Field(
        default=None,
        sa_type=sa.DateTime(timezone=True),
        sa_column_kwargs={"onupdate": lambda: datetime.now(UTC)},
    )


class CRUDMixin:
    """
    Adds 'Active Record' style methods (save, delete, find) to the model.
    """

    @classmethod
    async def find(cls: type[T], session: AsyncSession, id: Any) -> T | None:
        """Find a record by primary key.

        ``id`` is intentionally typed as ``Any`` to support int, str, and UUID
        primary keys uniformly. SQLAlchemy's ``session.get`` accepts any
        scalar that matches the model's PK column type at runtime.
        """
        return await session.get(cls, id)

    @classmethod
    async def find_all(cls: type[T], session: AsyncSession) -> list[T]:
        """Find all records."""
        statement = select(cls)
        result = await session.exec(statement)
        return result.all()

    async def save(self: T, session: AsyncSession) -> T:
        """Saves (adds & commits) the current instance."""
        session.add(self)
        await session.commit()
        await session.refresh(self)
        return self

    async def delete(self: T, session: AsyncSession) -> None:
        """Deletes the current instance."""
        await session.delete(self)
        await session.commit()


class StatsMixin(SQLModel):
    """
    Tracks user activity and token usage.
    """

    """
    DEPRECATED: Tracks user activity and token usage.
    This class is currently disabled and needs to be updated before use.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "StatsMixin is currently disabled. It needs to be updated to "
            "comply with the new token usage schema before it can be used."
        )

    last_active_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    message_count: int = Field(default=0)

    # BigInteger is usually automatic in Python/SQLModel, but int is fine for < 2B
    total_input_tokens: int = Field(default=0)
    total_output_tokens: int = Field(default=0)

    def register_interaction(
        self, input_tokens: int = 0, output_tokens: int = 0
    ) -> None:
        """
        Updates counters in memory.
        Call .save(session) afterwards to persist.
        """
        self.last_active_at = datetime.now(UTC)
        self.message_count += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
