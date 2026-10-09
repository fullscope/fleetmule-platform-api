"""Serialise concurrent ingestion of the same inbound event.

Providers redeliver and Celery retries, so two workers can be handed the same
message — or a burst of first messages from one new sender — at the same
moment. Every find-or-create on the ingest path is a lookup followed by an
insert. Behind the contact, its inbox link, the conversation, the message and
the phone channel stands no unique constraint: two workers that both look
before either inserts both insert. Where one does — ``ChannelTelegram.chat_id``
— the second insert fails instead, and the lock turns that failure into a wait.

The lock is PostgreSQL's transaction-scoped advisory lock, released by the next
commit or rollback. Nothing can leak it, and that is also the rule every caller
keeps: lock, look again, insert, commit — with no commit in between, or the
second worker walks in between the first commit and the insert.
``CRUDMixin.save()`` commits, so it may only be the last write of the section.

SQLite, which the test suite runs on, has neither the function nor concurrent
writers, so the lock is a no-op there.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlmodel.ext.asyncio.session import AsyncSession

_LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"

#: Every new conversation takes the next ``display_id`` from a global maximum.
DISPLAY_ID_LOCK_KEY = "uc:display_id"


def message_lock_key(inbox_id: int, source_id: str) -> str:
    return f"uc:msg:{inbox_id}:{source_id}"


def contact_lock_key(inbox_id: int, source_id: str) -> str:
    return f"uc:contact:{inbox_id}:{source_id}"


def conversation_lock_key(
    inbox_id: int, *, contact_id: int, identifier: str | None
) -> str:
    # An identifier-keyed conversation (a Telegram group, a call) is shared by
    # every contact in it, so two members racing must meet on the identifier.
    if identifier:
        return f"uc:conv:{inbox_id}:id:{identifier}"
    return f"uc:conv:{inbox_id}:contact:{contact_id}"


def channel_lock_key(*parts: object) -> str:
    """The sender's channel record (``ChannelPhone``, ``ChannelTelegram``)."""
    return "uc:channel:" + ":".join(str(p) for p in parts)


def _dialect_name(db: AsyncSession) -> str | None:
    bind = getattr(db, "bind", None)
    dialect = getattr(bind, "dialect", None)
    name = getattr(dialect, "name", None)
    return name if isinstance(name, str) else None


async def uc_advisory_xact_lock(db: AsyncSession, key: str) -> None:
    """Block until this transaction holds the lock named ``key``."""
    if _dialect_name(db) != "postgresql":
        return
    await db.exec(text(_LOCK_SQL).bindparams(key=key))
