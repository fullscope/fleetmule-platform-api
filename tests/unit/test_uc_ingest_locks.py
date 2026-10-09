"""The advisory lock serialising concurrent ingestion of one inbound event."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.ingest_locks import (
    conversation_lock_key,
    uc_advisory_xact_lock,
)


def _session(dialect: str) -> SimpleNamespace:
    return SimpleNamespace(
        bind=SimpleNamespace(dialect=SimpleNamespace(name=dialect)),
        exec=AsyncMock(),
    )


class TestAdvisoryLock:
    async def test_postgres_takes_a_transaction_scoped_lock_on_the_key(self):
        db = _session("postgresql")

        await uc_advisory_xact_lock(db, "uc:msg:7:SM1")

        db.exec.assert_awaited_once()
        statement = db.exec.await_args.args[0]
        assert (
            str(statement) == "SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"
        )
        assert statement.compile().params == {"key": "uc:msg:7:SM1"}

    async def test_sqlite_issues_nothing(self):
        db = _session("sqlite")

        await uc_advisory_xact_lock(db, "uc:msg:7:SM1")

        db.exec.assert_not_awaited()

    async def test_the_test_suite_session_is_sqlite_and_takes_no_lock(
        self, db: AsyncSession
    ):
        # The real session the suite runs on: the lock must be a no-op there
        # rather than an error, or every ingest test would fail on it.
        await uc_advisory_xact_lock(db, "uc:msg:7:SM1")


class TestConversationLockKey:
    def test_a_shared_conversation_is_keyed_by_its_identifier_not_the_member(self):
        # Two members of one Telegram group create the group's conversation;
        # they must meet on one lock.
        assert conversation_lock_key(
            3, contact_id=1, identifier="-100"
        ) == conversation_lock_key(3, contact_id=2, identifier="-100")

    def test_a_contact_conversation_is_keyed_by_the_contact(self):
        assert conversation_lock_key(
            3, contact_id=1, identifier=None
        ) != conversation_lock_key(3, contact_id=2, identifier=None)
