"""Unit tests for src/workers/tasks/uc_imap_poll.py.

Covers the Celery task wrapper, the no-inbox early return in
_poll_imap_inboxes_async, and the per-inbox processing loop in
_poll_one_inbox (watermark persistence, process-failure break, fetch failure).
All I/O (IMAP fetch, DB, IncomingEmailService) is mocked.
"""

from __future__ import annotations

import contextlib
from unittest.mock import AsyncMock, MagicMock, patch

_TASK_MODULE = "src.workers.tasks.uc_imap_poll"
_CHANNELS = "src.services.unifiedchat_service.inbox_channels"
_INCOMING = "src.services.unifiedchat_service.email.incoming"
_PROVIDERS = "src.services.unifiedchat_service.providers"


def _mock_inbox(inbox_id: int = 1) -> MagicMock:
    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.save = AsyncMock()
    return inbox


# ---------------------------------------------------------------------------
# Celery task metadata / wrapper
# ---------------------------------------------------------------------------


class TestPollImapInboxesTask:
    def test_task_name(self):
        from src.workers.tasks.uc_imap_poll import poll_imap_inboxes

        assert poll_imap_inboxes.name == (
            "src.workers.tasks.uc_imap_poll.poll_imap_inboxes"
        )

    def test_soft_time_limit(self):
        from src.workers.tasks.uc_imap_poll import poll_imap_inboxes

        assert poll_imap_inboxes.soft_time_limit == 240

    def test_time_limit(self):
        from src.workers.tasks.uc_imap_poll import poll_imap_inboxes

        assert poll_imap_inboxes.time_limit == 300

    def test_task_runs_async_coroutine(self):
        from src.workers.tasks import uc_imap_poll

        with patch.object(uc_imap_poll, "run_async") as run_async:
            uc_imap_poll.poll_imap_inboxes()
            run_async.assert_called_once()
            # The single positional arg should be the async poll coroutine.
            (coro,) = run_async.call_args.args
            assert coro.__qualname__ == "_poll_imap_inboxes_async"
            coro.close()  # avoid "coroutine was never awaited" warning


# ---------------------------------------------------------------------------
# _poll_imap_inboxes_async — no-inbox early return
# ---------------------------------------------------------------------------


class TestPollImapInboxesAsync:
    async def test_returns_early_when_no_imap_inboxes(self):
        from src.workers.tasks import uc_imap_poll

        db = AsyncMock()
        result = MagicMock()
        result.all.return_value = []  # no custom inboxes at all
        db.exec.return_value = result

        @contextlib.asynccontextmanager
        async def _fake_db():
            yield (db, MagicMock())

        with (
            patch.object(uc_imap_poll, "get_async_db_with_factory", _fake_db),
            patch(f"{_PROVIDERS}.has_imap_config", return_value=False),
            patch(f"{_TASK_MODULE}.logger") as logger,
        ):
            await uc_imap_poll._poll_imap_inboxes_async()

        logger.warning.assert_called_once()
        # Redis is only built once there is at least one inbox to poll.


# ---------------------------------------------------------------------------
# _poll_one_inbox
# ---------------------------------------------------------------------------


class TestPollOneInbox:
    async def test_fetch_failure_logs_and_returns_without_processing(self):
        from src.workers.tasks import uc_imap_poll

        db = AsyncMock()
        inbox = _mock_inbox()
        with (
            patch(
                f"{_TASK_MODULE}.asyncio.to_thread",
                AsyncMock(side_effect=Exception("imap down")),
            ),
            patch(f"{_INCOMING}.IncomingEmailService") as svc_cls,
            patch(f"{_TASK_MODULE}.logger") as logger,
        ):
            await uc_imap_poll._poll_one_inbox(db, AsyncMock(), inbox)

        logger.warning.assert_called_once()
        svc_cls.assert_not_called()
        inbox.save.assert_not_called()

    async def test_first_poll_persists_watermark_with_no_payloads(self):
        from src.workers.tasks import uc_imap_poll

        db = AsyncMock()
        inbox = _mock_inbox()
        with (
            patch(f"{_TASK_MODULE}.asyncio.to_thread", AsyncMock(return_value=[])),
            patch(f"{_INCOMING}.IncomingEmailService") as svc_cls,
        ):
            await uc_imap_poll._poll_one_inbox(db, AsyncMock(), inbox)

        # The watermark set during a first-time poll is persisted even though
        # there are no messages to process.
        inbox.save.assert_awaited_once_with(db)
        svc_cls.assert_not_called()

    async def test_processes_payloads_and_advances_watermark(self):
        from src.workers.tasks import uc_imap_poll

        db = AsyncMock()
        inbox = _mock_inbox()
        dispatcher = AsyncMock()
        payloads = [{"imap_uid": 6, "subject": "a"}, {"imap_uid": 7, "subject": "b"}]

        service = MagicMock()
        service.process = AsyncMock()

        with (
            patch(
                f"{_TASK_MODULE}.asyncio.to_thread", AsyncMock(return_value=payloads)
            ),
            patch(f"{_INCOMING}.IncomingEmailService", return_value=service),
            patch(f"{_CHANNELS}.set_email_imap_uid") as set_uid,
        ):
            await uc_imap_poll._poll_one_inbox(db, dispatcher, inbox)

        assert service.process.await_count == 2
        # Watermark advanced once per processed message, in order.
        assert [c.args[1] for c in set_uid.call_args_list] == [6, 7]
        # 1 initial save + 1 save per processed message.
        assert inbox.save.await_count == 3

    async def test_process_failure_breaks_and_does_not_advance_watermark(self):
        from src.workers.tasks import uc_imap_poll

        db = AsyncMock()
        inbox = _mock_inbox()
        payloads = [{"imap_uid": 6}, {"imap_uid": 7}]

        service = MagicMock()
        # First message fails -> loop breaks before touching the watermark.
        service.process = AsyncMock(side_effect=Exception("ingest failed"))

        with (
            patch(
                f"{_TASK_MODULE}.asyncio.to_thread", AsyncMock(return_value=payloads)
            ),
            patch(f"{_INCOMING}.IncomingEmailService", return_value=service),
            patch(f"{_CHANNELS}.set_email_imap_uid") as set_uid,
            patch(f"{_TASK_MODULE}.logger") as logger,
        ):
            await uc_imap_poll._poll_one_inbox(db, AsyncMock(), inbox)

        service.process.assert_awaited_once()  # stopped after the first failure
        set_uid.assert_not_called()
        logger.warning.assert_called_once()
        # Only the initial first-poll save happened; no per-message save.
        assert inbox.save.await_count == 1

    async def test_zero_uid_used_when_payload_missing_imap_uid(self):
        from src.workers.tasks import uc_imap_poll

        db = AsyncMock()
        inbox = _mock_inbox()
        service = MagicMock()
        service.process = AsyncMock()

        with (
            patch(
                f"{_TASK_MODULE}.asyncio.to_thread",
                AsyncMock(return_value=[{"subject": "no uid"}]),
            ),
            patch(f"{_INCOMING}.IncomingEmailService", return_value=service),
            patch(f"{_CHANNELS}.set_email_imap_uid") as set_uid,
        ):
            await uc_imap_poll._poll_one_inbox(db, AsyncMock(), inbox)

        set_uid.assert_called_once_with(inbox, 0)
