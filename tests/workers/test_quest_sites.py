"""Unit tests for Quest collection-site Celery sync tasks."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.quest_esp import QuestEspError

from src.workers.tasks import quest_sites as mod


def _make_db_ctx(db=None):
    @asynccontextmanager
    async def _ctx():
        yield db if db is not None else MagicMock()

    return _ctx()


def _patch_daily_deps(*, site_count: int, batch: dict):
    return (
        patch.object(mod, "get_async_db", return_value=_make_db_ctx()),
        patch(
            "fleetmule_core.services.quest_sites_sync._site_count",
            new_callable=AsyncMock,
            return_value=site_count,
        ),
        patch(
            "fleetmule_core.services.quest_sites_sync."
            "sync_quest_collection_sites_all_carriers",
            new_callable=AsyncMock,
            return_value=batch,
        ),
    )


class TestBatchOutcomeHelpers:
    def test_credentials_skip_when_nothing_attempted(self):
        batch = {
            "carriers_attempted": 0,
            "carriers_succeeded": 0,
            "results": [],
            "errors": [{"error": "missing env"}],
        }
        assert mod._is_credentials_skip(batch) is True
        assert mod._batch_failed(batch) is False

    def test_batch_failed_only_after_real_attempt(self):
        batch = {
            "carriers_attempted": 1,
            "carriers_succeeded": 0,
            "results": [],
            "errors": [{"error": "boom"}],
        }
        assert mod._is_credentials_skip(batch) is False
        assert mod._batch_failed(batch) is True

    def test_success_is_neither_skip_nor_failed(self):
        batch = {
            "carriers_attempted": 1,
            "carriers_succeeded": 1,
            "results": [{"mode": "update", "upserted": 0}],
            "errors": [],
        }
        assert mod._is_credentials_skip(batch) is False
        assert mod._batch_failed(batch) is False


class TestSyncDaily:
    @pytest.mark.asyncio
    async def test_empty_cache_passes_full_false_and_logs_full_mode(self):
        """Empty cache: task asks for incremental; core upgrades to FullRetrieve."""
        batch = {
            "carriers_attempted": 1,
            "carriers_succeeded": 1,
            "results": [{"mode": "full", "upserted": 10, "parsed": 10}],
            "errors": [],
        }
        db_patch, count_patch, sync_patch = _patch_daily_deps(site_count=0, batch=batch)
        with (
            db_patch,
            count_patch,
            sync_patch as sync_all,
            patch.object(mod.logger, "info") as log_info,
            patch.object(mod.logger, "warning") as log_warning,
            patch.object(mod.logger, "error") as log_error,
        ):
            result = await mod._sync_daily()

        assert result is batch
        sync_all.assert_awaited_once()
        assert sync_all.await_args.kwargs.get("full") is False
        mode_logs = [
            c
            for c in log_info.call_args_list
            if c.args and c.args[0] == "quest_sites_daily_sync_mode_selected"
        ]
        assert mode_logs
        assert mode_logs[0].kwargs["empty_cache"] is True
        assert mode_logs[0].kwargs["mode"] == "full"
        success_logs = [
            c
            for c in log_info.call_args_list
            if c.args and c.args[0] == "quest_sites_daily_sync_succeeded"
        ]
        assert success_logs
        log_warning.assert_not_called()
        log_error.assert_not_called()

    @pytest.mark.asyncio
    async def test_populated_cache_requests_incremental(self):
        batch = {
            "carriers_attempted": 1,
            "carriers_succeeded": 1,
            "results": [{"mode": "update", "upserted": 2, "parsed": 2}],
            "errors": [],
        }
        db_patch, count_patch, sync_patch = _patch_daily_deps(
            site_count=42, batch=batch
        )
        with (
            db_patch,
            count_patch,
            sync_patch as sync_all,
            patch.object(mod.logger, "info") as log_info,
        ):
            await mod._sync_daily()

        assert sync_all.await_args.kwargs.get("full") is False
        mode_logs = [
            c
            for c in log_info.call_args_list
            if c.args and c.args[0] == "quest_sites_daily_sync_mode_selected"
        ]
        assert mode_logs[0].kwargs["empty_cache"] is False
        assert mode_logs[0].kwargs["mode"] == "incremental"

    @pytest.mark.asyncio
    async def test_missing_credentials_logs_warning_not_error(self):
        batch = {
            "carriers_attempted": 0,
            "carriers_succeeded": 0,
            "results": [],
            "errors": [{"error": "Set APP_QUEST_ESP__USERNAME"}],
        }
        db_patch, count_patch, sync_patch = _patch_daily_deps(site_count=0, batch=batch)
        with (
            db_patch,
            count_patch,
            sync_patch,
            patch.object(mod.logger, "warning") as log_warning,
            patch.object(mod.logger, "error") as log_error,
        ):
            await mod._sync_daily()

        warning_events = [c.args[0] for c in log_warning.call_args_list if c.args]
        assert "quest_sites_daily_sync_skipped_no_credentials" in warning_events
        log_error.assert_not_called()

    @pytest.mark.asyncio
    async def test_attempted_failure_logs_error(self):
        batch = {
            "carriers_attempted": 1,
            "carriers_succeeded": 0,
            "results": [],
            "errors": [{"error": "Quest 504"}],
        }
        db_patch, count_patch, sync_patch = _patch_daily_deps(site_count=5, batch=batch)
        with (
            db_patch,
            count_patch,
            sync_patch,
            patch.object(mod.logger, "error") as log_error,
            patch.object(mod.logger, "warning") as log_warning,
        ):
            await mod._sync_daily()

        error_events = [c.args[0] for c in log_error.call_args_list if c.args]
        assert "quest_sites_daily_sync_failed" in error_events
        log_warning.assert_not_called()


class TestSyncMonthly:
    @pytest.mark.asyncio
    async def test_monthly_requests_full(self):
        batch = {
            "carriers_attempted": 1,
            "carriers_succeeded": 1,
            "results": [{"mode": "full", "upserted": 100}],
            "errors": [],
        }
        with (
            patch.object(mod, "get_async_db", return_value=_make_db_ctx()),
            patch(
                "fleetmule_core.services.quest_sites_sync."
                "sync_quest_collection_sites_all_carriers",
                new_callable=AsyncMock,
                return_value=batch,
            ) as sync_all,
        ):
            await mod._sync_monthly_full()

        assert sync_all.await_args.kwargs.get("full") is True


class TestRunWithLock:
    def test_skips_when_lock_held(self):
        settings = MagicMock(REDIS_URL="redis://localhost/0")
        mock_redis = MagicMock()
        mock_redis.set.return_value = None

        with (
            patch("src.settings.settings.get_settings", return_value=settings),
            patch("redis.from_url", return_value=mock_redis),
            patch.object(mod, "run_async") as run_async,
        ):
            result = mod._run_with_lock("daily", lambda: None)  # type: ignore[arg-type]

        assert result is None
        run_async.assert_not_called()
        mock_redis.delete.assert_not_called()

    def test_acquires_lock_runs_and_releases(self):
        settings = MagicMock(REDIS_URL="redis://localhost/0")
        mock_redis = MagicMock()
        mock_redis.set.return_value = True

        with (
            patch("src.settings.settings.get_settings", return_value=settings),
            patch("redis.from_url", return_value=mock_redis),
            patch.object(mod, "run_async", return_value={"ok": True}) as run_async,
        ):
            result = mod._run_with_lock("daily", MagicMock())

        assert result == {"ok": True}
        run_async.assert_called_once()
        mock_redis.set.assert_called_once_with(
            mod.LOCK_KEY, "1", nx=True, ex=mod.LOCK_TTL_SECONDS
        )
        mock_redis.delete.assert_called_once_with(mod.LOCK_KEY)

    def test_skips_when_no_redis_url(self):
        settings = MagicMock(REDIS_URL=None)
        with (
            patch("src.settings.settings.get_settings", return_value=settings),
            patch.object(mod, "run_async") as run_async,
        ):
            result = mod._run_with_lock("daily", lambda: None)  # type: ignore[arg-type]

        assert result is None
        run_async.assert_not_called()


class TestTaskLimits:
    def test_both_tasks_override_global_time_limits(self):
        for task in (mod.sync_quest_sites_daily, mod.sync_quest_sites_full_monthly):
            assert task.soft_time_limit == mod.SOFT_TIME_LIMIT_SECONDS
            assert task.time_limit == mod.HARD_TIME_LIMIT_SECONDS
            assert QuestEspError in task.autoretry_for
