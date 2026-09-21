"""Unit tests for the StarPoint MVR poller and its shared completion handler.

- Backoff/business-day arithmetic (``src/workers/tasks/_poll_datetimes.py``).
- Celery task metadata + queue routing (never permits/clearinghouse).
- ``_poll_starpoint_mvr_orders`` grouping, caps, and per-carrier skip.
- ``complete_starpoint_mvr`` idempotency and status handling
  (``src/services/starpoint_mvr_completion.py``).

The last two need the pinned ``fleetmule-core`` to carry the StarPoint MVR
provider (tickets 1-4's core release) and are marked
``requires_screening_accounts_core`` accordingly; the backoff and routing
tests are plain fm-api code and always run.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from tests.conftest import requires_screening_accounts_core

# ---------------------------------------------------------------------------
# Backoff / business-day arithmetic
# ---------------------------------------------------------------------------


class TestAddBusinessDays:
    def test_a_friday_order_is_not_aged_out_on_the_following_monday(self):
        from src.workers.tasks._poll_datetimes import is_starpoint_mvr_aged_out

        friday_9am = datetime(2026, 9, 18, 9, 0, tzinfo=UTC)  # a Friday
        monday_9am = friday_9am + timedelta(days=3)

        assert is_starpoint_mvr_aged_out(friday_9am, monday_9am) is False

    def test_five_business_days_from_a_friday_lands_on_the_following_friday(self):
        from src.workers.tasks._poll_datetimes import add_business_days

        friday_9am = datetime(2026, 9, 18, 9, 0, tzinfo=UTC)
        result = add_business_days(friday_9am, 5)

        assert result == datetime(2026, 9, 25, 9, 0, tzinfo=UTC)

    def test_five_business_days_from_a_monday_skips_one_weekend(self):
        from src.workers.tasks._poll_datetimes import add_business_days

        monday_9am = datetime(2026, 9, 21, 9, 0, tzinfo=UTC)
        result = add_business_days(monday_9am, 5)

        assert result == datetime(2026, 9, 28, 9, 0, tzinfo=UTC)


class TestStarpointMvrAgedOut:
    def test_under_five_business_days_is_not_aged_out(self):
        from src.workers.tasks._poll_datetimes import is_starpoint_mvr_aged_out

        ordered_at = datetime(2026, 9, 21, 9, 0, tzinfo=UTC)  # Monday
        now = ordered_at + timedelta(days=4)  # Friday same week

        assert is_starpoint_mvr_aged_out(ordered_at, now) is False

    def test_at_or_past_five_business_days_is_aged_out(self):
        from src.workers.tasks._poll_datetimes import is_starpoint_mvr_aged_out

        ordered_at = datetime(2026, 9, 21, 9, 0, tzinfo=UTC)  # Monday
        deadline = ordered_at + timedelta(days=7)  # following Monday, 9am

        assert is_starpoint_mvr_aged_out(ordered_at, deadline) is True
        assert (
            is_starpoint_mvr_aged_out(ordered_at, deadline - timedelta(minutes=1))
            is False
        )


class TestStarpointMvrPollInterval:
    def test_under_two_hours_is_the_fast_interval(self):
        from src.workers.tasks._poll_datetimes import starpoint_mvr_poll_interval

        ordered_at = datetime(2026, 9, 21, 9, 0, tzinfo=UTC)
        now = ordered_at + timedelta(hours=1)

        assert starpoint_mvr_poll_interval(ordered_at, now) == timedelta(minutes=10)

    def test_at_or_past_two_hours_is_the_hourly_interval(self):
        from src.workers.tasks._poll_datetimes import starpoint_mvr_poll_interval

        ordered_at = datetime(2026, 9, 21, 9, 0, tzinfo=UTC)
        now = ordered_at + timedelta(hours=2, minutes=5)

        assert starpoint_mvr_poll_interval(ordered_at, now) == timedelta(hours=1)


class TestStarpointMvrNextPollAt:
    def test_never_polled_is_due_immediately(self):
        from src.workers.tasks._poll_datetimes import starpoint_mvr_next_poll_at

        ordered_at = datetime(2026, 9, 21, 9, 0, tzinfo=UTC)
        now = ordered_at + timedelta(minutes=1)

        next_at = starpoint_mvr_next_poll_at(
            ordered_at=ordered_at, last_polled_at=None, now=now
        )

        assert next_at <= now

    def test_hourly_tier_does_not_come_due_on_every_ten_minute_pass(self):
        """The regression the ticket calls out by name: six 10-minute passes
        of an hour must not all re-poll the same hourly-tier order."""
        from src.workers.tasks._poll_datetimes import starpoint_mvr_next_poll_at

        ordered_at = datetime(2026, 9, 21, 9, 0, tzinfo=UTC)
        last_polled_at = ordered_at + timedelta(hours=3)  # well into the hourly tier
        now_ten_minutes_later = last_polled_at + timedelta(minutes=10)

        next_at = starpoint_mvr_next_poll_at(
            ordered_at=ordered_at,
            last_polled_at=last_polled_at,
            now=now_ten_minutes_later,
        )

        assert now_ten_minutes_later < next_at

    def test_hourly_tier_comes_due_after_an_hour(self):
        from src.workers.tasks._poll_datetimes import starpoint_mvr_next_poll_at

        ordered_at = datetime(2026, 9, 21, 9, 0, tzinfo=UTC)
        last_polled_at = ordered_at + timedelta(hours=3)
        now_an_hour_later = last_polled_at + timedelta(hours=1)

        next_at = starpoint_mvr_next_poll_at(
            ordered_at=ordered_at, last_polled_at=last_polled_at, now=now_an_hour_later
        )

        assert now_an_hour_later >= next_at


# ---------------------------------------------------------------------------
# Celery task metadata + routing
# ---------------------------------------------------------------------------


class TestPollStarpointMvrOrdersMetadata:
    def test_task_name(self):
        from src.workers.tasks.starpoint_mvr_poll import poll_starpoint_mvr_orders

        assert (
            poll_starpoint_mvr_orders.name
            == "src.workers.tasks.starpoint_mvr_poll.poll_starpoint_mvr_orders"
        )

    def test_time_limit_under_lock_ttl(self):
        from src.workers.tasks.starpoint_mvr_poll import (
            LOCK_TTL_SECONDS,
            poll_starpoint_mvr_orders,
        )

        assert poll_starpoint_mvr_orders.time_limit < LOCK_TTL_SECONDS

    def test_lock_ttl_under_schedule(self):
        from src.workers.celery_app import app
        from src.workers.tasks.starpoint_mvr_poll import LOCK_TTL_SECONDS

        schedule = app.conf.beat_schedule["poll-starpoint-mvr-orders"]["schedule"]
        assert LOCK_TTL_SECONDS < schedule

    def test_does_not_retry_system_exit(self):
        from src.workers.tasks.starpoint_mvr_poll import poll_starpoint_mvr_orders

        dont_retry = getattr(poll_starpoint_mvr_orders, "dont_autoretry_for", ())
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry

    def test_registered_in_beat_schedule(self):
        from src.workers.celery_app import app

        entry = app.conf.beat_schedule["poll-starpoint-mvr-orders"]
        assert (
            entry["task"]
            == "src.workers.tasks.starpoint_mvr_poll.poll_starpoint_mvr_orders"
        )
        assert isinstance(entry["schedule"], float)

    def test_routed_to_the_default_queue_not_permits_or_clearinghouse(self):
        from src.workers.celery_app import app

        queue = app.amqp.router.route(
            {}, "src.workers.tasks.starpoint_mvr_poll.poll_starpoint_mvr_orders"
        )["queue"].name

        assert queue not in ("permits", "clearinghouse")
        assert queue == "celery"

    def test_entry_point_delegates_to_run_async(self):
        def _close_coro(coro):
            coro.close()

        with (
            patch(
                "src.workers.tasks.starpoint_mvr_poll.run_async",
                side_effect=_close_coro,
            ),
            patch("redis.from_url") as mock_redis_from_url,
        ):
            mock_redis = MagicMock()
            mock_redis.set.return_value = True
            mock_redis_from_url.return_value = mock_redis

            from src.workers.tasks.starpoint_mvr_poll import poll_starpoint_mvr_orders

            poll_starpoint_mvr_orders()

            mock_redis.set.assert_called_once()
            mock_redis.delete.assert_called_once()

    def test_skips_when_lock_already_held(self):
        with patch("redis.from_url") as mock_redis_from_url:
            mock_redis = MagicMock()
            mock_redis.set.return_value = False  # lock held by another pass
            mock_redis_from_url.return_value = mock_redis

            with patch(
                "src.workers.tasks.starpoint_mvr_poll.run_async"
            ) as mock_run_async:
                from src.workers.tasks.starpoint_mvr_poll import (
                    poll_starpoint_mvr_orders,
                )

                poll_starpoint_mvr_orders()

                mock_run_async.assert_not_called()

    def test_skips_when_redis_not_configured(self):
        with patch("src.settings.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.REDIS_URL = None
            mock_get_settings.return_value = mock_settings

            with patch(
                "src.workers.tasks.starpoint_mvr_poll.run_async"
            ) as mock_run_async:
                from src.workers.tasks.starpoint_mvr_poll import (
                    poll_starpoint_mvr_orders,
                )

                poll_starpoint_mvr_orders()

                mock_run_async.assert_not_called()


# ---------------------------------------------------------------------------
# _poll_starpoint_mvr_orders — grouping, caps, per-carrier skip
# ---------------------------------------------------------------------------


def _mock_driver(
    *, driver_id: int, client_id: int, order_id: str, ordered_at: datetime
) -> MagicMock:
    driver = MagicMock()
    driver.id = driver_id
    driver.client_id = client_id
    driver.mvr_order_id = order_id
    driver.mvr_ordered_at = ordered_at
    driver.mvr_status = "pending"
    driver.mvr_completed_at = None
    driver.mvr_report_document_id = None
    driver.last_name = "Doe"
    driver.first_name = "Jane"
    driver.save = AsyncMock()
    return driver


def _mock_db_ctx(drivers: list[MagicMock]) -> MagicMock:
    exec_result = MagicMock()
    exec_result.all.return_value = drivers
    mock_db = MagicMock()
    mock_db.exec = AsyncMock(return_value=exec_result)
    # CandidateActivity.save() (real CRUDMixin.save, used by the aged-out
    # path) calls add/commit/refresh on the session — add is sync, the other
    # two must be awaitable.
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()
    mock_db_ctx = MagicMock()
    mock_db_ctx.__aenter__ = AsyncMock(return_value=mock_db)
    mock_db_ctx.__aexit__ = AsyncMock(return_value=False)
    return mock_db_ctx


def _mock_factory_ctx(drivers: list[MagicMock]) -> MagicMock:
    """Stand-in for ``get_async_db_with_factory()``: an async context manager
    yielding ``(session, factory)`` where every ``factory()`` call returns
    the *same* per-test db context — the poller now opens one short session
    per phase/carrier/driver off a shared factory rather than a fresh engine
    each time, but every one of those sessions should still see the same
    mock ``db``/driver state a test asserts against."""
    db_ctx = _mock_db_ctx(drivers)
    factory = MagicMock(return_value=db_ctx)
    outer_ctx = MagicMock()
    outer_ctx.__aenter__ = AsyncMock(return_value=(MagicMock(), factory))
    outer_ctx.__aexit__ = AsyncMock(return_value=False)
    return outer_ctx


@requires_screening_accounts_core
class TestPollStarpointMvrOrdersGrouping:
    async def test_two_pending_drivers_at_one_carrier_build_the_service_once(self):
        # 15 minutes ago: past the fast tier's 10-minute interval (so both
        # are due this pass) but well under the 2-hour fast/hourly boundary.
        ordered_at = datetime.now(UTC) - timedelta(minutes=15)
        d1 = _mock_driver(
            driver_id=1, client_id=100, order_id="A1", ordered_at=ordered_at
        )
        d2 = _mock_driver(
            driver_id=2, client_id=100, order_id="A2", ordered_at=ordered_at
        )

        mock_service = MagicMock()
        mock_service.get_order_status = AsyncMock(return_value={"status": "pending"})

        with (
            patch(
                "src.workers.tasks.starpoint_mvr_poll.get_async_db_with_factory",
                return_value=_mock_factory_ctx([d1, d2]),
            ),
            patch(
                "fleetmule_core.services.mvr_service.starpoint_provider.build_starpoint_mvr_service",
                new=AsyncMock(return_value=mock_service),
            ) as mock_build,
            patch(
                "src.services.starpoint_mvr_completion.complete_starpoint_mvr",
                new=AsyncMock(),
            ),
            patch("src.settings.get_settings") as mock_get_settings,
        ):
            mock_settings = MagicMock()
            mock_settings.REDIS_URL = None
            mock_settings.CAPSOLVER_API_KEY.get_secret_value.return_value = ""
            mock_get_settings.return_value = mock_settings

            from src.workers.tasks.starpoint_mvr_poll import _poll_starpoint_mvr_orders

            await _poll_starpoint_mvr_orders()

        mock_build.assert_awaited_once()
        assert mock_service.get_order_status.await_count == 2

    async def test_carrier_with_no_account_is_skipped_without_failing_the_pass(self):
        from fleetmule_core.services.screening_account_service import (
            ScreeningAccountError,
        )

        ordered_at = datetime.now(UTC) - timedelta(minutes=15)
        driver = _mock_driver(
            driver_id=3, client_id=200, order_id="B1", ordered_at=ordered_at
        )

        with (
            patch(
                "src.workers.tasks.starpoint_mvr_poll.get_async_db_with_factory",
                return_value=_mock_factory_ctx([driver]),
            ),
            patch(
                "fleetmule_core.services.mvr_service.starpoint_provider.build_starpoint_mvr_service",
                new=AsyncMock(side_effect=ScreeningAccountError("no account")),
            ),
            patch("src.settings.get_settings") as mock_get_settings,
        ):
            mock_settings = MagicMock()
            mock_settings.REDIS_URL = None
            mock_settings.CAPSOLVER_API_KEY.get_secret_value.return_value = ""
            mock_get_settings.return_value = mock_settings

            from src.workers.tasks.starpoint_mvr_poll import _poll_starpoint_mvr_orders

            # Must not raise.
            await _poll_starpoint_mvr_orders()

        driver.save.assert_not_called()
        assert driver.mvr_status == "pending"

    async def test_aged_out_driver_is_not_polled_and_is_notified_once(self):
        old_ordered_at = datetime.now(UTC) - timedelta(days=10)
        driver = _mock_driver(
            driver_id=4, client_id=300, order_id="C1", ordered_at=old_ordered_at
        )

        mock_notify = AsyncMock()
        mock_build = AsyncMock()

        with (
            patch(
                "src.workers.tasks.starpoint_mvr_poll.get_async_db_with_factory",
                return_value=_mock_factory_ctx([driver]),
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new=mock_notify,
            ),
            patch(
                "fleetmule_core.services.mvr_service.starpoint_provider.build_starpoint_mvr_service",
                new=mock_build,
            ),
            patch("src.settings.get_settings") as mock_get_settings,
        ):
            mock_settings = MagicMock()
            mock_settings.REDIS_URL = None
            mock_settings.CAPSOLVER_API_KEY.get_secret_value.return_value = ""
            mock_get_settings.return_value = mock_settings

            from src.workers.tasks.starpoint_mvr_poll import _poll_starpoint_mvr_orders

            await _poll_starpoint_mvr_orders()

        assert driver.mvr_status == "error"
        mock_notify.assert_awaited_once()
        mock_build.assert_not_awaited()


# ---------------------------------------------------------------------------
# complete_starpoint_mvr — idempotency and status handling
# ---------------------------------------------------------------------------


def _mock_completion_driver() -> MagicMock:
    driver = MagicMock()
    driver.id = 42
    driver.client_id = 7
    driver.mvr_order_id = "ORDER-42"
    driver.mvr_completed_at = None
    driver.mvr_report_document_id = None
    driver.last_name = "Doe"
    driver.first_name = "Jane"
    driver.save = AsyncMock()
    return driver


class _FakeSavepoint:
    """Stands in for the ``AsyncSessionTransaction`` ``db.begin_nested()``
    returns — a plain ``MagicMock`` has no async context-manager protocol."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _mock_completion_db() -> MagicMock:
    """A ``db`` stand-in that also supports the PDF-attach SAVEPOINT."""
    db = MagicMock()
    db.begin_nested = MagicMock(return_value=_FakeSavepoint())
    return db


@requires_screening_accounts_core
class TestCompleteStarpointMvr:
    async def test_already_completed_is_a_no_op(self):
        """Genuinely done: completed AND a document already attached."""
        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        driver = _mock_completion_driver()
        driver.mvr_completed_at = datetime.now(UTC)
        driver.mvr_report_document_id = 999
        mock_service = MagicMock()
        mock_service.get_order_report_pdf = AsyncMock()

        await complete_starpoint_mvr(
            _mock_completion_db(),
            driver,
            status_row={"status": "complete"},
            service=mock_service,
        )

        driver.save.assert_not_called()
        mock_service.get_order_report_pdf.assert_not_awaited()

    async def test_report_ready_with_no_document_is_retried_not_skipped(self):
        """A "report_ready" order (completed, but no document ever attached)
        must NOT be short-circuited by the duplicate guard — a later
        refresh-mvr call has to be able to retry the fetch/parse/attach."""
        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        driver = _mock_completion_driver()
        driver.mvr_completed_at = datetime.now(UTC)  # already "completed" once
        driver.mvr_report_document_id = None  # ...but nothing ever attached
        mock_service = MagicMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1-2-3")

        with patch(
            "src.services.starpoint_mvr_completion.derive_mvr_verdict",
            return_value=("report_ready", None),
        ):
            await complete_starpoint_mvr(
                _mock_completion_db(),
                driver,
                status_row={"status": "complete"},
                service=mock_service,
            )

        mock_service.get_order_report_pdf.assert_awaited_once()
        driver.save.assert_called()

    async def test_pending_status_does_not_complete_attach_or_review(self):
        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        driver = _mock_completion_driver()
        mock_service = MagicMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-placeholder")

        with patch(
            "src.workers.tasks.screening_ai_review.run_screening_ai_review"
        ) as mock_ai_review:
            await complete_starpoint_mvr(
                _mock_completion_db(),
                driver,
                status_row={"status": "pending"},
                service=mock_service,
            )

        driver.save.assert_not_called()
        assert driver.mvr_completed_at is None
        mock_service.get_order_report_pdf.assert_not_awaited()
        mock_ai_review.delay.assert_not_called()

    async def test_complete_status_attaches_document_and_writes_verdict(self):
        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        driver = _mock_completion_driver()
        mock_service = MagicMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1-2-3")

        with (
            patch(
                "src.services.starpoint_mvr_completion.parse_mvr_pdf",
                return_value=MagicMock(),
            ),
            patch(
                "src.services.starpoint_mvr_completion.derive_mvr_verdict",
                return_value=("clear", "pass"),
            ),
            patch(
                "src.services.starpoint_mvr_completion.attach_screening_report",
                new=AsyncMock(return_value=("unused-url", 555)),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_ai_review,
            patch(
                "src.workers.tasks.driver_scoring_sync.recompute_driver_score"
            ) as mock_recompute,
            patch(
                "src.services.starpoint_mvr_completion.hiring_service"
            ) as mock_hiring_service,
        ):
            mock_hiring_service.should_auto_advance_after_mvr_completion = AsyncMock(
                return_value=True
            )
            mock_hiring_service.maybe_auto_send_insurance_notification = AsyncMock()
            mock_hiring_service.maybe_auto_advance = AsyncMock()

            await complete_starpoint_mvr(
                _mock_completion_db(),
                driver,
                status_row={"status": "complete"},
                service=mock_service,
            )

        assert driver.mvr_report_document_id == 555
        assert driver.mvr_status == "clear"
        assert driver.mvr_result == "pass"
        assert driver.mvr_completed_at is not None
        assert driver.mvr_report_url is None
        mock_ai_review.delay.assert_called_once_with(
            driver_id=driver.id,
            screening_type="mvr",
            send_notification=True,
            document_id=555,
        )
        mock_recompute.delay.assert_called_once_with(driver.id)

    async def test_running_twice_attaches_one_document_and_fires_one_ai_review(self):
        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        driver = _mock_completion_driver()
        mock_service = MagicMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1-2-3")

        with (
            patch(
                "src.services.starpoint_mvr_completion.parse_mvr_pdf",
                return_value=MagicMock(),
            ),
            patch(
                "src.services.starpoint_mvr_completion.derive_mvr_verdict",
                return_value=("clear", "pass"),
            ),
            patch(
                "src.services.starpoint_mvr_completion.attach_screening_report",
                new=AsyncMock(return_value=("unused-url", 555)),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_ai_review,
            patch("src.workers.tasks.driver_scoring_sync.recompute_driver_score"),
            patch(
                "src.services.starpoint_mvr_completion.hiring_service"
            ) as mock_hiring_service,
        ):
            mock_hiring_service.should_auto_advance_after_mvr_completion = AsyncMock(
                return_value=False
            )

            await complete_starpoint_mvr(
                _mock_completion_db(),
                driver,
                status_row={"status": "complete"},
                service=mock_service,
            )
            completed_at_after_first_run = driver.mvr_completed_at

            await complete_starpoint_mvr(
                _mock_completion_db(),
                driver,
                status_row={"status": "complete"},
                service=mock_service,
            )

        assert driver.mvr_completed_at == completed_at_after_first_run
        assert mock_ai_review.delay.call_count == 1
        mock_service.get_order_report_pdf.assert_awaited_once()

    async def test_report_for_someone_else_is_refused_and_explained(self):
        """An adopted order matched on name only; the report header says who
        it is really about. A contradicting DOB/licence is never filed."""
        import datetime as dt

        from src.services import starpoint_mvr_completion as mod
        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        driver = _mock_completion_driver()
        driver.mvr_status = "pending"
        driver.date_of_birth = dt.date(1988, 11, 27)
        driver.license_number = "010500006"
        mock_service = MagicMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1.4 fake")
        report = MagicMock()
        report.is_pending_placeholder = False
        report.date_of_birth = dt.date(1975, 2, 2)  # somebody else
        report.license_number_searched = "010500006"
        recorded = []

        async def _record(db, drv, fields):
            recorded.append(fields)

        with (
            patch(
                "src.services.starpoint_mvr_completion.parse_mvr_pdf",
                return_value=report,
            ),
            patch(
                "src.services.starpoint_mvr_completion.derive_mvr_verdict",
                return_value=("clear", "pass"),
            ),
            patch(
                "src.services.starpoint_mvr_completion.attach_screening_report"
            ) as attach,
            patch.object(mod, "_record_identity_mismatch", _record),
        ):
            await complete_starpoint_mvr(
                _mock_completion_db(),
                driver,
                status_row={"status": "complete"},
                service=mock_service,
            )

        attach.assert_not_called()
        assert driver.mvr_status == "error"
        assert driver.mvr_result is None
        assert driver.mvr_report_document_id is None
        assert recorded == [["date_of_birth"]]
        driver.save.assert_awaited()

    async def test_matching_identity_files_the_report(self):
        import datetime as dt

        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        driver = _mock_completion_driver()
        driver.mvr_status = "pending"
        driver.date_of_birth = dt.date(1988, 11, 27)
        driver.license_number = "0105-00006"  # as typed on the application
        mock_service = MagicMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=b"%PDF-1.4 fake")
        report = MagicMock()
        report.is_pending_placeholder = False
        report.date_of_birth = dt.date(1988, 11, 27)
        report.license_number_searched = "010500006"

        with (
            patch(
                "src.services.starpoint_mvr_completion.parse_mvr_pdf",
                return_value=report,
            ),
            patch(
                "src.services.starpoint_mvr_completion.derive_mvr_verdict",
                return_value=("clear", "pass"),
            ),
            patch(
                "src.services.starpoint_mvr_completion.attach_screening_report",
                AsyncMock(return_value=(MagicMock(), 777)),
            ),
            patch("src.workers.tasks.screening_ai_review.run_screening_ai_review"),
        ):
            await complete_starpoint_mvr(
                _mock_completion_db(),
                driver,
                status_row={"status": "complete"},
                service=mock_service,
            )

        assert driver.mvr_status == "clear"
        assert driver.mvr_report_document_id == 777

    async def test_pdf_unavailable_leaves_the_driver_pending_for_retry(self):
        """Complete per Search.aspx but the PDF could not be fetched this pass:
        the driver stays ``pending`` (no ``mvr_completed_at``, no document)
        so the poller's own SELECT retries it — a "report_ready" with nothing
        on file would read as a finished step to candidate readiness. The
        verdict is never derived: there is no report to derive it from."""
        from src.services.starpoint_mvr_completion import complete_starpoint_mvr

        driver = _mock_completion_driver()
        driver.mvr_status = "pending"
        mock_service = MagicMock()
        mock_service.get_order_report_pdf = AsyncMock(return_value=None)

        with patch(
            "src.services.starpoint_mvr_completion.derive_mvr_verdict",
        ) as mock_derive:
            await complete_starpoint_mvr(
                _mock_completion_db(),
                driver,
                status_row={"status": "complete"},
                service=mock_service,
            )

        assert driver.mvr_completed_at is None
        assert driver.mvr_report_document_id is None
        assert driver.mvr_status == "pending"
        driver.save.assert_not_awaited()
        mock_derive.assert_not_called()
        mock_service.get_order_report_pdf.assert_awaited_once()
        # No notify_screening_complete import in the module at all any more —
        # the report_ready branch only logs. A regression reintroducing the
        # call would raise here (nothing left to patch it away with).
