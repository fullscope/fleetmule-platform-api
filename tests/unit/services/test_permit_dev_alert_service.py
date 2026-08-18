"""``permit_dev_alert_service`` — the Linear + Slack + Telegram fan-out.

Like the Linear filer it wraps, this module runs inline in a permit worker
task between a failure happening and the operator being told about it, so the
central promise under test here is the same one: **it never raises, and it
never blocks for long**, no matter how many of its three dependencies (Linear,
Slack, Telegram) are down at once.

The second half of these tests pins the hook sites — every place in the
permit workers that used to call ``report_permit_failure_to_linear`` directly
now goes through this service exactly once, tagged with the right ``source``.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from fleetmule_core.integrations.linear import LinearFiling
from pydantic import SecretStr

from src.services import permit_dev_alert_service as svc
from src.services.permit_dev_alert_service import report_permit_failure


def _filing(**overrides) -> LinearFiling:
    defaults = {
        "action": "created",
        "identifier": "ENG-1",
        "url": "https://linear.app/fleetmule/issue/ENG-1",
        "occurrences": 1,
    }
    defaults.update(overrides)
    return LinearFiling(**defaults)


def _mock_linear(monkeypatch, result=None, *, side_effect=None) -> AsyncMock:
    """Stand in for ``permit_linear_service.report_permit_failure_to_linear``.

    Patched by string path (not the imported symbol) because the real
    function is imported lazily, inside the call — same seam
    ``test_permit_linear_isolation.py`` uses.
    """
    mock = AsyncMock()
    if side_effect is not None:
        mock.side_effect = side_effect
    else:
        mock.return_value = result if result is not None else _filing()
    monkeypatch.setattr(
        "src.services.permit_linear_service.report_permit_failure_to_linear", mock
    )
    return mock


def _http_response(*, status_code=200, ok=True, text="{}") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {"ok": ok}
    resp.text = text
    return resp


def _mock_httpx(monkeypatch, post_impl=None):
    """Patch ``httpx.AsyncClient`` as used by this module.

    Records every ``(channel, url, json)`` call so tests can assert on what
    was actually sent, and routes each call through *post_impl* (default:
    always succeeds) so a test can make one channel hang, raise, or fail.
    """
    calls: list[tuple[str, str, dict]] = []

    async def _default_impl(channel, url, payload):
        return _http_response()

    impl = post_impl or _default_impl

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            return False

        async def post(self, url, json=None, **kwargs):
            channel = "telegram" if "api.telegram.org" in url else "slack"
            calls.append((channel, url, json))
            return await impl(channel, url, json)

    monkeypatch.setattr(svc.httpx, "AsyncClient", FakeAsyncClient)
    return calls


@pytest.fixture
def dev_alerts_on(monkeypatch, test_settings):
    """Master flag on, both channels fully configured."""
    monkeypatch.setattr(test_settings, "PERMIT_DEV_ALERTS_ENABLED", True)
    monkeypatch.setattr(
        test_settings,
        "SLACK_INFRA_WEBHOOK_URL",
        SecretStr("https://hooks.slack.test/services/x/y/z"),
    )
    monkeypatch.setattr(
        test_settings, "DEV_ALERT_TELEGRAM_BOT_TOKEN", SecretStr("tg-bot-token")
    )
    monkeypatch.setattr(test_settings, "DEV_ALERT_TELEGRAM_CHAT_ID", "-100555")
    return test_settings


async def _report(**overrides) -> None:
    kwargs = {
        "db": None,
        "source": "automation",
        "portal": "oregon",
        "carrier_id": 7,
        "error_message": "The portal did not respond.",
    }
    kwargs.update(overrides)
    return await report_permit_failure(**kwargs)


class TestNeverRaises:
    async def test_never_raises_even_when_linear_slack_and_telegram_all_explode(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(monkeypatch, side_effect=RuntimeError("Linear GraphQL is down"))

        async def _explode(channel, url, payload):
            raise RuntimeError(f"{channel} is on fire")

        _mock_httpx(monkeypatch, _explode)

        # Must not raise.
        await _report()

    async def test_a_broken_settings_lookup_is_survived(self, monkeypatch):
        def boom():
            raise RuntimeError("settings blew up")

        monkeypatch.setattr(svc, "get_dev_alerts_enabled", boom)
        _mock_linear(monkeypatch)

        await _report()


class TestMasterFlag:
    async def test_disabled_flag_sends_no_slack_or_telegram(
        self, monkeypatch, test_settings
    ):
        monkeypatch.setattr(test_settings, "PERMIT_DEV_ALERTS_ENABLED", False)
        monkeypatch.setattr(
            test_settings,
            "SLACK_INFRA_WEBHOOK_URL",
            SecretStr("https://hooks.slack.test/x"),
        )
        monkeypatch.setattr(
            test_settings, "DEV_ALERT_TELEGRAM_BOT_TOKEN", SecretStr("tg-token")
        )
        monkeypatch.setattr(test_settings, "DEV_ALERT_TELEGRAM_CHAT_ID", "-100555")
        _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report()

        assert calls == []

    async def test_disabled_flag_still_files_the_linear_issue(
        self, monkeypatch, test_settings
    ):
        """The master flag ships this feature dark, but it must not silently
        turn off Linear filing that already runs in production today."""
        monkeypatch.setattr(test_settings, "PERMIT_DEV_ALERTS_ENABLED", False)
        linear_mock = _mock_linear(monkeypatch)
        _mock_httpx(monkeypatch)

        summary = {"category": "portal_unavailable", "evidence": {}}
        await _report(summary=summary)

        linear_mock.assert_awaited_once()
        assert summary["evidence"]["linear_issue"] == "ENG-1"
        assert summary["evidence"]["linear_issue_url"] == _filing().url


class TestFanOut:
    async def test_both_channels_are_called_with_the_linear_url_in_the_body(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(
            monkeypatch,
            _filing(url="https://linear.app/fleetmule/issue/ENG-214"),
        )
        calls = _mock_httpx(monkeypatch)

        await _report()

        channels = {c for c, _url, _payload in calls}
        assert channels == {"slack", "telegram"}
        for channel, _url, payload in calls:
            text = payload["text"]
            assert "https://linear.app/fleetmule/issue/ENG-214" in text

    async def test_slack_outage_does_not_block_the_telegram_send(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(monkeypatch)

        async def _post_impl(channel, url, payload):
            if channel == "slack":
                raise RuntimeError("Slack webhook is unreachable")
            return _http_response()

        calls = _mock_httpx(monkeypatch, _post_impl)

        await _report()

        channels = [c for c, _url, _payload in calls]
        assert "slack" in channels
        assert "telegram" in channels

    async def test_telegram_outage_does_not_block_the_slack_send(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(monkeypatch)

        async def _post_impl(channel, url, payload):
            if channel == "telegram":
                raise RuntimeError("Telegram is unreachable")
            return _http_response()

        calls = _mock_httpx(monkeypatch, _post_impl)

        await _report()

        channels = [c for c, _url, _payload in calls]
        assert "slack" in channels
        assert "telegram" in channels

    async def test_linear_down_still_sends_both_notifications_with_a_note(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(monkeypatch, side_effect=RuntimeError("Linear API key rotated"))
        calls = _mock_httpx(monkeypatch)

        await _report()

        channels = {c for c, _url, _payload in calls}
        assert channels == {"slack", "telegram"}
        for _channel, _url, payload in calls:
            assert "filing failed" in payload["text"].lower()

    async def test_each_channel_send_is_bounded_by_a_five_second_timeout(
        self, dev_alerts_on, monkeypatch
    ):
        """A hung Slack webhook must not hold up the Telegram send, or the
        overall call, past the per-channel timeout."""
        monkeypatch.setattr(svc, "_CHANNEL_TIMEOUT_SECONDS", 0.05)
        _mock_linear(monkeypatch)

        async def _post_impl(channel, url, payload):
            if channel == "slack":
                await asyncio.sleep(30)
            return _http_response()

        calls = _mock_httpx(monkeypatch, _post_impl)

        # The whole call must return quickly, well under the real 5s/20s
        # budgets, proving the hang was actually bounded rather than awaited.
        await asyncio.wait_for(_report(), timeout=5)

        channels = {c for c, _url, _payload in calls}
        assert "telegram" in channels

    async def test_empty_slack_setting_no_ops_without_error(
        self, monkeypatch, test_settings
    ):
        monkeypatch.setattr(test_settings, "PERMIT_DEV_ALERTS_ENABLED", True)
        monkeypatch.setattr(test_settings, "SLACK_INFRA_WEBHOOK_URL", None)
        monkeypatch.setattr(
            test_settings, "DEV_ALERT_TELEGRAM_BOT_TOKEN", SecretStr("tg-token")
        )
        monkeypatch.setattr(test_settings, "DEV_ALERT_TELEGRAM_CHAT_ID", "-100555")
        _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report()

        channels = {c for c, _url, _payload in calls}
        assert channels == {"telegram"}

    async def test_empty_telegram_settings_no_op_without_error(
        self, monkeypatch, test_settings
    ):
        monkeypatch.setattr(test_settings, "PERMIT_DEV_ALERTS_ENABLED", True)
        monkeypatch.setattr(
            test_settings,
            "SLACK_INFRA_WEBHOOK_URL",
            SecretStr("https://hooks.slack.test/x"),
        )
        monkeypatch.setattr(test_settings, "DEV_ALERT_TELEGRAM_BOT_TOKEN", None)
        monkeypatch.setattr(test_settings, "DEV_ALERT_TELEGRAM_CHAT_ID", None)
        _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report()

        channels = {c for c, _url, _payload in calls}
        assert channels == {"slack"}

    async def test_bumped_filing_sends_a_shorter_recurring_message(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(
            monkeypatch,
            _filing(action="bumped", occurrences=4, identifier="ENG-480"),
        )
        calls = _mock_httpx(monkeypatch)

        await _report()

        assert calls
        for _channel, _url, payload in calls:
            text = payload["text"]
            assert "recurring" in text.lower()
            assert "4x" in text or "4" in text
            # The full context (category, permit id, screenshot, …) lives on
            # the already-open issue, not repeated in every ping.
            assert "Category:" not in text

    async def test_health_check_prefixes_message_and_fingerprint_operation(
        self, dev_alerts_on, monkeypatch
    ):
        linear_mock = _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report(source="credential_verify", is_health_check=True)

        operation = linear_mock.await_args.kwargs["operation"]
        assert operation.startswith("health:")

        assert calls
        for _channel, _url, payload in calls:
            assert payload["text"].startswith("[HEALTH CHECK]")

    async def test_non_health_check_prefixes_message_with_permit_failure(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report()

        assert calls
        for _channel, _url, payload in calls:
            assert payload["text"].startswith("[PERMIT FAILURE]")

    async def test_portal_name_rendered_via_registry_not_raw_enum_value(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report(portal="oregon")

        assert calls
        for _channel, _url, payload in calls:
            assert "oregon" not in payload["text"]
            # portal_display_name("oregon") reads like a real portal name,
            # not the bare enum value.
            assert "Oregon" in payload["text"]


class TestEvidenceWriting:
    async def test_evidence_gets_both_identifier_and_url(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(
            monkeypatch, _filing(identifier="ENG-777", url="https://linear.app/x/777")
        )
        _mock_httpx(monkeypatch)

        summary = {"category": "portal_unavailable", "evidence": {}}
        await _report(summary=summary)

        assert summary["evidence"]["linear_issue"] == "ENG-777"
        assert summary["evidence"]["linear_issue_url"] == "https://linear.app/x/777"

    async def test_already_reported_failure_is_skipped_entirely(
        self, dev_alerts_on, monkeypatch
    ):
        """A failure dict that already carries a Linear issue (e.g. filed by
        an earlier stage of the same run) must not be filed or pinged twice."""
        linear_mock = _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        summary = {
            "category": "portal_unavailable",
            "evidence": {
                "linear_issue": "ENG-1",
                "linear_issue_url": "https://linear.app/x/1",
            },
        }
        await _report(summary=summary)

        linear_mock.assert_not_awaited()
        assert calls == []


class TestOperatorErrorGate:
    """Wrong-password (and its siblings) must not page engineering — that is
    the operator's own problem, not the portal's or ours. Core's
    discriminator (`portal_issue` falsy) is narrowed to a curated category
    set so a genuinely engineering-relevant failure that also happens to
    leave `portal_issue` unset (e.g. `portal_layout_changed`) still pages."""

    async def test_wrong_password_verify_failure_skips_linear_and_fanout(
        self, dev_alerts_on, monkeypatch
    ):
        linear_mock = _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        summary = {
            "title": "Kentucky login failed: invalid username or password",
            "detail": "The KYID password was rejected.",
            "category": "invalid_credentials",
            "portal_issue": None,
            "evidence": {},
        }
        await _report(
            source="credential_verify",
            summary=summary,
            error_message="Invalid username or password.",
        )

        linear_mock.assert_not_awaited()
        assert calls == []
        assert "linear_issue" not in summary["evidence"]

    async def test_validation_error_skips_linear_and_fanout(
        self, dev_alerts_on, monkeypatch
    ):
        linear_mock = _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        summary = {
            "category": "validation_error",
            "portal_issue": None,
            "evidence": {},
        }
        await _report(source="automation", summary=summary)

        linear_mock.assert_not_awaited()
        assert calls == []

    async def test_unclassified_crash_with_no_summary_is_still_reported(
        self, dev_alerts_on, monkeypatch
    ):
        """The browser-automation credential-verify path has no structured
        `PermitFailureSummary` at all — an unclassified failure must default
        to reporting, not silence, or a real bug could hide forever behind
        this gate."""
        linear_mock = _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report(
            source="credential_verify", summary=None, error_message="unexpected crash"
        )

        linear_mock.assert_awaited_once()
        assert calls

    async def test_portal_issue_truthy_credential_category_still_reported(
        self, dev_alerts_on, monkeypatch
    ):
        """Oregon's `login_failed` sets `portal_issue` (a generic login
        failure there is treated as a possible portal blip) — the category
        alone must not be enough to suppress it once portal_issue says the
        portal is implicated."""
        linear_mock = _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        summary = {
            "category": "login_failed",
            "portal_issue": "The Oregon Trucking Online portal is having issues",
            "evidence": {},
        }
        await _report(source="credential_verify", summary=summary)

        linear_mock.assert_awaited_once()
        assert calls

    async def test_portal_side_category_without_portal_issue_still_reported(
        self, dev_alerts_on, monkeypatch
    ):
        """`portal_layout_changed` — the #1 cause of instability in this
        feature — is not in the operator-error watchlist, so it must keep
        paging even when `portal_issue` happens to be unset."""
        linear_mock = _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        summary = {
            "category": "portal_layout_changed",
            "portal_issue": None,
            "evidence": {},
        }
        await _report(source="automation", summary=summary)

        linear_mock.assert_awaited_once()
        assert calls


class TestMessageHygiene:
    async def test_long_error_message_is_truncated(self, dev_alerts_on, monkeypatch):
        _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report(error_message="x" * 5000)

        assert calls
        for _channel, _url, payload in calls:
            text = payload["text"]
            assert len(text) <= 4096
            # The raw error field itself was capped well before the overall
            # message cap — not just incidentally truncated by it.
            assert "x" * 801 not in text

    async def test_slack_special_characters_are_escaped(
        self, dev_alerts_on, monkeypatch
    ):
        _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report(error_message="<script>alert(1)</script> & co")

        slack_texts = [payload["text"] for c, _url, payload in calls if c == "slack"]
        assert slack_texts
        for text in slack_texts:
            assert "<script>" not in text
            assert "&lt;script&gt;" in text
            assert "&amp; co" in text

    async def test_screenshot_presign_runs_off_the_event_loop(
        self, dev_alerts_on, monkeypatch
    ):
        """Verifies the boto3 presign call goes through `asyncio.to_thread`
        rather than being awaited directly inline."""
        to_thread_calls: list[tuple] = []
        real_to_thread = asyncio.to_thread

        async def _spying_to_thread(func, *args, **kwargs):
            to_thread_calls.append((func, args))
            return await real_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _spying_to_thread)
        monkeypatch.setattr(
            svc,
            "_presign_screenshot_sync",
            lambda key: f"https://s3.example/{key}?sig=abc",
        )

        _mock_linear(monkeypatch)
        calls = _mock_httpx(monkeypatch)

        await _report(screenshot_s3_key="clients/1/vehicle/2/Permit/x.png")

        assert len(to_thread_calls) == 1
        assert to_thread_calls[0][0] is svc._presign_screenshot_sync
        assert calls
        assert any(
            "https://s3.example/clients/1/vehicle/2/Permit/x.png" in payload["text"]
            for _c, _url, payload in calls
        )


class TestExplicitKwargs:
    async def test_explicit_kwargs_are_passed_straight_to_linear_filing(
        self, dev_alerts_on, monkeypatch
    ):
        linear_mock = _mock_linear(monkeypatch)
        _mock_httpx(monkeypatch)

        await _report(
            vehicle_id=99,
            task_id="task-abc",
            user_id=5,
            auto_retry=True,
            operation="Pay past-due CTC fee",
            error_code="cc_declined",
        )

        kwargs = linear_mock.await_args.kwargs
        assert kwargs["vehicle_id"] == 99
        assert kwargs["task_id"] == "task-abc"
        assert kwargs["user_id"] == 5
        assert kwargs["auto_retry"] is True
        assert kwargs["operation"] == "Pay past-due CTC fee"
        assert kwargs["error_code"] == "cc_declined"

    async def test_explicit_kwargs_win_over_evidence_fallback(
        self, dev_alerts_on, monkeypatch
    ):
        linear_mock = _mock_linear(monkeypatch)
        _mock_httpx(monkeypatch)

        summary = {
            "category": "portal_unavailable",
            "evidence": {"vehicle_id": 1, "operation": "stale evidence op"},
        }
        await _report(summary=summary, vehicle_id=2, operation="fresh explicit op")

        kwargs = linear_mock.await_args.kwargs
        assert kwargs["vehicle_id"] == 2
        assert kwargs["operation"] == "fresh explicit op"

    async def test_evidence_fallback_still_works_for_older_callers(
        self, dev_alerts_on, monkeypatch
    ):
        linear_mock = _mock_linear(monkeypatch)
        _mock_httpx(monkeypatch)

        summary = {
            "category": "portal_unavailable",
            "evidence": {"vehicle_id": 42, "task_id": "legacy-task"},
        }
        await _report(summary=summary)

        kwargs = linear_mock.await_args.kwargs
        assert kwargs["vehicle_id"] == 42
        assert kwargs["task_id"] == "legacy-task"


class TestFinallyEvidenceWrite:
    async def test_evidence_written_even_when_outer_timeout_cancels_fanout(
        self, dev_alerts_on, monkeypatch
    ):
        """An outer-timeout cancellation landing mid fan-out must not leave
        the failure's evidence without a `linear_issue` key — otherwise a
        later re-processing of the same failure object would file a second
        Linear issue."""
        monkeypatch.setattr(svc, "_TOTAL_BUDGET_SECONDS", 0.05)
        _mock_linear(
            monkeypatch,
            _filing(identifier="ENG-999", url="https://linear.app/x/999"),
        )

        async def _hang(channel, url, payload):
            await asyncio.sleep(30)
            return _http_response()

        _mock_httpx(monkeypatch, _hang)

        summary = {"category": "portal_unavailable", "evidence": {}}
        await _report(summary=summary)

        assert summary["evidence"]["linear_issue"] == "ENG-999"
        assert summary["evidence"]["linear_issue_url"] == "https://linear.app/x/999"


class TestStatusWriteOrdering:
    """The terminal fetch-status write must land — and be visible to a fresh
    read — *before* ``report_permit_failure`` is ever awaited. Alerting can
    run up to ~20s of network I/O; doing that first risked leaving a fetch
    stuck showing "running" forever if the connection dropped mid-wait, or a
    same-window user cancel being clobbered once the write finally landed."""

    async def test_finalize_failed_persists_terminal_status_before_alerting(
        self, db, monkeypatch
    ):
        from fleetmule_core.integrations.permits.http_base import (
            PermitFailureSummary,
        )
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.permit import (
            PermitFetchStatus,
            PermitInventoryFetch,
        )

        from src.workers.tasks import permit_sync

        carrier = Client(name="Ordering Hook Carrier", usdot_number="9990004")
        await carrier.save(db)
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type="oregon",
            status=PermitFetchStatus.in_progress,
        )
        await fetch.save(db)

        async def _no_closed_status(fetch_id):
            return None

        monkeypatch.setattr(permit_sync, "_closed_fetch_status", _no_closed_status)

        async def _noop_config_status(*args, **kwargs):
            return None

        monkeypatch.setattr(
            permit_sync, "_update_config_sync_status", _noop_config_status
        )

        async def _noop_notify(*args, **kwargs):
            return None

        monkeypatch.setattr(permit_sync, "_maybe_notify", _noop_notify)

        status_seen_by_alert: dict = {}

        async def _exploding_alert(db_arg, **kwargs):
            # Re-fetch fresh from the DB (not the in-memory object still held
            # by the caller) to prove the terminal write actually committed
            # before this ran, not merely that the attribute was set.
            refreshed = await db.get(PermitInventoryFetch, fetch.id)
            status_seen_by_alert["status"] = refreshed.status
            raise RuntimeError("Linear/Slack/Telegram all exploded")

        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            _exploding_alert,
        )

        failure = PermitFailureSummary(
            title="Oregon inventory fetch failed",
            detail="The portal did not respond.",
            category="portal_unavailable",
        )

        result = await permit_sync._finalize_failed(
            db, fetch, failure, "Oregon Trucking Online"
        )

        assert status_seen_by_alert["status"] == PermitFetchStatus.failed
        assert fetch.status == PermitFetchStatus.failed
        # A reporting explosion must not mask the failure result either.
        assert result["success"] is False

    async def test_mark_fetch_failed_persists_terminal_status_before_alerting(
        self, db, monkeypatch
    ):
        from contextlib import asynccontextmanager

        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.permit import (
            PermitFetchStatus,
            PermitInventoryFetch,
        )

        from src.workers.tasks import permit_sync

        carrier = Client(name="Ordering Mark Failed Carrier", usdot_number="9990005")
        await carrier.save(db)
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type="oregon",
            status=PermitFetchStatus.in_progress,
        )
        await fetch.save(db)
        fetch_id, carrier_id = fetch.id, carrier.id

        @asynccontextmanager
        async def _mock_get_async_db():
            yield db

        monkeypatch.setattr(permit_sync, "get_async_db", _mock_get_async_db)

        async def _noop_config_status(*args, **kwargs):
            return None

        monkeypatch.setattr(
            permit_sync, "_update_config_sync_status", _noop_config_status
        )

        async def _noop_notify(*args, **kwargs):
            return None

        monkeypatch.setattr(permit_sync, "_maybe_notify", _noop_notify)

        status_seen_by_alert: dict = {}

        async def _exploding_alert(db_arg, **kwargs):
            refreshed = await db.get(PermitInventoryFetch, fetch_id)
            status_seen_by_alert["status"] = refreshed.status
            raise RuntimeError("Linear/Slack/Telegram all exploded")

        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            _exploding_alert,
        )

        await permit_sync._mark_fetch_failed(
            fetch_id, carrier_id, "oregon", RuntimeError("worker crashed")
        )

        assert status_seen_by_alert["status"] == PermitFetchStatus.failed


class TestHookSites:
    """Every failure path that used to call ``report_permit_failure_to_linear``
    directly now calls ``report_permit_failure`` exactly once, tagged with the
    right ``source``."""

    async def test_permit_alert_service_create_permit_failure_task_reports_automation(
        self, db, monkeypatch
    ):
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle
        from fleetmule_core.models.permit import PermitType, VehiclePermit

        from src.services.permit_alert_service import create_permit_failure_task

        carrier = Client(name="Hook Test Carrier", usdot_number="9990001")
        await carrier.save(db)
        vehicle = Vehicle(client_id=carrier.id, unit_number="200")
        await vehicle.save(db)
        permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
        )
        await permit.save(db)

        report_mock = AsyncMock()
        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            report_mock,
        )

        await create_permit_failure_task(db, permit, "No credential found")

        report_mock.assert_awaited_once()
        assert report_mock.await_args.kwargs["source"] == "automation"
        assert report_mock.await_args.kwargs["carrier_id"] == carrier.id
        assert report_mock.await_args.kwargs["permit_id"] == permit.id

    async def test_finalize_permit_result_reports_automation(self, monkeypatch):
        from src.workers.tasks import permit_automation

        report_mock = AsyncMock()
        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            report_mock,
        )

        result = await permit_automation._finalize_permit_result(
            {
                "success": False,
                "error": "portal_unavailable",
                "message": "The portal did not respond.",
            },
            carrier_id=7,
            permit_type="oregon",
            vehicle_id=42,
            user_id=3,
            task_id="task-xyz",
            auto_retry=False,
        )

        assert result["success"] is False
        report_mock.assert_awaited_once()
        assert report_mock.await_args.kwargs["source"] == "automation"
        assert report_mock.await_args.kwargs["portal"] == "oregon"
        assert report_mock.await_args.kwargs["carrier_id"] == 7

    async def test_finalize_permit_result_skips_when_already_reported(
        self, monkeypatch
    ):
        """Mirrors the pre-existing ``already_reported`` guard: a failure
        dict whose evidence already carries a Linear issue must not be
        reported a second time by the task-level backstop."""
        from src.workers.tasks import permit_automation

        report_mock = AsyncMock()
        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            report_mock,
        )

        result = await permit_automation._finalize_permit_result(
            {
                "success": False,
                "error": "portal_unavailable",
                "message": "The portal did not respond.",
                "failure": {
                    "title": "already reported",
                    "detail": "x",
                    "evidence": {"linear_issue": "ENG-1"},
                },
            },
            carrier_id=7,
            permit_type="oregon",
            vehicle_id=42,
            user_id=3,
            task_id="task-xyz",
            auto_retry=False,
        )

        assert result["success"] is False
        report_mock.assert_not_awaited()

    async def test_finalize_failed_reports_inventory_fetch(self, db, monkeypatch):
        from fleetmule_core.integrations.permits.http_base import (
            PermitFailureSummary,
        )
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.permit import PermitFetchStatus, PermitInventoryFetch

        from src.workers.tasks import permit_sync

        carrier = Client(name="Fetch Hook Carrier", usdot_number="9990002")
        await carrier.save(db)
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type="oregon",
            status=PermitFetchStatus.in_progress,
        )
        await fetch.save(db)

        async def _no_closed_status(fetch_id):
            return None

        monkeypatch.setattr(permit_sync, "_closed_fetch_status", _no_closed_status)

        async def _noop_config_status(*args, **kwargs):
            return None

        monkeypatch.setattr(
            permit_sync, "_update_config_sync_status", _noop_config_status
        )

        async def _noop_notify(*args, **kwargs):
            return None

        monkeypatch.setattr(permit_sync, "_maybe_notify", _noop_notify)

        report_mock = AsyncMock()
        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            report_mock,
        )

        failure = PermitFailureSummary(
            title="Oregon inventory fetch failed",
            detail="The portal did not respond.",
            category="portal_unavailable",
        )

        await permit_sync._finalize_failed(db, fetch, failure, "Oregon Trucking Online")

        report_mock.assert_awaited_once()
        assert report_mock.await_args.kwargs["source"] == "inventory_fetch"
        assert report_mock.await_args.kwargs["fetch_id"] == fetch.id
        assert report_mock.await_args.kwargs["carrier_id"] == carrier.id

    async def test_mark_fetch_failed_reports_inventory_fetch(self, db, monkeypatch):
        from contextlib import asynccontextmanager

        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.permit import PermitFetchStatus, PermitInventoryFetch

        from src.workers.tasks import permit_sync

        carrier = Client(name="Mark Failed Hook Carrier", usdot_number="9990003")
        await carrier.save(db)
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type="oregon",
            status=PermitFetchStatus.in_progress,
        )
        await fetch.save(db)
        fetch_id, carrier_id = fetch.id, carrier.id

        # `_mark_fetch_failed` opens its own `get_async_db()` — point it at
        # this test's session/DB instead of a fresh (tableless) in-memory one.
        @asynccontextmanager
        async def _mock_get_async_db():
            yield db

        monkeypatch.setattr(permit_sync, "get_async_db", _mock_get_async_db)

        async def _noop_config_status(*args, **kwargs):
            return None

        monkeypatch.setattr(
            permit_sync, "_update_config_sync_status", _noop_config_status
        )

        async def _noop_notify(*args, **kwargs):
            return None

        monkeypatch.setattr(permit_sync, "_maybe_notify", _noop_notify)

        report_mock = AsyncMock()
        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            report_mock,
        )

        await permit_sync._mark_fetch_failed(
            fetch_id, carrier_id, "oregon", RuntimeError("worker crashed")
        )

        report_mock.assert_awaited_once()
        assert report_mock.await_args.kwargs["source"] == "inventory_fetch"
        assert report_mock.await_args.kwargs["carrier_id"] == carrier_id

    async def test_verify_credentials_generic_exception_reports_credential_verify(
        self, monkeypatch
    ):
        from src.workers.tasks import permit_sync

        report_mock = AsyncMock()
        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            report_mock,
        )

        await permit_sync._alert_credential_verify_failure(
            None, 7, "oregon", error_message="boom"
        )

        report_mock.assert_awaited_once()
        assert report_mock.await_args.kwargs["source"] == "credential_verify"
        assert report_mock.await_args.kwargs["portal"] == "oregon"
        assert report_mock.await_args.kwargs["carrier_id"] == 7
        assert report_mock.await_args.kwargs["error_message"] == "boom"
