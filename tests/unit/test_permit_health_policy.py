"""Alert-policy unit tests for the permit-portal health check (R2).

Two things under test:

- The pure classification logic in ``src/workers/tasks/permit_health.py``
  (``_compute_outcome`` — structural-vs-transient, degraded-vs-failed,
  1st-vs-2nd-consecutive; ``_is_quarantined`` — the stateless 24h lockout
  derivation).
- The operator-error-gate bypass this feature needed in
  ``permit_dev_alert_service`` (``_looks_like_operator_error`` with
  ``is_health_check=True`` must never suppress a credential/lockout-class
  failure) plus the new no-Linear recovery ping.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

from fleetmule_core.models.permit_health import PermitPortalHealthCheck
from pydantic import SecretStr

from src.services import permit_dev_alert_service as svc
from src.workers.tasks.permit_health import (
    _STATUS_DEGRADED,
    _STATUS_FAILED,
    _STATUS_OK,
    _classify_category,
    _compute_outcome,
    _is_quarantined,
)


def _login_ok() -> dict:
    return {"class_": "ok", "category": None, "summary": None, "checks": {"ok": True}}


def _login_fail(class_: str, category: str) -> dict:
    return {
        "class_": class_,
        "category": category,
        "summary": {"category": category, "detail": "x", "portal_issue": None},
        "checks": {"ok": False, "category": category},
    }


def _row(status: str, *, hours_ago: float = 0) -> PermitPortalHealthCheck:
    return PermitPortalHealthCheck(
        portal="oregon",
        status=status,
        checks={},
        carrier_id=1,
        checked_at=datetime.now(UTC) - timedelta(hours=hours_ago),
    )


class TestClassifyCategory:
    def test_known_transient_categories_are_transient(self):
        for category in (
            "portal_unavailable",
            "captcha_failed",
            "portal_error",
            "ambiguous_response",
            "automation_interrupted",
        ):
            assert _classify_category(category) == "transient"

    def test_structural_and_unrecognised_categories_default_structural(self):
        for category in (
            "portal_layout_changed",
            "invalid_credentials",
            "account_locked",
            "totally_unrecognised_category",
            "unknown",
        ):
            assert _classify_category(category) == "structural"


class TestComputeOutcome:
    def test_all_ok_is_ok_and_never_alerts(self):
        status, alert, category, summary = _compute_outcome(
            _login_ok(), None, previous=None
        )
        assert status == _STATUS_OK
        assert alert is False
        assert category is None
        assert summary is None

    def test_structural_login_failure_alerts_immediately(self):
        login = _login_fail("structural", "portal_layout_changed")
        status, alert, category, _summary = _compute_outcome(login, None, previous=None)
        assert status == _STATUS_FAILED
        assert alert is True
        assert category == "portal_layout_changed"

    def test_credential_class_structural_failure_alerts_even_with_no_history(self):
        login = _login_fail("structural", "account_locked")
        status, alert, category, _summary = _compute_outcome(login, None, previous=None)
        assert status == _STATUS_FAILED
        assert alert is True
        assert category == "account_locked"

    def test_transient_first_failure_is_silently_degraded(self):
        login = _login_fail("transient", "portal_unavailable")
        status, alert, _category, _summary = _compute_outcome(
            login, None, previous=None
        )
        assert status == _STATUS_DEGRADED
        assert alert is False

    def test_transient_second_consecutive_failure_alerts(self):
        login = _login_fail("transient", "portal_unavailable")
        previous = _row(_STATUS_DEGRADED)
        status, alert, _category, _summary = _compute_outcome(
            login, None, previous=previous
        )
        assert status == _STATUS_FAILED
        assert alert is True

    def test_transient_failure_after_a_failed_previous_also_alerts(self):
        login = _login_fail("transient", "portal_unavailable")
        previous = _row(_STATUS_FAILED)
        status, alert, _category, _summary = _compute_outcome(
            login, None, previous=previous
        )
        assert status == _STATUS_FAILED
        assert alert is True

    def test_transient_failure_after_a_prior_ok_stays_degraded(self):
        login = _login_fail("transient", "portal_unavailable")
        previous = _row(_STATUS_OK)
        status, alert, _category, _summary = _compute_outcome(
            login, None, previous=previous
        )
        assert status == _STATUS_DEGRADED
        assert alert is False

    def test_deep_check_failure_with_login_ok_drives_the_outcome(self):
        deep = {
            "class_": "structural",
            "category": "unexpected_error",
            "summary": {"category": "unexpected_error"},
            "checks": {"ok": False},
        }
        status, alert, category, _summary = _compute_outcome(
            _login_ok(), deep, previous=None
        )
        assert status == _STATUS_FAILED
        assert alert is True
        assert category == "unexpected_error"

    def test_deep_check_ok_does_not_override_a_login_failure(self):
        login = _login_fail("structural", "portal_layout_changed")
        deep = {"class_": "ok", "category": None, "summary": None, "checks": {}}
        status, alert, category, _summary = _compute_outcome(login, deep, previous=None)
        assert status == _STATUS_FAILED
        assert category == "portal_layout_changed"


class TestIsQuarantined:
    async def test_no_rows_not_quarantined(self, db):
        assert await _is_quarantined(db, "oregon") is False

    async def test_recent_lockout_failure_summary_quarantines(self, db):
        row = PermitPortalHealthCheck(
            portal="oregon",
            status=_STATUS_FAILED,
            checks={"login": {"category": "account_locked"}},
            failure_summary={"category": "account_locked"},
            carrier_id=1,
            checked_at=datetime.now(UTC),
        )
        await row.save(db)
        assert await _is_quarantined(db, "oregon") is True

    async def test_lockout_category_from_checks_when_no_failure_summary(self, db):
        row = PermitPortalHealthCheck(
            portal="oregon",
            status=_STATUS_FAILED,
            checks={"login": {"category": "invalid_credentials"}},
            failure_summary=None,
            carrier_id=1,
            checked_at=datetime.now(UTC),
        )
        await row.save(db)
        assert await _is_quarantined(db, "oregon") is True

    async def test_lockout_failure_older_than_24h_does_not_quarantine(self, db):
        row = PermitPortalHealthCheck(
            portal="oregon",
            status=_STATUS_FAILED,
            checks={"login": {"category": "account_locked"}},
            failure_summary={"category": "account_locked"},
            carrier_id=1,
            checked_at=datetime.now(UTC) - timedelta(hours=25),
        )
        await row.save(db)
        assert await _is_quarantined(db, "oregon") is False

    async def test_non_lockout_failure_does_not_quarantine(self, db):
        row = PermitPortalHealthCheck(
            portal="oregon",
            status=_STATUS_FAILED,
            checks={"login": {"category": "portal_layout_changed"}},
            failure_summary={"category": "portal_layout_changed"},
            carrier_id=1,
            checked_at=datetime.now(UTC),
        )
        await row.save(db)
        assert await _is_quarantined(db, "oregon") is False

    async def test_quarantine_is_scoped_to_portal_only_not_carrier(self, db):
        """A lockout row recorded under one carrier still quarantines the
        portal even after `_select_credential_carrier` picks a *different*
        carrier next run — portal health is a property of the portal, not
        of whichever carrier happened to be borrowed to check it."""
        row = PermitPortalHealthCheck(
            portal="oregon",
            status=_STATUS_FAILED,
            checks={"login": {"category": "account_locked"}},
            failure_summary={"category": "account_locked"},
            carrier_id=1,
            checked_at=datetime.now(UTC),
        )
        await row.save(db)
        assert await _is_quarantined(db, "oregon") is True
        assert await _is_quarantined(db, "kentucky") is False


def _filing(monkeypatch, result=None):
    from fleetmule_core.integrations.linear import LinearFiling

    mock = AsyncMock()
    mock.return_value = result or LinearFiling(
        action="created",
        identifier="ENG-1",
        url="https://linear.app/fleetmule/issue/ENG-1",
        occurrences=1,
    )
    monkeypatch.setattr(
        "src.services.permit_linear_service.report_permit_failure_to_linear", mock
    )
    return mock


class TestOperatorErrorGateHealthCheckBypass:
    def test_ordinary_credential_failure_is_suppressed(self):
        failure = {"category": "invalid_credentials", "portal_issue": None}
        assert svc._looks_like_operator_error(failure) is True

    def test_health_check_credential_failure_is_never_suppressed(self):
        failure = {"category": "invalid_credentials", "portal_issue": None}
        assert svc._looks_like_operator_error(failure, is_health_check=True) is False

    def test_health_check_lockout_failure_is_never_suppressed(self):
        failure = {"category": "account_locked", "portal_issue": None}
        assert svc._looks_like_operator_error(failure, is_health_check=True) is False

    def test_health_check_still_ignores_empty_failure(self):
        assert svc._looks_like_operator_error({}, is_health_check=True) is False

    def test_health_check_still_respects_an_explicit_portal_issue(self):
        # portal_issue set ⇒ not an operator-error candidate at all, health
        # check or not — unaffected by the bypass.
        failure = {
            "category": "invalid_credentials",
            "portal_issue": "The portal is down",
        }
        assert svc._looks_like_operator_error(failure, is_health_check=True) is False
        assert svc._looks_like_operator_error(failure) is False


class TestReportPermitRecovery:
    async def test_noop_when_dev_alerts_disabled(self, monkeypatch, test_settings):
        monkeypatch.setattr(test_settings, "PERMIT_DEV_ALERTS_ENABLED", False)
        calls = []
        monkeypatch.setattr(svc, "_send_slack", AsyncMock(side_effect=calls.append))
        monkeypatch.setattr(svc, "_send_telegram", AsyncMock(side_effect=calls.append))
        await svc.report_permit_recovery(portal="oregon", carrier_id=7)
        assert calls == []

    async def test_sends_a_short_recovery_ping_with_no_linear_call(
        self, monkeypatch, test_settings
    ):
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

        linear_mock = _filing(monkeypatch)
        slack_mock = AsyncMock()
        telegram_mock = AsyncMock()
        monkeypatch.setattr(svc, "_send_slack", slack_mock)
        monkeypatch.setattr(svc, "_send_telegram", telegram_mock)

        await svc.report_permit_recovery(portal="kentucky", carrier_id=42)

        linear_mock.assert_not_called()
        slack_mock.assert_called_once()
        telegram_mock.assert_called_once()
        message = slack_mock.call_args.args[0]
        assert "[HEALTH CHECK]" in message
        assert "recovered" in message
        assert "carrier #42" in message

    async def test_never_raises_even_when_a_channel_send_blows_up(
        self, monkeypatch, test_settings
    ):
        monkeypatch.setattr(test_settings, "PERMIT_DEV_ALERTS_ENABLED", True)
        monkeypatch.setattr(
            test_settings,
            "SLACK_INFRA_WEBHOOK_URL",
            SecretStr("https://hooks.slack.test/services/x/y/z"),
        )
        monkeypatch.setattr(
            svc, "_send_slack", AsyncMock(side_effect=RuntimeError("boom"))
        )
        monkeypatch.setattr(svc, "_send_telegram", AsyncMock())
        # Must not raise.
        await svc.report_permit_recovery(portal="oregon", carrier_id=1)
