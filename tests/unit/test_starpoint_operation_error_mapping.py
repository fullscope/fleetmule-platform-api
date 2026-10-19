"""``_raise_starpoint_operation_error``: the response contract every StarPoint
MVR route answers a portal failure with.

Every status carries ``detail={"code": <category>, "message": <text>}``. The
web client used to turn every 409 into "An MVR order for this driver is
already in flight", because a bare string left it nothing else to go on —
which hid ``order_outcome_unknown`` (an order may have been placed and
charged) behind the same words as a double tap. ``code`` is what lets it tell
them apart; ``message`` is what it shows.

Built from core's own failure builders rather than hand-made summaries, so a
change to core's wording or categories shows up here rather than only in
production.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

failures = pytest.importorskip("fleetmule_core.integrations.starpoint.failures")

from src.api.v1.endpoints.candidates import (  # noqa: E402
    _raise_starpoint_operation_error,
)


def _raised(summary) -> HTTPException:
    with pytest.raises(HTTPException) as info:
        _raise_starpoint_operation_error(failures.StarpointOperationError(summary))
    return info.value


def _folded(summary) -> str:
    return f"{summary.detail} {summary.suggested_action}"


class TestEveryStatusAnswersCodeAndMessage:
    def test_login_cooldown_is_429_with_retry_after_and_an_object_detail(self):
        summary = failures.login_cooldown_failure(retry_after_seconds=240)

        exc = _raised(summary)

        assert exc.status_code == 429
        assert exc.headers == {"Retry-After": "240"}
        assert exc.detail == {"code": "login_cooldown", "message": _folded(summary)}

    @pytest.mark.parametrize(
        "summary",
        [
            failures.invalid_credentials_failure(),
            failures.validation_error_failure("Date of birth is invalid"),
            failures.order_not_found_failure("FM-123"),
        ],
        ids=lambda s: s.category,
    )
    def test_caller_errors_are_400_and_keep_the_suggested_action(self, summary):
        """A 400 used to drop ``suggested_action`` — so "invalid credentials"
        lost the half telling the carrier to fix their saved login."""
        exc = _raised(summary)

        assert exc.status_code == 400
        assert exc.detail == {"code": summary.category, "message": _folded(summary)}
        assert summary.suggested_action in exc.detail["message"]

    def test_no_card_on_file_is_400_telling_the_carrier_to_add_a_card(self):
        """A StarPoint account with no credit card saved cannot order: only
        the account owner can fix that, in the portal, so it is a caller
        error like ``invalid_credentials`` — never a 502, which the web
        client shows as a gateway failure to retry. Built by hand so the
        contract holds at a pin that predates core's builder."""
        summary = failures.starpoint_failure(
            title="Your StarPoint account has no card on file",
            detail="This StarPoint account does not have a card saved.",
            category="no_card_on_file",
            suggested_action="Add a credit card to your StarPoint account.",
            retry_eligible=False,
        )

        exc = _raised(summary)

        assert exc.status_code == 400
        assert exc.detail == {"code": "no_card_on_file", "message": _folded(summary)}

    @pytest.mark.skipif(
        not hasattr(failures, "no_card_on_file_failure"),
        reason="fleetmule-core at this pin predates no_card_on_file",
    )
    def test_core_no_card_on_file_builder_is_400(self):
        summary = failures.no_card_on_file_failure()

        exc = _raised(summary)

        assert exc.status_code == 400
        assert exc.detail["code"] == "no_card_on_file"
        assert exc.detail["message"] == _folded(summary)

    @pytest.mark.parametrize(
        "summary",
        [
            failures.already_ordered_failure("FM-123", "998877"),
            failures.order_outcome_unknown_failure("FM-123"),
            failures.already_in_flight_failure(reason="A request is in progress."),
        ],
        ids=lambda s: s.category,
    )
    def test_conflicts_are_409_and_name_which_conflict(self, summary):
        exc = _raised(summary)

        assert exc.status_code == 409
        assert exc.detail == {"code": summary.category, "message": _folded(summary)}

    def test_the_three_conflicts_are_distinguishable_by_code(self):
        """The whole point of the change: one 409 is a harmless double tap,
        another is a possible charge, and the client can now tell which."""
        codes = {
            _raised(summary).detail["code"]
            for summary in (
                failures.already_ordered_failure("FM-1", "1"),
                failures.order_outcome_unknown_failure("FM-1"),
                failures.already_in_flight_failure(reason="busy"),
            )
        }

        assert codes == {
            "already_ordered",
            "order_outcome_unknown",
            "already_in_flight",
        }

    @pytest.mark.parametrize(
        "summary",
        [
            failures.captcha_failed_failure(),
            failures.session_expired_failure("order"),
            failures.portal_unavailable_failure(RuntimeError("boom")),
            # A category this repo has never heard of — a newer core's
            # ``portal_error_page``, say — falls through to 502 like any other
            # portal failure, with the same shape.
            failures.starpoint_failure(
                title="StarPoint showed an error page",
                detail="StarPoint answered with its own error page.",
                category="portal_error_page",
                suggested_action="Retry in a few minutes.",
            ),
        ],
        ids=lambda s: s.category,
    )
    def test_everything_else_is_502_with_the_same_shape(self, summary):
        exc = _raised(summary)

        assert exc.status_code == 502
        assert exc.detail == {"code": summary.category, "message": _folded(summary)}

    @pytest.mark.skipif(
        not hasattr(failures, "portal_error_page_failure"),
        reason="fleetmule-core at this pin predates portal_error_page",
    )
    def test_core_portal_error_page_is_502_naming_the_step(self):
        summary = failures.portal_error_page_failure(
            step="order wizard step 2 (driver details)"
        )

        exc = _raised(summary)

        assert exc.status_code == 502
        assert exc.detail["code"] == "portal_error_page"
        assert "order wizard step 2" in exc.detail["message"]
        assert exc.detail["message"] == _folded(summary)

    def test_a_summary_without_a_suggested_action_is_just_its_detail(self):
        summary = failures.starpoint_failure(
            title="t", detail="Only the detail.", category="portal_error_page"
        )

        assert _raised(summary).detail == {
            "code": "portal_error_page",
            "message": "Only the detail.",
        }


class TestGeoBlockedNeverShowsTheOperatorFix:
    def test_geo_blocked_tells_the_carrier_to_contact_support(self):
        summary = failures.geo_blocked_failure()
        # Core's action is an instruction to whoever runs the deployment.
        assert "APP_STARPOINT__PROXY_URL" in summary.suggested_action

        exc = _raised(summary)

        assert exc.status_code == 502
        assert exc.detail == {
            "code": "geo_blocked",
            "message": f"{summary.detail} Contact Fleetmule support.",
        }
        assert "APP_STARPOINT" not in exc.detail["message"]
        assert "proxy" not in exc.detail["message"].lower()

    def test_the_operator_fix_stays_in_the_warning_log(self, monkeypatch):
        import src.api.v1.endpoints.candidates as candidates_module

        logged: list[tuple[str, dict]] = []

        class _Logger:
            def warning(self, event, **kwargs):
                logged.append((event, kwargs))

        monkeypatch.setattr(candidates_module, "logger", _Logger())

        _raised(failures.geo_blocked_failure())

        assert logged and logged[0][0] == "starpoint_operation_failed"
        assert logged[0][1]["category"] == "geo_blocked"
        assert "APP_STARPOINT__PROXY_URL" in logged[0][1]["suggested_action"]
