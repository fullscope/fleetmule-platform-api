"""What the timeline says when a Clearinghouse query is submitted (Issue 3).

Production 2026-09 (candidate 9004): every full-query submit was logged as
"FMCSA Clearinghouse full check completed", then followed a week later by an
expiry because it never completed — the driver had only been sent a consent
request.

The sentences here are pinned verbatim: fleetmule-core migration
``unm0none1x2a`` rewrites old rows to the same wording, and its test pins the
same strings.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.workers.tasks.clearinghouse_browser import _submit_activity_description


@pytest.mark.parametrize(
    ("query_type", "status", "result", "expected"),
    [
        (
            "full",
            "consent_requested",
            "pending",
            "FMCSA Clearinghouse full query submitted — waiting for the "
            "driver's consent",
        ),
        (
            "limited",
            "limited_query_submitted",
            "pending",
            "FMCSA Clearinghouse limited query submitted — the result is not "
            "available yet",
        ),
        (
            "limited",
            "completed",
            "not_prohibited",
            "FMCSA Clearinghouse limited query completed — driver is not prohibited",
        ),
        (
            "limited",
            "completed",
            "prohibited",
            "FMCSA Clearinghouse limited query completed — driver is prohibited",
        ),
        (
            "limited",
            "completed",
            "not_found",
            "FMCSA Clearinghouse limited query completed — no record found in the "
            "Clearinghouse",
        ),
    ],
)
def test_submit_sentence_says_what_happened(query_type, status, result, expected):
    assert (
        _submit_activity_description(
            query_type,
            submission_status=status,
            result=result,
            query_id_missing=False,
        )
        == expected
    )


def test_an_untracked_submit_keeps_its_own_sentence():
    assert _submit_activity_description(
        "full",
        submission_status="consent_requested",
        result="pending",
        query_id_missing=True,
    ) == (
        "FMCSA Clearinghouse full query submitted — tracking ID not captured, "
        "pending automatic reconciliation"
    )


async def test_a_full_submit_is_logged_as_waiting_not_completed():
    """Through ``_run_check`` itself, so the wiring is covered too."""
    from src.workers.tasks.clearinghouse_browser import _run_check

    driver = MagicMock()
    driver.id = 9004
    driver.client_id = 63
    driver.first_name = "Test"
    driver.last_name = "Driver"
    driver.license_number = "B1234567"
    driver.license_state = "CA"
    driver.date_of_birth = MagicMock(month=5, day=9, year=1979)
    driver.save = AsyncMock()

    result = SimpleNamespace(
        success=True,
        cancelled=False,
        message="Full query consent request sent.",
        submission_status="consent_requested",
        result="pending",
        query_id="q-9004",
        query_id_missing=False,
        screenshot_bytes=None,
        pdf_bytes=None,
    )
    service = MagicMock()
    service.is_configured.return_value = True
    service.run_check = AsyncMock(return_value=result)
    db_ctx = MagicMock()
    db_ctx.__aenter__ = AsyncMock(return_value=MagicMock())
    db_ctx.__aexit__ = AsyncMock(return_value=False)
    activity_cls = MagicMock()
    activity_cls.return_value.save = AsyncMock()

    with (
        patch(
            "fleetmule_core.models.driver.Driver.find",
            new=AsyncMock(return_value=driver),
        ),
        patch(
            "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
            return_value=service,
        ),
        patch(
            "fleetmule_core.integrations.clearinghouse.DriverInfo",
            return_value=MagicMock(),
        ),
        patch("src.workers.async_bridge.get_async_db", return_value=db_ctx),
        patch("fleetmule_core.models.candidate.CandidateActivity", new=activity_cls),
    ):
        await _run_check(driver_id=9004, query_type="full", user_id="42")

    descriptions = [
        call.kwargs["description"]
        for call in activity_cls.call_args_list
        if call.kwargs.get("type") == "clearinghouse_queried"
    ]
    assert descriptions == [
        "FMCSA Clearinghouse full query submitted — waiting for the driver's consent"
    ]
