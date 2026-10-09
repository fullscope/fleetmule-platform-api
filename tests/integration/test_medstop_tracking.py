"""Integration tests — ``GET .../drug-test/medstop/tracking``.

The service the route delegates to is patched, so no request reaches MedStop.
The snapshot itself is built by fleetmule-core's real mapper.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.integrations.medstop.test_request import MedStopRequestDetail
from fleetmule_core.integrations.medstop.tracking import build_tracking_snapshot
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.integration.test_i3screen_scheduling import (
    _auth,
    _make_candidate,
    _make_carrier,
)

_SERVICE = "fleetmule_core.services.medstop_service.track_test_request_for_candidate"
_NOTES = {"provider": "medstop", "medstop_request_id": "F065EDFA"}


def _url(client_id: int, candidate_id: int) -> str:
    return (
        f"/api/v1/carriers/{client_id}/candidates/{candidate_id}"
        "/drug-test/medstop/tracking"
    )


def _final_negative_snapshot():
    request = MedStopRequestDetail.from_api(
        {
            "id": "F065EDFA",
            "status": "COMPLETED",
            "location": "LCD AGENCY SERVICES - COLUMBUS",
            "requestd": "2026-09-29T00:00:00Z",
            "requestt": "04:30 PM",
            "testid": "A9098F9B",
            "testdate": "2026-09-29T15:24:00Z",
        }
    )
    return build_tracking_snapshot(
        request,
        test_history=[
            {"created": "2026-10-01T04:00:02.11", "status": "CLOSED", "info": "X"},
            {"created": "2026-09-29T17:27:16.747", "status": "COMPLETED"},
        ],
        test_details={
            "dresult": "NEGATIVE",
            "reviewed": "2026-09-30T12:56:00Z",
            "specimenid": "CF28681826",
        },
    )


@pytest.mark.asyncio
async def test_tracking_returns_the_snapshot(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="MSTRACK01")
    candidate = await _make_candidate(db, carrier.id, notes=_NOTES)
    track = AsyncMock(
        return_value=SimpleNamespace(
            success=True,
            message="Released.",
            category=None,
            snapshot=_final_negative_snapshot(),
            checked_at=datetime(2026, 10, 8, 23, 0, tzinfo=UTC),
        )
    )

    with patch(_SERVICE, new=track):
        response = await client.get(
            _url(carrier.id, candidate.id), headers=_auth(admin_token)
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["stage"] == "final"
    assert body["can_cancel"] is False
    assert body["collected_date"] == "2026-09-29"
    assert body["collected_time"] == "03:24 PM"
    assert body["outcome"]["kind"] == "negative"
    assert body["outcome"]["reviewed_date"] == "2026-09-30"
    assert [s["state"] for s in body["steps"]] == ["done"] * 5
    # Server time (US Central) is reported as UTC.
    collected = next(s for s in body["steps"] if s["key"] == "collected")
    assert collected["at"].startswith("2026-09-29T22:27:16")
    assert track.await_args.args[2].id == candidate.id


@pytest.mark.asyncio
async def test_tracking_reports_a_medstop_failure_as_unsuccessful(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="MSTRACK02")
    candidate = await _make_candidate(db, carrier.id, notes=_NOTES)
    track = AsyncMock(
        return_value=SimpleNamespace(
            success=False,
            message="Could not reach the MedStop API.",
            category="portal_error",
            snapshot=None,
            checked_at=None,
        )
    )

    with patch(_SERVICE, new=track):
        response = await client.get(
            _url(carrier.id, candidate.id), headers=_auth(admin_token)
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["category"] == "portal_error"
    assert body["stage"] is None
    assert body["steps"] == []


@pytest.mark.asyncio
async def test_tracking_refuses_a_user_outside_the_carrier(
    client: AsyncClient,
    db: AsyncSession,
    admin_user: User,
    test_token: str,
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="MSTRACK03")
    candidate = await _make_candidate(db, carrier.id, notes=_NOTES)
    track = AsyncMock()

    with patch(_SERVICE, new=track):
        response = await client.get(
            _url(carrier.id, candidate.id), headers=_auth(test_token)
        )

    assert response.status_code == 403, response.text
    track.assert_not_awaited()
