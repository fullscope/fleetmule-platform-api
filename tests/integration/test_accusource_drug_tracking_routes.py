"""Integration tests — ``.../drug-test/accusource/tracking`` and ``/refresh``.

AccuSource is a mock: ``build_accusource_client`` is patched, so no request
leaves the process.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.accusource import AccuSourceCredentialsError
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.integration.test_i3screen_scheduling import (
    _auth,
    _make_candidate,
    _make_carrier,
)

_BUILD = "fleetmule_core.integrations.accusource.build_accusource_client"
_PID = "2127264"
_NOTES = {
    "provider": "accusource",
    "profile_id": _PID,
    "ordered_at": "2026-10-14T14:34:20+00:00",
    "ordered_by": "Eubert Yamit",
}


def _url(client_id: int, candidate_id: int, leaf: str) -> str:
    return (
        f"/api/v1/carriers/{client_id}/candidates/{candidate_id}"
        f"/drug-test/accusource/{leaf}"
    )


def _accusource(*statuses: str, pdf: bytes | None = b"%PDF") -> MagicMock:
    client = MagicMock()
    client.get_profile = AsyncMock(
        return_value={
            "payload": {
                "orders": [
                    {"id": 10406623, "statusId": s, "serviceTypeAlias": "drug"}
                    for s in statuses
                ]
            }
        }
    )
    client.get_drug_report_pdf = AsyncMock(return_value=pdf)
    client.download_report_url = AsyncMock(return_value=None)
    return client


@pytest.mark.asyncio
async def test_tracking_returns_the_stored_progress(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="ASTRACK01")
    candidate = await _make_candidate(db, carrier.id, notes=dict(_NOTES))

    with patch(_BUILD, new_callable=AsyncMock) as build:
        response = await client.get(
            _url(carrier.id, candidate.id, "tracking"), headers=_auth(admin_token)
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["profile_id"] == _PID
    assert body["stage"] == "ordered"
    assert body["steps"][0] == {
        "key": "ordered",
        "label": "Ordered",
        "state": "current",
        "at": "2026-10-14T14:34:20Z",
    }
    assert body["timeline"][-1]["title"] == "Drug test ordered"
    # Reading the card calls nothing.
    build.assert_not_awaited()


@pytest.mark.asyncio
async def test_tracking_without_an_accusource_order_is_unsuccessful(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="ASTRACK02")
    candidate = await _make_candidate(
        db, carrier.id, notes={"provider": "medstop", "medstop_request_id": "X"}
    )

    response = await client.get(
        _url(carrier.id, candidate.id, "tracking"), headers=_auth(admin_token)
    )

    assert response.status_code == 200, response.text
    assert response.json()["success"] is False
    assert response.json()["steps"] == []


@pytest.mark.asyncio
async def test_refresh_records_a_cancelled_order(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="ASTRACK03")
    candidate = await _make_candidate(db, carrier.id, notes=dict(_NOTES))
    candidate.drug_test_status = "scheduled"
    await candidate.save(db)

    with (
        patch(_BUILD, new_callable=AsyncMock, return_value=_accusource("cancelled")),
        patch(
            "fleetmule_core.services.notification_service.notify_client_users_rbac",
            new_callable=AsyncMock,
        ) as notice,
    ):
        response = await client.post(
            _url(carrier.id, candidate.id, "refresh"), headers=_auth(admin_token)
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["refreshed"] is True
    assert body["stage"] == "cancelled"
    assert body["outcome"] == "cancelled"
    assert body["checked_at"] is not None
    notice.assert_awaited_once()
    await db.refresh(candidate)
    assert candidate.drug_test_status == "scheduled"


@pytest.mark.asyncio
async def test_refresh_moves_a_completed_order_to_results_ready(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="ASTRACK04")
    candidate = await _make_candidate(db, carrier.id, notes=dict(_NOTES))

    with (
        patch(_BUILD, new_callable=AsyncMock, return_value=_accusource("completed")),
        patch(
            "fleetmule_core.services.screening_report_service.attach_screening_report",
            new_callable=AsyncMock,
            return_value=("s3-key", 77),
        ),
        patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ) as notice,
    ):
        response = await client.post(
            _url(carrier.id, candidate.id, "refresh"), headers=_auth(admin_token)
        )

    assert response.status_code == 200, response.text
    assert response.json()["stage"] == "report_ready"
    notice.assert_awaited_once()
    await db.refresh(candidate)
    assert candidate.drug_test_status == "results_ready"
    assert candidate.drug_test_notes["drug_report_document_id"] == 77
    # The results banner's status line is not left at a webhook's "In Progress".
    assert candidate.drug_test_notes["accusource_status"] == "Completed"


@pytest.mark.asyncio
async def test_refresh_says_when_accusource_cannot_be_read(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="ASTRACK05")
    candidate = await _make_candidate(db, carrier.id, notes=dict(_NOTES))
    broken = _accusource()
    broken.get_profile = AsyncMock(side_effect=RuntimeError("502"))

    with patch(_BUILD, new_callable=AsyncMock, return_value=broken):
        response = await client.post(
            _url(carrier.id, candidate.id, "refresh"), headers=_auth(admin_token)
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["refreshed"] is False
    assert body["message"] == "AccuSource could not be reached."
    assert body["stage"] == "ordered"


@pytest.mark.asyncio
async def test_refresh_without_credentials_reports_it(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="ASTRACK06")
    candidate = await _make_candidate(db, carrier.id, notes=dict(_NOTES))

    with patch(
        _BUILD,
        new_callable=AsyncMock,
        side_effect=AccuSourceCredentialsError("No AccuSource credentials."),
    ):
        response = await client.post(
            _url(carrier.id, candidate.id, "refresh"), headers=_auth(admin_token)
        )

    assert response.status_code == 200, response.text
    assert response.json()["refreshed"] is False
    assert "credentials" in response.json()["message"]


@pytest.mark.parametrize("leaf,method", [("tracking", "get"), ("refresh", "post")])
@pytest.mark.asyncio
async def test_a_user_outside_the_carrier_is_refused(
    client: AsyncClient,
    db: AsyncSession,
    admin_user: User,
    test_token: str,
    leaf: str,
    method: str,
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot=f"ASTRACK7{leaf[0]}")
    candidate = await _make_candidate(db, carrier.id, notes=dict(_NOTES))

    with patch(_BUILD, new_callable=AsyncMock) as build:
        response = await getattr(client, method)(
            _url(carrier.id, candidate.id, leaf), headers=_auth(test_token)
        )

    assert response.status_code == 403, response.text
    build.assert_not_awaited()
