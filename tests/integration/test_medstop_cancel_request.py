"""Integration tests — ``POST .../drug-test/medstop/cancel-test-request``.

The MedStop call is patched at the service the route delegates to, so no
outbound request is ever made.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.integration.test_i3screen_scheduling import (
    _auth,
    _make_candidate,
    _make_carrier,
)

_SERVICE = "fleetmule_core.services.medstop_service.cancel_test_request_for_candidate"


def _cancelled() -> SimpleNamespace:
    return SimpleNamespace(
        success=True,
        message="Cancelled.",
        category=None,
        credential_source="carrier",
        request_id="R-1",
    )


def _url(client_id: int, candidate_id: int) -> str:
    return (
        f"/api/v1/carriers/{client_id}/candidates/{candidate_id}"
        "/drug-test/medstop/cancel-test-request"
    )


@pytest.mark.asyncio
async def test_cancel_without_a_body_sends_no_comment(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    """The comment is optional, so no body at all is a valid call."""
    carrier = await _make_carrier(db, admin_user, usdot="MSCANCEL01")
    candidate = await _make_candidate(db, carrier.id)
    cancel = AsyncMock(return_value=_cancelled())

    with patch(_SERVICE, new=cancel):
        response = await client.post(
            _url(carrier.id, candidate.id), headers=_auth(admin_token)
        )

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    assert cancel.await_args.kwargs["comment"] == ""


@pytest.mark.asyncio
async def test_cancel_passes_the_comment_through(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
) -> None:
    carrier = await _make_carrier(db, admin_user, usdot="MSCANCEL02")
    candidate = await _make_candidate(db, carrier.id)
    cancel = AsyncMock(return_value=_cancelled())

    with patch(_SERVICE, new=cancel):
        response = await client.post(
            _url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={"comment": "  rescheduled  "},
        )

    assert response.status_code == 200, response.text
    assert cancel.await_args.kwargs["comment"] == "rescheduled"
