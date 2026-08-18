"""Integration tests for the "Meet Molly" setup wizard endpoints.

Auth is CurrentUser only — no carrier permission, no client_id.
"""

import pytest
from fleetmule_core.models.user_connection import (
    ConnectionStatus,
    ConnectorProvider,
)
from fleetmule_core.models.user_onboarding import USER_ONBOARDING_STEP_ORDER
from fleetmule_core.services import user_connection_service

pytestmark = pytest.mark.asyncio


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ── GET ──────────────────────────────────────────────────────────────────────


async def test_get_onboarding_auto_creates_state(client, test_user, test_token):
    response = await client.get(
        "/api/v1/users/me/onboarding", headers=_auth(test_token)
    )
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == test_user.id
    assert body["completed_steps"] == []
    assert body["skipped_steps"] == []
    assert body["current_step"] == USER_ONBOARDING_STEP_ORDER[0]
    assert body["dismissed_at"] is None
    assert body["completed_at"] is None
    assert body["is_complete"] is False
    assert body["remaining_steps"] == USER_ONBOARDING_STEP_ORDER
    assert body["telegram_connected"] is False
    assert body["calendar_connected"] is False


async def test_get_onboarding_requires_auth(client):
    response = await client.get("/api/v1/users/me/onboarding")
    assert response.status_code == 401


async def test_get_onboarding_returns_same_row_on_repeat_calls(
    client, test_user, test_token
):
    first = await client.get("/api/v1/users/me/onboarding", headers=_auth(test_token))
    second = await client.get("/api/v1/users/me/onboarding", headers=_auth(test_token))
    assert first.json()["id"] == second.json()["id"]


# ── complete-step / skip-step ───────────────────────────────────────────────


async def test_complete_step_is_idempotent(client, test_user, test_token):
    for _ in range(2):
        response = await client.post(
            "/api/v1/users/me/onboarding/complete-step",
            json={"step": "theme"},
            headers=_auth(test_token),
        )
        assert response.status_code == 200
    body = response.json()
    assert body["completed_steps"] == ["theme"]
    assert body["current_step"] == "telegram"


async def test_skip_step_is_idempotent(client, test_user, test_token):
    for _ in range(2):
        response = await client.post(
            "/api/v1/users/me/onboarding/skip-step",
            json={"step": "telegram"},
            headers=_auth(test_token),
        )
        assert response.status_code == 200
    body = response.json()
    assert body["skipped_steps"] == ["telegram"]


async def test_complete_step_unknown_step_is_422(client, test_user, test_token):
    response = await client.post(
        "/api/v1/users/me/onboarding/complete-step",
        json={"step": "not-a-real-step"},
        headers=_auth(test_token),
    )
    assert response.status_code == 422


async def test_skip_step_unknown_step_is_422(client, test_user, test_token):
    response = await client.post(
        "/api/v1/users/me/onboarding/skip-step",
        json={"step": "not-a-real-step"},
        headers=_auth(test_token),
    )
    assert response.status_code == 422


async def test_complete_step_requires_auth(client):
    response = await client.post(
        "/api/v1/users/me/onboarding/complete-step", json={"step": "theme"}
    )
    assert response.status_code == 401


async def test_completed_at_set_once_all_steps_resolved(client, test_user, test_token):
    for step in USER_ONBOARDING_STEP_ORDER[:-1]:
        response = await client.post(
            "/api/v1/users/me/onboarding/complete-step",
            json={"step": step},
            headers=_auth(test_token),
        )
        assert response.json()["completed_at"] is None

    response = await client.post(
        "/api/v1/users/me/onboarding/skip-step",
        json={"step": USER_ONBOARDING_STEP_ORDER[-1]},
        headers=_auth(test_token),
    )
    body = response.json()
    assert body["completed_at"] is not None
    assert body["is_complete"] is True
    assert body["remaining_steps"] == []
    assert body["current_step"] is None


# ── dismiss ──────────────────────────────────────────────────────────────────


async def test_dismiss_sets_dismissed_at(client, test_user, test_token):
    response = await client.post(
        "/api/v1/users/me/onboarding/dismiss", headers=_auth(test_token)
    )
    assert response.status_code == 200
    body = response.json()
    assert body["dismissed_at"] is not None
    assert body["completed_at"] is None


async def test_dismiss_requires_auth(client):
    response = await client.post("/api/v1/users/me/onboarding/dismiss")
    assert response.status_code == 401


# ── derived flags ────────────────────────────────────────────────────────────


async def test_telegram_connected_flag_reflects_user_field(
    client, db, test_user, test_token
):
    response = await client.get(
        "/api/v1/users/me/onboarding", headers=_auth(test_token)
    )
    assert response.json()["telegram_connected"] is False

    test_user.telegram_chat_id = "123456"
    db.add(test_user)
    await db.commit()

    response = await client.get(
        "/api/v1/users/me/onboarding", headers=_auth(test_token)
    )
    assert response.json()["telegram_connected"] is True


async def test_calendar_connected_flag_reflects_active_connection(
    client, db, test_user, test_token
):
    response = await client.get(
        "/api/v1/users/me/onboarding", headers=_auth(test_token)
    )
    assert response.json()["calendar_connected"] is False

    await user_connection_service.upsert_connection(
        db,
        test_user.id,
        ConnectorProvider.google_calendar,
        refresh_token="1//refresh",
        granted_scopes="cal-scope",
    )
    await db.commit()

    response = await client.get(
        "/api/v1/users/me/onboarding", headers=_auth(test_token)
    )
    assert response.json()["calendar_connected"] is True


async def test_calendar_connected_flag_false_when_connection_errored(
    client, db, test_user, test_token
):
    connection = await user_connection_service.upsert_connection(
        db,
        test_user.id,
        ConnectorProvider.google_calendar,
        refresh_token="1//refresh",
        granted_scopes="cal-scope",
    )
    connection.status = ConnectionStatus.error
    db.add(connection)
    await db.commit()

    response = await client.get(
        "/api/v1/users/me/onboarding", headers=_auth(test_token)
    )
    assert response.json()["calendar_connected"] is False
