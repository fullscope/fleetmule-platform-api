"""Unit tests for ``get_current_user_id`` — the DB-free JWT auth dependency.

Backs the voice presence endpoints (``/heartbeat``, ``/offline``). Must
enforce the same JWT guards as ``get_current_user`` Path 1 without ever
opening a DB session.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.deps import CurrentUserId
from src.settings import get_settings


def _build_app() -> FastAPI:
    app = FastAPI()

    @app.get("/whoami")
    async def whoami(user_id: CurrentUserId) -> dict:
        return {"user_id": user_id}

    return app


def _jwt_secret() -> str:
    secret = get_settings().SECRET_KEY
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    return secret


def _make_token(
    *,
    sub: str | None = "42",
    token_type: str | None = "access",
    expires_in: timedelta = timedelta(minutes=5),
    secret: str | None = None,
) -> str:
    payload: dict = {"exp": datetime.now(UTC) + expires_in}
    if sub is not None:
        payload["sub"] = sub
    if token_type is not None:
        payload["type"] = token_type
    return jwt.encode(
        payload, secret or _jwt_secret(), algorithm=get_settings().ALGORITHM
    )


class TestGetCurrentUserId:
    def test_valid_access_token_resolves_user_id(self):
        client = TestClient(_build_app())
        resp = client.get(
            "/whoami", headers={"Authorization": f"Bearer {_make_token(sub='42')}"}
        )
        assert resp.status_code == 200
        assert resp.json() == {"user_id": 42}

    def test_missing_token_is_401(self):
        client = TestClient(_build_app())
        assert client.get("/whoami").status_code == 401

    def test_mfa_token_is_rejected(self):
        """An MFA step-up token proves only the password step — it must not
        pass as a bearer token here any more than in get_current_user."""
        client = TestClient(_build_app())
        token = _make_token(token_type="mfa")
        resp = client.get("/whoami", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401

    def test_token_without_type_is_rejected(self):
        client = TestClient(_build_app())
        token = _make_token(token_type=None)
        resp = client.get("/whoami", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401

    def test_expired_token_is_rejected(self):
        client = TestClient(_build_app())
        token = _make_token(expires_in=timedelta(minutes=-1))
        resp = client.get("/whoami", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401

    def test_wrong_signature_is_rejected(self):
        client = TestClient(_build_app())
        token = _make_token(secret="not-the-real-secret")
        resp = client.get("/whoami", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401

    def test_missing_sub_is_rejected(self):
        client = TestClient(_build_app())
        token = _make_token(sub=None)
        resp = client.get("/whoami", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401

    def test_non_numeric_sub_is_rejected(self):
        client = TestClient(_build_app())
        token = _make_token(sub="not-a-user-id")
        resp = client.get("/whoami", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401
