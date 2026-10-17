"""Integration tests for the self-service password-reset flow."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import jwt
import pytest
import structlog
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.auth import limiter as _auth_limiter
from src.core import security

FORGOT_URL = "/api/v1/auth/forgot-password"
RESET_URL = "/api/v1/auth/reset-password"
LOGIN_URL = "/api/v1/auth/login"


@pytest.fixture(autouse=True)
def _reset_auth_rate_limiter():
    # Auth router's Limiter is module-level, so counters accumulate across
    # tests and legitimate requests start returning 429.
    _auth_limiter.reset()
    yield
    _auth_limiter.reset()


class TestForgotPassword:
    @pytest.mark.asyncio
    async def test_returns_generic_202_for_registered_email(
        self, client: AsyncClient, test_user: User
    ):
        response = await client.post(FORGOT_URL, json={"email": test_user.email})

        assert response.status_code == 202
        body = response.json()
        assert "detail" in body
        assert "reset link" in body["detail"].lower()

    @pytest.mark.asyncio
    async def test_returns_same_generic_202_for_unknown_email(
        self, client: AsyncClient
    ):
        """No account-enumeration: unknown emails get the same response."""
        response = await client.post(FORGOT_URL, json={"email": "nobody@example.com"})

        assert response.status_code == 202
        assert "reset link" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_sends_email_with_idempotency_key(
        self, client: AsyncClient, test_user: User
    ):
        """EMAIL-DELIV-B A4: the reset email must carry an idempotency_key
        (previously missing, which fired
        ``resend_send_missing_idempotency_key``)."""
        mock_email = MagicMock()

        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=mock_email,
        ):
            response = await client.post(FORGOT_URL, json={"email": test_user.email})

        assert response.status_code == 202
        mock_email.send_notification_email.assert_called_once()
        call_kwargs = mock_email.send_notification_email.call_args.kwargs
        assert call_kwargs["idempotency_key"].startswith(f"pwreset:{test_user.id}:")
        # Account-recovery mail must not carry List-Unsubscribe.
        assert call_kwargs["unsubscribable"] is False

    @pytest.mark.asyncio
    async def test_email_is_sent_after_the_response(
        self, client: AsyncClient, test_user: User
    ):
        """A provider call inside the request would make a registered address
        answer measurably slower than an unknown one."""
        from fastapi import BackgroundTasks

        from src.api.v1.endpoints import auth

        with (
            patch.object(BackgroundTasks, "add_task", autospec=True) as add_task,
            patch("fleetmule_core.integrations.email.get_email_service") as get_service,
        ):
            response = await client.post(FORGOT_URL, json={"email": test_user.email})

        assert response.status_code == 202
        scheduled = [
            c
            for c in add_task.call_args_list
            if c.args[1] is auth._send_password_reset_email
        ]
        assert len(scheduled) == 1
        assert scheduled[0].kwargs["user_id"] == test_user.id
        # The route itself sent nothing: the send is only the scheduled task.
        get_service.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_failure_logs_no_provider_text(
        self, client: AsyncClient, test_user: User
    ):
        """Provider errors quote the recipient; only the type is logged."""
        mock_email = MagicMock()
        mock_email.send_notification_email.side_effect = RuntimeError(
            f"rejected recipient {test_user.email}"
        )

        with (
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
            structlog.testing.capture_logs() as logs,
        ):
            response = await client.post(FORGOT_URL, json={"email": test_user.email})

        assert response.status_code == 202
        failures = [e for e in logs if e["event"] == "password_reset_email_failed"]
        assert len(failures) == 1
        assert failures[0]["error_type"] == "RuntimeError"
        assert test_user.email not in repr(logs)

    @pytest.mark.asyncio
    async def test_unknown_email_is_not_logged(self, client: AsyncClient):
        typed = "someone-unregistered@example.com"
        with structlog.testing.capture_logs() as logs:
            response = await client.post(FORGOT_URL, json={"email": typed})

        assert response.status_code == 202
        no_send = [e for e in logs if e["event"] == "password_reset_requested_no_send"]
        assert len(no_send) == 1
        assert typed not in repr(logs)

    @pytest.mark.asyncio
    async def test_rejects_invalid_email_shape(self, client: AsyncClient):
        response = await client.post(FORGOT_URL, json={"email": "not-an-email"})
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_disabled_by_feature_flag(self, client: AsyncClient, monkeypatch):
        """When APP_PASSWORD_RESET_ENABLED=False the endpoint 404s."""
        import src.settings as settings_module

        real_settings = settings_module.get_settings()
        monkeypatch.setattr(real_settings, "PASSWORD_RESET_ENABLED", False)

        response = await client.post(FORGOT_URL, json={"email": "anyone@example.com"})
        assert response.status_code == 404


class TestResetPassword:
    @staticmethod
    def _mint(user: User) -> str:
        assert user.id is not None
        return security.create_password_reset_token(
            user_id=user.id, hashed_password=user.hashed_password
        )

    @pytest.mark.asyncio
    async def test_valid_token_rotates_password_and_allows_login(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
    ):
        token = self._mint(test_user)
        new_password = "Brand-New-Pass-9"

        response = await client.post(
            RESET_URL, json={"token": token, "new_password": new_password}
        )
        assert response.status_code == 200
        assert "reset" in response.json()["detail"].lower()

        # Old password no longer works
        old = await client.post(
            LOGIN_URL,
            data={"username": test_user.email, "password": "test_password_123"},
        )
        assert old.status_code == 401

        # New password works
        fresh = await client.post(
            LOGIN_URL,
            data={"username": test_user.email, "password": new_password},
        )
        assert fresh.status_code == 200
        assert "access_token" in fresh.json()

    @pytest.mark.asyncio
    async def test_reused_token_is_rejected_after_reset(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
    ):
        """The ``pwh`` fingerprint changes when the hash rotates, so a second
        use of the same token must fail."""
        token = self._mint(test_user)

        first = await client.post(
            RESET_URL, json={"token": token, "new_password": "First-Pass-9x"}
        )
        assert first.status_code == 200

        second = await client.post(
            RESET_URL,
            json={"token": token, "new_password": "Second-Pass-9x"},
        )
        assert second.status_code == 400

    @pytest.mark.asyncio
    async def test_rejects_expired_token(
        self,
        client: AsyncClient,
        test_user: User,
    ):
        """A token past its ``exp`` claim must be rejected."""
        assert test_user.id is not None
        expired = jwt.encode(
            {
                "sub": str(test_user.id),
                "type": "password_reset",
                "pwh": security.password_reset_fingerprint(test_user.hashed_password),
                "exp": datetime.now(UTC) - timedelta(minutes=1),
            },
            security.signing_key(security.TokenPurpose.PASSWORD_RESET),
            algorithm="HS256",
        )

        response = await client.post(
            RESET_URL,
            json={"token": expired, "new_password": "Another-Pass-9x"},
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_rejects_wrong_type_token(
        self,
        client: AsyncClient,
        test_user: User,
    ):
        """A regular access token must not be accepted as a reset token."""
        assert test_user.id is not None
        access = security.create_access_token(subject=test_user.id)

        response = await client.post(
            RESET_URL,
            json={"token": access, "new_password": "Whatever-Pass-9x"},
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_rejects_weak_password(self, client: AsyncClient, test_user: User):
        token = self._mint(test_user)

        response = await client.post(
            RESET_URL, json={"token": token, "new_password": "short"}
        )
        assert response.status_code == 400
        detail = response.json()["detail"].lower()
        assert "password" in detail

    @pytest.mark.asyncio
    async def test_disabled_by_feature_flag(
        self, client: AsyncClient, test_user: User, monkeypatch
    ):
        import src.settings as settings_module

        real_settings = settings_module.get_settings()
        token = self._mint(test_user)
        monkeypatch.setattr(real_settings, "PASSWORD_RESET_ENABLED", False)

        response = await client.post(
            RESET_URL,
            json={"token": token, "new_password": "Whatever-Pass-9x"},
        )
        assert response.status_code == 404
