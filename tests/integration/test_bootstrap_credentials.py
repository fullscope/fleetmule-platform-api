"""The startup bootstrap creates no password anyone can read (ENG-1069).

``ensure_initial_admin`` used to print the super_admin's generated password to
stdout, which reaches CloudWatch; ``seed_dev_data`` creates accounts whose
passwords it prints, and refused only ``ENV=prod``.
"""

from unittest.mock import MagicMock, patch

import pytest
import structlog
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.v1.endpoints.auth import limiter as _auth_limiter
from src.bootstrap.data_seeder import ensure_initial_admin, seed_dev_data
from src.settings import get_settings


@pytest.fixture(autouse=True)
def _reset_auth_rate_limiter():
    _auth_limiter.reset()
    yield
    _auth_limiter.reset()


class TestInitialAdmin:
    @pytest.mark.asyncio
    async def test_prints_and_logs_no_password(
        self, db: AsyncSession, capsys: pytest.CaptureFixture[str]
    ):
        with structlog.testing.capture_logs() as logs:
            await ensure_initial_admin(db, "Bootstrap-Admin@Example.com")

        admin = (
            await db.exec(
                select(User).where(User.email == "bootstrap-admin@example.com")
            )
        ).one()
        assert admin.role == SystemRoleEnum.super_admin
        printed = capsys.readouterr()
        assert printed.out == ""
        assert printed.err == ""
        [created] = [e for e in logs if e["event"] == "initial_admin_created"]
        assert not any("password" in key for key in created)

    @pytest.mark.asyncio
    async def test_its_owner_sets_a_password_through_forgot_password(
        self, client: AsyncClient, db: AsyncSession
    ):
        """The stored hash is unusable, not NULL: NULL is a Google-only account,
        which forgot-password leaves alone."""
        await ensure_initial_admin(db, "bootstrap-reset@example.com")
        admin = (
            await db.exec(
                select(User).where(User.email == "bootstrap-reset@example.com")
            )
        ).one()
        assert admin.hashed_password
        email_service = MagicMock()

        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email_service,
        ):
            response = await client.post(
                "/api/v1/auth/forgot-password",
                json={"email": "bootstrap-reset@example.com"},
            )

        assert response.status_code == 202
        email_service.send_notification_email.assert_called_once()
        assert (
            email_service.send_notification_email.call_args.kwargs["to"]
            == "bootstrap-reset@example.com"
        )


class TestDevSeedGuard:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("env", ["staging", "prod"])
    async def test_refused_outside_dev_and_test(
        self, db: AsyncSession, monkeypatch, env: str
    ):
        monkeypatch.setattr(get_settings(), "ENV", env)
        before = (await db.exec(select(func.count()).select_from(User))).one()

        # Seeding starts here; past the guard it would go on to reach S3.
        async def _seeding_started(_db):
            raise AssertionError(f"seed_dev_data ran in ENV={env}")

        with (
            patch("fleetmule_core.rbac.seed.seed_rbac_v2", _seeding_started),
            structlog.testing.capture_logs() as logs,
        ):
            await seed_dev_data(db)

        after = (await db.exec(select(func.count()).select_from(User))).one()
        assert after == before
        [blocked] = [e for e in logs if e["event"] == "seed_dev_data_blocked"]
        assert env in blocked["reason"]
