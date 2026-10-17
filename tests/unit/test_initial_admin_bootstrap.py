"""SEC-02: the bootstrap super_admin's generated password is never emitted."""

from __future__ import annotations

from unittest.mock import patch

from fleetmule_core.models.user import SystemRoleEnum, User
from sqlmodel import select

from src.bootstrap.data_seeder import ensure_initial_admin


class TestEnsureInitialAdmin:
    async def test_password_never_printed_or_logged(self, db, capsys):
        secret = "S3cr3t-Generated-Pw-9f8e7d"
        with (
            patch("src.core.security.generate_password", return_value=secret),
            patch("src.bootstrap.data_seeder.logger") as log,
        ):
            await ensure_initial_admin(db, "bootstrap-admin@example.com")

        captured = capsys.readouterr()
        assert secret not in captured.out
        assert secret not in captured.err
        assert secret not in repr(log.mock_calls)

        user = (
            await db.exec(
                select(User).where(User.email == "bootstrap-admin@example.com")
            )
        ).one()
        assert user.role == SystemRoleEnum.super_admin
        assert user.hashed_password and user.hashed_password != secret

    async def test_is_idempotent_for_existing_admin(self, db, capsys):
        await ensure_initial_admin(db, "bootstrap-admin2@example.com")
        capsys.readouterr()
        await ensure_initial_admin(db, "bootstrap-admin2@example.com")
        rows = (
            await db.exec(
                select(User).where(User.email == "bootstrap-admin2@example.com")
            )
        ).all()
        assert len(rows) == 1
