"""Tests for src.db.crud.user.sync_user_with_db."""

import pytest
import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import email_fingerprint
from src.db.crud.user import sync_user_with_db


class TestSyncUserWithDb:
    async def test_unknown_email_returns_none(self, db: AsyncSession):
        """sync_user_with_db returns None for unknown email."""
        result = await sync_user_with_db(
            db,
            {
                "email": "does-not-exist@example.com",
                "sub": "google-id-123",
                "email_verified": True,
            },
        )
        assert result is None

    async def test_unknown_email_is_logged_by_fingerprint_only(self, db: AsyncSession):
        with structlog.testing.capture_logs() as logs:
            await sync_user_with_db(
                db,
                {
                    "email": "stranger@example.com",
                    "sub": "google-id-999",
                    "email_verified": True,
                },
            )

        rejected = [
            e for e in logs if e["event"] == "google_login_rejected_unknown_email"
        ]
        assert len(rejected) == 1
        assert rejected[0]["email_hash"] == email_fingerprint("stranger@example.com")
        assert "stranger@example.com" not in repr(logs)
        assert "google-id-999" not in repr(logs)

    async def test_existing_user_updates_google_fields(
        self, db: AsyncSession, test_user
    ):
        """sync_user_with_db updates google_id and google_picture."""
        result = await sync_user_with_db(
            db,
            {
                "email": test_user.email,
                "sub": "google-sub-456",
                "email_verified": True,
                "picture": "https://lh3.google.com/photo.jpg",
            },
        )
        assert result is not None
        assert result.id == test_user.id
        assert result.google_id == "google-sub-456"
        assert result.google_picture == "https://lh3.google.com/photo.jpg"

    async def test_fills_first_name_when_blank(self, db: AsyncSession, test_user):
        """sync_user_with_db fills first_name from given_name when blank."""
        # Use empty string — the column has a NOT NULL constraint, so None
        # cannot be persisted.  An empty string is still falsy and triggers
        # the auto-fill branch in sync_user_with_db.
        test_user.first_name = ""
        await test_user.save(db)

        result = await sync_user_with_db(
            db,
            {
                "email": test_user.email,
                "sub": "google-sub-789",
                "email_verified": True,
                "given_name": "AutoFilled",
            },
        )
        assert result is not None
        assert result.first_name == "AutoFilled"

    async def test_preserves_existing_first_name(self, db: AsyncSession, test_user):
        """sync_user_with_db does NOT overwrite existing first_name."""
        test_user.first_name = "ExistingName"
        await test_user.save(db)

        result = await sync_user_with_db(
            db,
            {
                "email": test_user.email,
                "sub": "google-sub-101",
                "email_verified": True,
                "given_name": "ShouldBeIgnored",
            },
        )
        assert result is not None
        assert result.first_name == "ExistingName"

    @pytest.mark.parametrize("verified", [None, False, "true", 1])
    async def test_unverified_email_is_refused(
        self, db: AsyncSession, test_user, verified
    ):
        """Only an explicit boolean ``true`` from Google links by email."""
        info = {"email": test_user.email, "sub": "google-sub-unverified"}
        if verified is not None:
            info["email_verified"] = verified

        assert await sync_user_with_db(db, info) is None
        await db.refresh(test_user)
        assert test_user.google_id is None

    async def test_token_without_subject_is_refused(self, db: AsyncSession, test_user):
        """No ``sub`` means nothing to link the account to."""
        result = await sync_user_with_db(
            db, {"email": test_user.email, "email_verified": True}
        )

        assert result is None
        await db.refresh(test_user)
        assert test_user.google_id is None

    async def test_different_google_identity_is_refused(
        self, db: AsyncSession, test_user
    ):
        test_user.google_id = "google-sub-original"
        await test_user.save(db)

        result = await sync_user_with_db(
            db,
            {
                "email": test_user.email,
                "sub": "google-sub-someone-else",
                "email_verified": True,
            },
        )

        assert result is None
        await db.refresh(test_user)
        assert test_user.google_id == "google-sub-original"

    async def test_same_google_identity_signs_in(self, db: AsyncSession, test_user):
        test_user.google_id = "google-sub-original"
        await test_user.save(db)

        result = await sync_user_with_db(
            db,
            {
                "email": test_user.email,
                "sub": "google-sub-original",
                "email_verified": True,
            },
        )

        assert result is not None
        assert result.id == test_user.id
