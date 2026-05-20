"""Unit tests for src/services/unifiedchat_service/inbox_resolver.py.

Security-critical module: routes users to the correct inbox based on their
system role.  All DB I/O is mocked via AsyncMock so these tests run without
a real database.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole

from src.services.unifiedchat_service.inbox_resolver import (
    _resolve_carrier_inbox,
    load_primary_inbox,
    resolve_inbox_for_user,
    upsert_primary_inbox,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_user(role: SystemRoleEnum, user_id: int = 1) -> MagicMock:
    """Build a minimal User mock with the given system role."""
    user = MagicMock(spec=User)
    user.role = role
    user.id = user_id
    return user


def _make_primary_inbox(**kwargs) -> UcInbox:
    """Build a UcInbox instance with type=primary and no carrier."""
    defaults = {
        "id": 1,
        "name": "Fleetmule Platform",
        "type": UcInboxType.primary,
        "carrier_id": None,
        "phone_number": "+15550001111",
        "twiml_app_sid": "AP123",
        "email": "platform@example.com",
        "agentmail_mailbox_id": "platform@example.com",
    }
    defaults.update(kwargs)
    return UcInbox(**defaults)


def _make_custom_inbox(carrier_id: int = 42, **kwargs) -> UcInbox:
    """Build a UcInbox instance with type=custom for a carrier."""
    defaults = {
        "id": 99,
        "name": "Carrier Inbox",
        "type": UcInboxType.custom,
        "carrier_id": carrier_id,
        "phone_number": "+15559998888",
        "twiml_app_sid": None,
        "email": None,
    }
    defaults.update(kwargs)
    return UcInbox(**defaults)


def _mock_db_with_result(first_return_value) -> AsyncMock:
    """Return an AsyncSession mock whose exec() returns a result with .first()."""
    db = AsyncMock()
    # db.add() is synchronous in SQLAlchemy; override to avoid coroutine warnings
    db.add = MagicMock()
    mock_result = MagicMock()
    mock_result.first.return_value = first_return_value
    db.exec.return_value = mock_result
    return db


def _mock_db_clean() -> AsyncMock:
    """Return an AsyncSession mock with add() as a regular (sync) MagicMock."""
    db = AsyncMock()
    db.add = MagicMock()
    return db


# ---------------------------------------------------------------------------
# TestResolveInboxForUser
# ---------------------------------------------------------------------------


class TestResolveInboxForUser:
    """resolve_inbox_for_user() routes by system role."""

    async def test_super_admin_routes_to_primary_inbox(self):
        """super_admin must receive the primary inbox regardless of carrier_id."""
        user = _mock_user(SystemRoleEnum.super_admin)
        inbox = _make_primary_inbox()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=inbox),
        ):
            result = await resolve_inbox_for_user(db=AsyncMock(), user=user)

        assert result is inbox

    async def test_admin_routes_to_primary_inbox(self):
        """admin must receive the primary inbox regardless of carrier_id."""
        user = _mock_user(SystemRoleEnum.admin)
        inbox = _make_primary_inbox()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=inbox),
        ):
            result = await resolve_inbox_for_user(db=AsyncMock(), user=user)

        assert result is inbox

    async def test_manager_is_treated_as_carrier_tier(self):
        """manager is NOT a system role for inbox routing — managers operate
        on carrier inboxes, not the platform's primary inbox. Calling without
        carrier_id must therefore raise 400 (the carrier-tier guard)."""
        user = _mock_user(SystemRoleEnum.manager)

        with pytest.raises(HTTPException) as exc_info:
            await resolve_inbox_for_user(db=AsyncMock(), user=user, carrier_id=None)

        assert exc_info.value.status_code == 400

    async def test_system_user_ignores_carrier_id_param(self):
        """System users must use the primary inbox even when carrier_id is supplied."""
        user = _mock_user(SystemRoleEnum.admin)
        inbox = _make_primary_inbox()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=inbox),
        ):
            result = await resolve_inbox_for_user(
                db=AsyncMock(), user=user, carrier_id=42
            )

        assert result is inbox

    async def test_regular_user_routes_to_carrier_inbox(self):
        """Regular user (SystemRoleEnum.user) must receive the carrier-scoped inbox."""
        user = _mock_user(SystemRoleEnum.user)
        carrier_inbox = _make_custom_inbox(carrier_id=42)

        # First exec call: UserCarrierRole lookup → returns a role row
        # Second exec call: UcInbox lookup → returns carrier inbox
        db = AsyncMock()
        role_result = MagicMock()
        role_result.first.return_value = MagicMock(spec=UserCarrierRole)
        inbox_result = MagicMock()
        inbox_result.first.return_value = carrier_inbox
        db.exec.side_effect = [role_result, inbox_result]

        result = await resolve_inbox_for_user(db=db, user=user, carrier_id=42)

        assert result is carrier_inbox

    async def test_system_user_raises_503_when_no_primary_inbox(self):
        """503 must be raised when the platform primary inbox is not provisioned."""
        user = _mock_user(SystemRoleEnum.super_admin)

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await resolve_inbox_for_user(db=AsyncMock(), user=user)

        assert exc_info.value.status_code == 503

    async def test_regular_user_raises_400_when_no_carrier_id(self):
        """400 must be raised when a carrier user calls without carrier_id."""
        user = _mock_user(SystemRoleEnum.user)

        with pytest.raises(HTTPException) as exc_info:
            await resolve_inbox_for_user(db=AsyncMock(), user=user, carrier_id=None)

        assert exc_info.value.status_code == 400

    async def test_regular_user_raises_403_when_no_carrier_membership(self):
        """403 must be raised when user has no role in the requested carrier."""
        user = _mock_user(SystemRoleEnum.user)

        # exec call: UserCarrierRole lookup → returns None (no membership)
        db = _mock_db_with_result(None)

        with pytest.raises(HTTPException) as exc_info:
            await resolve_inbox_for_user(db=db, user=user, carrier_id=42)

        assert exc_info.value.status_code == 403

    async def test_regular_user_raises_503_when_no_carrier_inbox(self):
        """503 must be raised when user has a carrier role but no inbox is provisioned."""
        user = _mock_user(SystemRoleEnum.user)

        # First exec: role lookup → found; second exec: inbox lookup → None
        db = AsyncMock()
        role_result = MagicMock()
        role_result.first.return_value = MagicMock(spec=UserCarrierRole)
        inbox_result = MagicMock()
        inbox_result.first.return_value = None
        db.exec.side_effect = [role_result, inbox_result]

        with pytest.raises(HTTPException) as exc_info:
            await resolve_inbox_for_user(db=db, user=user, carrier_id=42)

        assert exc_info.value.status_code == 503


# ---------------------------------------------------------------------------
# TestLoadPrimaryInbox
# ---------------------------------------------------------------------------


class TestLoadPrimaryInbox:
    """load_primary_inbox() returns the primary inbox or None."""

    async def test_returns_inbox_when_it_exists(self):
        """Must return the UcInbox row when one exists."""
        inbox = _make_primary_inbox()
        db = _mock_db_with_result(inbox)

        result = await load_primary_inbox(db)

        assert result is inbox
        db.exec.assert_awaited_once()

    async def test_returns_none_when_no_primary_inbox(self):
        """Must return None when the primary inbox has not been provisioned."""
        db = _mock_db_with_result(None)

        result = await load_primary_inbox(db)

        assert result is None
        db.exec.assert_awaited_once()


# ---------------------------------------------------------------------------
# TestUpsertPrimaryInbox
# ---------------------------------------------------------------------------


class TestUpsertPrimaryInbox:
    """upsert_primary_inbox() creates or updates the platform primary inbox."""

    async def test_creates_new_inbox_when_none_exists(self):
        """Must call db.add() with a new UcInbox when no primary inbox exists."""
        db = _mock_db_clean()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=None),
        ):
            await upsert_primary_inbox(
                db,
                phone_number="+15550001111",
                twiml_app_sid="AP123",
                email="platform@example.com",
            )

        db.add.assert_called_once()
        added = db.add.call_args[0][0]
        assert isinstance(added, UcInbox)
        assert added.type == UcInboxType.primary
        assert added.carrier_id is None
        assert added.phone_number == "+15550001111"
        assert added.twiml_app_sid == "AP123"
        assert added.email == "platform@example.com"

    async def test_create_omits_none_fields_from_new_inbox(self):
        """When creating, None values must not be stored (they are filtered out)."""
        db = _mock_db_clean()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=None),
        ):
            await upsert_primary_inbox(
                db,
                phone_number="+15550001111",
                twiml_app_sid=None,
                email=None,
            )

        added = db.add.call_args[0][0]
        # phone_number is set; twiml_app_sid and email must not appear
        assert added.phone_number == "+15550001111"
        # None-valued keys were excluded from construction
        assert not hasattr(added, "twiml_app_sid") or added.twiml_app_sid is None

    async def test_updates_existing_inbox_with_new_values(self):
        """Must update changed fields and call db.commit() on an existing inbox."""
        existing = _make_primary_inbox(
            phone_number="+10000000000",
            twiml_app_sid="APOLD",
            email="old@example.com",
        )
        db = _mock_db_clean()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=existing),
        ):
            await upsert_primary_inbox(
                db,
                phone_number="+15559999999",
                twiml_app_sid="APNEW",
                email="new@example.com",
            )

        assert existing.phone_number == "+15559999999"
        assert existing.twiml_app_sid == "APNEW"
        assert existing.email == "new@example.com"
        db.commit.assert_awaited_once()

    async def test_preserves_existing_values_when_incoming_is_none(self):
        """None incoming values must NOT overwrite existing populated fields."""
        existing = _make_primary_inbox(
            phone_number="+15550001111",
            twiml_app_sid="APEXISTING",
            email="existing@example.com",
        )
        db = _mock_db_clean()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=existing),
        ):
            await upsert_primary_inbox(
                db,
                phone_number=None,
                twiml_app_sid=None,
                email=None,
            )

        # Fields must be unchanged
        assert existing.phone_number == "+15550001111"
        assert existing.twiml_app_sid == "APEXISTING"
        assert existing.email == "existing@example.com"

    async def test_returns_existing_inbox_unchanged_when_no_diff(self):
        """Must return the existing inbox without committing when nothing changes."""
        existing = _make_primary_inbox(
            name="Fleetmule Platform",
            phone_number="+15550001111",
            twiml_app_sid="AP123",
            email="platform@example.com",
        )
        db = _mock_db_clean()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=existing),
        ):
            result = await upsert_primary_inbox(
                db,
                phone_number="+15550001111",
                twiml_app_sid="AP123",
                email="platform@example.com",
            )

        assert result is existing
        db.commit.assert_not_awaited()
        db.add.assert_not_called()

    async def test_returns_inbox_after_create(self):
        """Must return the newly created UcInbox after creation."""
        db = _mock_db_clean()
        # db.refresh() is a no-op AsyncMock; the inbox is returned via the added object

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=None),
        ):
            # After add+commit+refresh, the function returns the inbox object
            # We can only verify db.add was called and result type
            result = await upsert_primary_inbox(
                db,
                phone_number="+15550001111",
                twiml_app_sid="AP123",
                email="platform@example.com",
            )

        assert isinstance(result, UcInbox)


# ---------------------------------------------------------------------------
# TestResolveCarrierInbox
# ---------------------------------------------------------------------------


class TestResolveCarrierInbox:
    """_resolve_carrier_inbox() enforces tenant membership and inbox existence."""

    async def test_returns_carrier_inbox_when_user_has_role_and_inbox_exists(self):
        """Must return the carrier inbox when the user has a carrier role."""
        user = _mock_user(SystemRoleEnum.user)
        carrier_inbox = _make_custom_inbox(carrier_id=42)

        db = AsyncMock()
        role_result = MagicMock()
        role_result.first.return_value = MagicMock(spec=UserCarrierRole)
        inbox_result = MagicMock()
        inbox_result.first.return_value = carrier_inbox
        db.exec.side_effect = [role_result, inbox_result]

        result = await _resolve_carrier_inbox(db=db, user=user, carrier_id=42)

        assert result is carrier_inbox

    async def test_raises_400_when_carrier_id_is_none(self):
        """400 must be raised immediately when carrier_id is None."""
        user = _mock_user(SystemRoleEnum.user)

        with pytest.raises(HTTPException) as exc_info:
            await _resolve_carrier_inbox(db=AsyncMock(), user=user, carrier_id=None)

        assert exc_info.value.status_code == 400
        assert "carrier_id" in exc_info.value.detail.lower()

    async def test_raises_403_when_user_has_no_role_in_carrier(self):
        """403 must be raised when the user_carrier_roles lookup returns None."""
        user = _mock_user(SystemRoleEnum.user)
        db = _mock_db_with_result(None)

        with pytest.raises(HTTPException) as exc_info:
            await _resolve_carrier_inbox(db=db, user=user, carrier_id=42)

        assert exc_info.value.status_code == 403
        assert "access" in exc_info.value.detail.lower()

    async def test_raises_503_when_no_inbox_provisioned_for_carrier(self):
        """503 must be raised when user has a carrier role but no inbox exists."""
        user = _mock_user(SystemRoleEnum.user)

        db = AsyncMock()
        role_result = MagicMock()
        role_result.first.return_value = MagicMock(spec=UserCarrierRole)
        inbox_result = MagicMock()
        inbox_result.first.return_value = None
        db.exec.side_effect = [role_result, inbox_result]

        with pytest.raises(HTTPException) as exc_info:
            await _resolve_carrier_inbox(db=db, user=user, carrier_id=42)

        assert exc_info.value.status_code == 503
        assert "42" in exc_info.value.detail

    async def test_403_detail_does_not_leak_carrier_info(self):
        """403 detail must not expose internal carrier data to the caller."""
        user = _mock_user(SystemRoleEnum.user)
        db = _mock_db_with_result(None)

        with pytest.raises(HTTPException) as exc_info:
            await _resolve_carrier_inbox(db=db, user=user, carrier_id=99)

        # The 403 message should be generic — only "No access to this carrier"
        assert exc_info.value.status_code == 403
        # Carrier ID must NOT appear in the 403 detail (it would reveal enumerable IDs)
        assert "99" not in exc_info.value.detail

    async def test_db_exec_called_twice_on_success(self):
        """db.exec() must be called exactly twice: role check then inbox lookup."""
        user = _mock_user(SystemRoleEnum.user)
        carrier_inbox = _make_custom_inbox(carrier_id=10)

        db = AsyncMock()
        role_result = MagicMock()
        role_result.first.return_value = MagicMock(spec=UserCarrierRole)
        inbox_result = MagicMock()
        inbox_result.first.return_value = carrier_inbox
        db.exec.side_effect = [role_result, inbox_result]

        await _resolve_carrier_inbox(db=db, user=user, carrier_id=10)

        assert db.exec.await_count == 2

    async def test_db_exec_called_once_on_403(self):
        """db.exec() must be called only once when the role check fails (no inbox query)."""
        user = _mock_user(SystemRoleEnum.user)
        db = _mock_db_with_result(None)

        with pytest.raises(HTTPException):
            await _resolve_carrier_inbox(db=db, user=user, carrier_id=42)

        # Only the role lookup should have executed; inbox query must be skipped
        assert db.exec.await_count == 1
