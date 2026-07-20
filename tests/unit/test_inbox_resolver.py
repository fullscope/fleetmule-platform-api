"""Unit tests for src/services/unifiedchat_service/inbox_resolver.py.

Covers the bootstrap helpers (``load_primary_inbox`` /
``upsert_primary_inbox``) used by ``uc_initialize`` at app startup.
All DB I/O is mocked via AsyncMock so these tests run without a real database.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

from src.services.unifiedchat_service.inbox_resolver import (
    load_primary_inbox,
    resolve_transport_inbox,
    upsert_primary_inbox,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
# TestResolveTransportInbox
# ---------------------------------------------------------------------------


def _make_custom_email_inbox(
    *, use_system_default: bool | None = None, with_smtp: bool = False
) -> UcInbox:
    """Build a custom carrier inbox with optional email SMTP config + flag."""
    email_cfg: dict = {}
    if with_smtp:
        # gmail preset supplies smtp host/port; username + encrypted password
        # are the remaining fields has_smtp_config() requires.
        email_cfg = {
            "server_type": "gmail",
            "username": "carrier@gmail.com",
            "smtp_password_encrypted": "ciphertext",
        }
    attrs: dict = {"channels": {"email": email_cfg}}
    if use_system_default is not None:
        attrs["channel_defaults"] = {
            "email": {"use_system_default": use_system_default}
        }
    return UcInbox(
        id=7,
        name="Carrier Inbox",
        type=UcInboxType.custom,
        carrier_id=42,
        email="carrier@gmail.com",
        additional_attributes=attrs,
    )


class TestResolveTransportInbox:
    """resolve_transport_inbox() picks the inbox whose creds drive transport."""

    async def test_primary_inbox_returns_itself(self):
        """The platform primary inbox is always its own transport."""
        primary = _make_primary_inbox()
        db = _mock_db_clean()

        result = await resolve_transport_inbox(db, primary, "email")

        assert result is primary

    async def test_own_smtp_wins_over_use_system_default(self):
        """A configured-SMTP inbox sends through itself even when the flag is True."""
        inbox = _make_custom_email_inbox(use_system_default=True, with_smtp=True)
        db = _mock_db_clean()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=_make_primary_inbox()),
        ) as load_primary:
            result = await resolve_transport_inbox(db, inbox, "email")

        assert result is inbox
        load_primary.assert_not_awaited()

    async def test_falls_back_to_primary_without_own_smtp(self):
        """No own SMTP + use_system_default=True routes through the primary inbox."""
        inbox = _make_custom_email_inbox(use_system_default=True, with_smtp=False)
        primary = _make_primary_inbox()
        db = _mock_db_clean()

        with patch(
            "src.services.unifiedchat_service.inbox_resolver.load_primary_inbox",
            new=AsyncMock(return_value=primary),
        ):
            result = await resolve_transport_inbox(db, inbox, "email")

        assert result is primary

    async def test_absent_flag_returns_own_inbox(self):
        """An absent flag keeps transport on the carrier's own inbox."""
        inbox = _make_custom_email_inbox(use_system_default=None, with_smtp=False)
        db = _mock_db_clean()

        result = await resolve_transport_inbox(db, inbox, "email")

        assert result is inbox
