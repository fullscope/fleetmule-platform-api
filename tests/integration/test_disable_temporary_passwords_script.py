"""scripts/disable_temporary_passwords.py — switch off emailed temporary
passwords nobody used and send a link instead (ENG-1026)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.integrations.email.base import BaseEmailService
from fleetmule_core.models.user import SystemRoleEnum, User
from sqlmodel.ext.asyncio.session import AsyncSession

from scripts.disable_temporary_passwords import (
    ACTIVITY_TRACKED_SINCE,
    disable_temporary_passwords,
)
from src.core.security import get_password_hash, verify_password

_EMAIL = "fleetmule_core.integrations.email.get_email_service"
_TEMP = "Emailed-Temp-Pass-1!"


async def _user(db: AsyncSession, email: str, **fields) -> User:
    user = User(
        email=email,
        first_name="Pat",
        hashed_password=fields.pop("hashed_password", get_password_hash(_TEMP)),
        role=SystemRoleEnum.user,
        **fields,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


@pytest.mark.asyncio
async def test_only_untouched_password_accounts_are_selected(db: AsyncSession):
    untouched = await _user(db, "untouched@example.com")
    await _user(db, "used@example.com", last_active_at=datetime.now(UTC))
    await _user(db, "google@example.com", google_id="g-1")
    await _user(db, "telegram@example.com", telegram_chat_id="555")
    await _user(db, "totp@example.com", totp_enabled=True)
    await _user(db, "inactive@example.com", is_active=False)
    await _user(db, "molly@agents.fleetmule.internal", is_service=True)
    await _user(db, "nopassword@example.com", hashed_password=None)

    outcome = await disable_temporary_passwords(db, execute=False)

    assert outcome.selected == [untouched.id]


@pytest.mark.asyncio
async def test_accounts_older_than_activity_tracking_are_left_for_review(
    db: AsyncSession,
):
    old = await _user(db, "old@example.com")
    old.created_at = ACTIVITY_TRACKED_SINCE - timedelta(days=1)
    db.add(old)
    await db.commit()
    new = await _user(db, "new@example.com")
    sent = MagicMock(spec=BaseEmailService)

    with patch(_EMAIL, return_value=sent):
        outcome = await disable_temporary_passwords(db, execute=True)

    await db.refresh(old)
    assert outcome.selected == [new.id]
    assert outcome.not_checked == [old.id]
    assert verify_password(_TEMP, old.hashed_password)  # untouched

    with patch(_EMAIL, return_value=sent):
        forced = await disable_temporary_passwords(db, execute=True, user_ids=[old.id])
    assert forced.selected == []  # --user-id cannot widen the filter


@pytest.mark.asyncio
async def test_a_dry_run_changes_and_sends_nothing(db: AsyncSession):
    user = await _user(db, "dry@example.com")
    sent = MagicMock(spec=BaseEmailService)

    with patch(_EMAIL, return_value=sent):
        await disable_temporary_passwords(db, execute=False)

    await db.refresh(user)
    assert verify_password(_TEMP, user.hashed_password)
    assert sent.mock_calls == []


@pytest.mark.asyncio
async def test_execute_switches_the_password_off_and_sends_a_link(db: AsyncSession):
    user = await _user(db, "wet@example.com")
    sent = MagicMock(spec=BaseEmailService)

    with patch(_EMAIL, return_value=sent):
        outcome = await disable_temporary_passwords(db, execute=True)

    await db.refresh(user)
    assert not verify_password(_TEMP, user.hashed_password)
    assert user.hashed_password  # forgot-password still reaches the account
    assert outcome.sent == [user.id]
    kwargs = sent.send_set_password_link.call_args.kwargs
    assert kwargs["to_email"] == "wet@example.com"
    assert "/reset-password?token=" in kwargs["set_password_url"]


@pytest.mark.asyncio
async def test_the_link_sent_works_against_the_new_password(client, db: AsyncSession):
    """Minted from the hash that was committed, or the reset page refuses it."""
    await _user(db, "link@example.com")
    sent = MagicMock(spec=BaseEmailService)
    with patch(_EMAIL, return_value=sent):
        await disable_temporary_passwords(db, execute=True)
    token = sent.send_set_password_link.call_args.kwargs["set_password_url"].split(
        "token=", 1
    )[1]

    reset = await client.post(
        "/api/v1/auth/reset-password",
        json={"token": token, "new_password": "Str0ng-Passw0rd!x"},
    )

    assert reset.status_code == 200, reset.text


@pytest.mark.asyncio
async def test_a_failed_send_is_reported_and_user_id_reruns_it(db: AsyncSession):
    first = await _user(db, "first@example.com")
    second = await _user(db, "second@example.com")
    failing = MagicMock(spec=BaseEmailService)
    failing.send_set_password_link.side_effect = [RuntimeError("provider"), None]

    with patch(_EMAIL, return_value=failing):
        outcome = await disable_temporary_passwords(db, execute=True)

    assert (outcome.send_failed, outcome.sent) == ([first.id], [second.id])

    retry = MagicMock(spec=BaseEmailService)
    with patch(_EMAIL, return_value=retry):
        rerun = await disable_temporary_passwords(db, execute=True, user_ids=[first.id])

    assert rerun.sent == [first.id]
    assert retry.send_set_password_link.call_count == 1
