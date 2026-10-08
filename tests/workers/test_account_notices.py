"""The email telling an account's owner a Telegram account was linked (ENG-1031)."""

from __future__ import annotations

import inspect
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.workers.celery_app import app
from src.workers.tasks import account_notices
from src.workers.tasks.account_notices import TASK_NAME, _send

MODULE = "src.workers.tasks.account_notices"
LINKED_AT = datetime(2026, 10, 7, 14, 5, 9, 123456, tzinfo=UTC)


def _user(**overrides) -> SimpleNamespace:
    fields = {
        "id": 7,
        "email": "owner@example.com",
        "first_name": "Dana",
        "is_service": False,
        "telegram_username": "fleet_owner",
        "telegram_linked_at": LINKED_AT,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


async def _run(user, linked_at: str = LINKED_AT.isoformat()):
    @asynccontextmanager
    async def _db():
        yield MagicMock()

    email = MagicMock()
    with (
        patch(f"{MODULE}.get_async_db", _db),
        patch(
            "fleetmule_core.models.user.User.find",
            new_callable=AsyncMock,
            return_value=user,
        ) as find,
        patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email,
        ),
    ):
        result = await _send(7, linked_at)
    # The account the notice was queued for, not one the double happened to give.
    assert find.await_args.args[1] == 7
    return result, email.send_notification_email


@pytest.mark.asyncio
async def test_the_owner_is_told_who_linked_and_how_to_undo_it():
    result, send = await _run(_user())

    assert result == {"status": "sent"}
    send.assert_called_once()
    kwargs = send.call_args.kwargs
    assert kwargs["to"] == "owner@example.com"
    assert kwargs["idempotency_key"] == f"tglink:7:{LINKED_AT.isoformat()}"
    assert "@fleet_owner" in kwargs["html"]
    assert "October 7, 2026 at 14:05 UTC" in kwargs["html"]
    assert "/settings/integrations" in kwargs["html"]


@pytest.mark.asyncio
async def test_the_notice_carries_no_unsubscribe_headers():
    """An owner who opted out of notifications must still get a security notice."""
    _, send = await _run(_user())

    assert send.call_args.kwargs["unsubscribable"] is False


def test_the_pinned_mailer_accepts_the_opt_out():
    """The keyword reaches the real method: a mock would take any argument."""
    from fleetmule_core.integrations.email.base import BaseEmailService

    assert (
        "unsubscribable"
        in inspect.signature(BaseEmailService.send_notification_email).parameters
    )


@pytest.mark.asyncio
async def test_a_naive_stored_instant_is_the_same_link():
    """SQLite and some drivers read the column back without its offset."""
    result, send = await _run(_user(telegram_linked_at=LINKED_AT.replace(tzinfo=None)))

    assert result == {"status": "sent"}
    send.assert_called_once()


@pytest.mark.asyncio
async def test_an_account_without_a_username_is_described_as_such():
    _, send = await _run(_user(telegram_username=None))

    assert "A Telegram account with no username" in send.call_args.kwargs["html"]


@pytest.mark.asyncio
async def test_the_username_is_escaped():
    _, send = await _run(_user(telegram_username="<b>x</b>"))

    html = send.call_args.kwargs["html"]
    assert "<b>x</b>" not in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [None, datetime(2026, 10, 7, 15, 0, tzinfo=UTC)],
    ids=["disconnected", "relinked"],
)
async def test_a_link_that_has_changed_since_sends_nothing(stored):
    result, send = await _run(_user(telegram_linked_at=stored))

    assert result == {"status": "superseded"}
    send.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user",
    [None, _user(is_service=True), _user(email="")],
    ids=["missing", "service_account", "no_address"],
)
async def test_nobody_to_tell_sends_nothing(user):
    result, send = await _run(user)

    assert result == {"status": "no_recipient"}
    send.assert_not_called()


def test_the_worker_registers_the_task_core_queues():
    assert "src.workers.tasks.account_notices" in app.conf.include
    assert account_notices.send_telegram_linked_notice.name == TASK_NAME


def test_the_name_agrees_with_fleetmule_core():
    from fleetmule_core.workers import dispatch

    core_name = getattr(dispatch, "TELEGRAM_LINKED_NOTICE_TASK_NAME", None)
    if core_name is None:
        pytest.skip("the installed fleetmule-core predates ENG-1031")
    assert core_name == TASK_NAME
