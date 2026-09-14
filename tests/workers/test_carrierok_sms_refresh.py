"""CarrierOK SMS refresh worker — 402/404/disabled/lock-release paths."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.carrierok import CarrierOkError
from fleetmule_core.integrations.carrierok.models import (
    CarrierOkProfileFetch,
    CarrierOkSmsSnapshot,
)

from src.workers.tasks.carrierok_sms_refresh import _refresh

MODULE = "src.workers.tasks.carrierok_sms_refresh"


@asynccontextmanager
async def _fake_db():
    yield MagicMock()


@pytest.mark.asyncio
async def test_refresh_skips_empty_dot() -> None:
    with patch(f"{MODULE}.fetch_profile", new_callable=AsyncMock) as fetch:
        result = await _refresh("  ")
    assert result == {"ok": False, "reason": "empty_dot"}
    fetch.assert_not_called()


@pytest.mark.asyncio
async def test_refresh_skips_when_disabled() -> None:
    with (
        patch(f"{MODULE}.is_carrierok_enabled", return_value=False),
        patch(f"{MODULE}.fetch_profile", new_callable=AsyncMock) as fetch,
    ):
        result = await _refresh("3452424")
    assert result["reason"] == "disabled"
    fetch.assert_not_called()


@pytest.mark.asyncio
async def test_refresh_skips_when_snapshot_fresh() -> None:
    with (
        patch(f"{MODULE}.get_async_db", _fake_db),
        patch(f"{MODULE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{MODULE}.get_snapshot_record",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(f"{MODULE}.snapshot_is_fresh", return_value=True),
        patch(f"{MODULE}.fetch_profile", new_callable=AsyncMock) as fetch,
    ):
        result = await _refresh("3452424")
    assert result["skipped"] is True
    fetch.assert_not_called()


@pytest.mark.asyncio
async def test_refresh_404_stores_negative() -> None:
    with (
        patch(f"{MODULE}.get_async_db", _fake_db),
        patch(f"{MODULE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{MODULE}.get_snapshot_record", new_callable=AsyncMock, return_value=None
        ),
        patch(f"{MODULE}.snapshot_is_fresh", return_value=False),
        patch(f"{MODULE}.mark_fetch_started", new_callable=AsyncMock),
        patch(f"{MODULE}.fetch_profile", new_callable=AsyncMock, return_value=None),
        patch(f"{MODULE}.store_negative_result", new_callable=AsyncMock) as negative,
    ):
        result = await _refresh("3452424")
    assert result == {"ok": False, "dot": "3452424", "reason": "not_found"}
    negative.assert_awaited_once()


@pytest.mark.asyncio
async def test_refresh_402_stores_negative() -> None:
    err = CarrierOkError("billing", status_code=402, reason="billing")
    with (
        patch(f"{MODULE}.get_async_db", _fake_db),
        patch(f"{MODULE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{MODULE}.get_snapshot_record", new_callable=AsyncMock, return_value=None
        ),
        patch(f"{MODULE}.snapshot_is_fresh", return_value=False),
        patch(f"{MODULE}.mark_fetch_started", new_callable=AsyncMock),
        patch(f"{MODULE}.fetch_profile", new_callable=AsyncMock, side_effect=err),
        patch(f"{MODULE}.store_negative_result", new_callable=AsyncMock) as negative,
        patch(f"{MODULE}.clear_fetch_started", new_callable=AsyncMock) as clear,
    ):
        result = await _refresh("3452424")
    assert result["reason"] == "billing"
    negative.assert_awaited_once()
    clear.assert_not_called()


@pytest.mark.asyncio
async def test_refresh_other_error_releases_lock() -> None:
    err = CarrierOkError("boom", status_code=500, reason="server")
    with (
        patch(f"{MODULE}.get_async_db", _fake_db),
        patch(f"{MODULE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{MODULE}.get_snapshot_record", new_callable=AsyncMock, return_value=None
        ),
        patch(f"{MODULE}.snapshot_is_fresh", return_value=False),
        patch(f"{MODULE}.mark_fetch_started", new_callable=AsyncMock),
        patch(f"{MODULE}.fetch_profile", new_callable=AsyncMock, side_effect=err),
        patch(f"{MODULE}.clear_fetch_started", new_callable=AsyncMock) as clear,
        pytest.raises(CarrierOkError),
    ):
        await _refresh("3452424")
    clear.assert_awaited_once()


@pytest.mark.asyncio
async def test_refresh_stores_snapshot() -> None:
    snap = CarrierOkSmsSnapshot(dot="3452424", snapshot_date="2026-08-31")
    fetched = CarrierOkProfileFetch(snapshot=snap, raw_item={"dot_number": "3452424"})
    with (
        patch(f"{MODULE}.get_async_db", _fake_db),
        patch(f"{MODULE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{MODULE}.get_snapshot_record", new_callable=AsyncMock, return_value=None
        ),
        patch(f"{MODULE}.snapshot_is_fresh", return_value=False),
        patch(f"{MODULE}.mark_fetch_started", new_callable=AsyncMock),
        patch(f"{MODULE}.fetch_profile", new_callable=AsyncMock, return_value=fetched),
        patch(f"{MODULE}.store_snapshot", new_callable=AsyncMock) as store,
    ):
        result = await _refresh("3452424")
    assert result["ok"] is True
    assert result["snapshot_date"] == "2026-08-31"
    store.assert_awaited_once()
