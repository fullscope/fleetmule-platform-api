"""Unit tests for src/deps/rbac.py — RBAC v2 dependency factories."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

_MODULE = "src.deps.rbac"


def _make_user(user_id: int = 1) -> MagicMock:
    user = MagicMock()
    user.id = user_id
    return user


def _make_request(
    carrier_id: str | None = "42", client_id: str | None = None
) -> MagicMock:
    request = MagicMock()
    params: dict[str, str] = {}
    if carrier_id is not None:
        params["carrier_id"] = carrier_id
    if client_id is not None:
        params["client_id"] = client_id
    request.path_params = params
    return request


class TestRequireSystemPermission:
    """Tests for require_system_permission dependency factory."""

    def test_returns_callable(self):
        """Factory must return a callable."""
        from src.deps.rbac import require_system_permission

        result = require_system_permission("system.carriers.create")

        assert callable(result)

    async def test_allows_when_has_permission(self):
        """No exception raised when has_system_permission returns True."""
        from src.deps.rbac import require_system_permission

        user = _make_user()
        db = AsyncMock()

        with patch(
            f"{_MODULE}.has_system_permission", new_callable=AsyncMock
        ) as mock_perm:
            mock_perm.return_value = True

            check = require_system_permission("system.carriers.create")
            await check(current_user=user, db=db)

            mock_perm.assert_awaited_once()

    async def test_raises_403_when_denied(self):
        """HTTPException 403 raised when has_system_permission returns False."""
        from src.deps.rbac import require_system_permission

        user = _make_user()
        db = AsyncMock()

        with patch(
            f"{_MODULE}.has_system_permission", new_callable=AsyncMock
        ) as mock_perm:
            mock_perm.return_value = False

            check = require_system_permission("system.carriers.create")

            with pytest.raises(HTTPException) as exc_info:
                await check(current_user=user, db=db)

            assert exc_info.value.status_code == 403
            assert exc_info.value.detail == "Permission denied"

    async def test_passes_correct_args_to_service(self):
        """db, user, and permission_key passed correctly to has_system_permission."""
        from src.deps.rbac import require_system_permission

        user = _make_user(user_id=99)
        db = AsyncMock()
        permission_key = "system.users.list"

        with patch(
            f"{_MODULE}.has_system_permission", new_callable=AsyncMock
        ) as mock_perm:
            mock_perm.return_value = True

            check = require_system_permission(permission_key)
            await check(current_user=user, db=db)

            mock_perm.assert_awaited_once_with(db, user, permission_key)


class TestRequireCarrierPermission:
    """Tests for require_carrier_permission dependency factory."""

    def test_returns_callable(self):
        """Factory must return a callable."""
        from src.deps.rbac import require_carrier_permission

        result = require_carrier_permission("drivers.create")

        assert callable(result)

    async def test_allows_when_has_permission(self):
        """No exception raised when carrier exists and has_carrier_permission returns True."""
        from src.deps.rbac import require_carrier_permission

        user = _make_user()
        db = AsyncMock()
        request = _make_request(carrier_id="42")
        fake_carrier = MagicMock()

        with (
            patch(f"{_MODULE}.Client.find", new_callable=AsyncMock) as mock_find,
            patch(
                f"{_MODULE}.has_carrier_permission", new_callable=AsyncMock
            ) as mock_perm,
        ):
            mock_find.return_value = fake_carrier
            mock_perm.return_value = True

            check = require_carrier_permission("drivers.create")
            await check(current_user=user, db=db, request=request)

            mock_perm.assert_awaited_once()

    async def test_raises_403_when_denied(self):
        """HTTPException 403 raised when has_carrier_permission returns False."""
        from src.deps.rbac import require_carrier_permission

        user = _make_user()
        db = AsyncMock()
        request = _make_request(carrier_id="42")
        fake_carrier = MagicMock()

        with (
            patch(f"{_MODULE}.Client.find", new_callable=AsyncMock) as mock_find,
            patch(
                f"{_MODULE}.has_carrier_permission", new_callable=AsyncMock
            ) as mock_perm,
        ):
            mock_find.return_value = fake_carrier
            mock_perm.return_value = False

            check = require_carrier_permission("drivers.create")

            with pytest.raises(HTTPException) as exc_info:
                await check(current_user=user, db=db, request=request)

            assert exc_info.value.status_code == 403
            assert exc_info.value.detail == "Permission denied"

    async def test_raises_404_when_carrier_not_found(self):
        """HTTPException 404 raised when Client.find returns None."""
        from src.deps.rbac import require_carrier_permission

        user = _make_user()
        db = AsyncMock()
        request = _make_request(carrier_id="99")

        with patch(f"{_MODULE}.Client.find", new_callable=AsyncMock) as mock_find:
            mock_find.return_value = None

            check = require_carrier_permission("drivers.create")

            with pytest.raises(HTTPException) as exc_info:
                await check(current_user=user, db=db, request=request)

            assert exc_info.value.status_code == 404
            assert "99" in exc_info.value.detail

    async def test_raises_500_when_no_carrier_id_in_path(self):
        """HTTPException 500 raised when path_params has neither carrier_id nor client_id."""
        from src.deps.rbac import require_carrier_permission

        user = _make_user()
        db = AsyncMock()
        request = MagicMock()
        request.path_params = {}

        check = require_carrier_permission("drivers.create")

        with pytest.raises(HTTPException) as exc_info:
            await check(current_user=user, db=db, request=request)

        assert exc_info.value.status_code == 500

    async def test_raises_400_when_carrier_id_not_int(self):
        """HTTPException 400 raised when carrier_id cannot be parsed as int."""
        from src.deps.rbac import require_carrier_permission

        user = _make_user()
        db = AsyncMock()
        request = _make_request(carrier_id="not-a-number")

        check = require_carrier_permission("drivers.create")

        with pytest.raises(HTTPException) as exc_info:
            await check(current_user=user, db=db, request=request)

        assert exc_info.value.status_code == 400
        assert "Invalid carrier id" in exc_info.value.detail

    async def test_resolves_client_id_fallback(self):
        """Works with client_id path param when carrier_id is absent."""
        from src.deps.rbac import require_carrier_permission

        user = _make_user()
        db = AsyncMock()
        # carrier_id is absent; client_id is present
        request = _make_request(carrier_id=None, client_id="55")
        fake_carrier = MagicMock()

        with (
            patch(f"{_MODULE}.Client.find", new_callable=AsyncMock) as mock_find,
            patch(
                f"{_MODULE}.has_carrier_permission", new_callable=AsyncMock
            ) as mock_perm,
        ):
            mock_find.return_value = fake_carrier
            mock_perm.return_value = True

            check = require_carrier_permission("vehicles.read")
            await check(current_user=user, db=db, request=request)

            # Resolved to int 55
            mock_find.assert_awaited_once_with(db, 55)
            mock_perm.assert_awaited_once()

    async def test_passes_correct_args_to_service(self):
        """db, user, carrier_id, and permission_key are forwarded to has_carrier_permission."""
        from src.deps.rbac import require_carrier_permission

        user = _make_user(user_id=7)
        db = AsyncMock()
        request = _make_request(carrier_id="42")
        fake_carrier = MagicMock()
        permission_key = "drivers.update"

        with (
            patch(f"{_MODULE}.Client.find", new_callable=AsyncMock) as mock_find,
            patch(
                f"{_MODULE}.has_carrier_permission", new_callable=AsyncMock
            ) as mock_perm,
        ):
            mock_find.return_value = fake_carrier
            mock_perm.return_value = True

            check = require_carrier_permission(permission_key)
            await check(current_user=user, db=db, request=request)

            mock_perm.assert_awaited_once_with(db, user, 42, permission_key)
