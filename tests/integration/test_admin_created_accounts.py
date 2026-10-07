"""An account made for someone gets a link, never a password (ENG-1026)."""

from __future__ import annotations

import urllib.parse
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import jwt
import pytest
from fleetmule_core.integrations.email.base import BaseEmailService
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

_EMAIL = "fleetmule_core.integrations.email.get_email_service"
_STRONG = "Str0ng-Passw0rd!x"


class TestAccountsMadeForSomeone:
    """ENG-1026: an admin-created account gets a link, never a password."""

    @pytest.mark.asyncio
    async def test_admin_create_emails_a_set_password_link_that_works(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        sent = MagicMock(spec=BaseEmailService)
        with patch(_EMAIL, return_value=sent):
            created = await client.post(
                "/api/v1/admin/users",
                headers={"Authorization": f"Bearer {super_admin_token}"},
                json={
                    "email": "made@example.com",
                    "first_name": "Made",
                    "role": "user",
                },
            )

        assert created.status_code == 200, created.text
        sent.send_set_password_link.assert_called_once()
        kwargs = sent.send_set_password_link.call_args.kwargs
        assert kwargs["to_email"] == "made@example.com"
        assert kwargs["valid_days"] == 7
        url = kwargs["set_password_url"]
        token = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["token"][0]
        claims = jwt.decode(token, options={"verify_signature": False})
        lifetime = datetime.fromtimestamp(claims["exp"], UTC) - datetime.now(UTC)
        assert timedelta(days=6, hours=23) < lifetime <= timedelta(days=7)

        reset = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": _STRONG},
        )
        login = await client.post(
            "/api/v1/auth/login",
            data={"username": "made@example.com", "password": _STRONG},
        )

        assert reset.status_code == 200, reset.text
        assert login.status_code == 200, login.text

    @pytest.mark.asyncio
    async def test_no_password_appears_in_the_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        """Nothing the admin did not choose exists to leak; one they did choose
        is not emailed either."""
        sent = MagicMock(spec=BaseEmailService)
        with patch(_EMAIL, return_value=sent):
            await client.post(
                "/api/v1/admin/users",
                headers={"Authorization": f"Bearer {super_admin_token}"},
                json={
                    "email": "chosen@example.com",
                    "first_name": "Chosen",
                    "role": "user",
                    "password": _STRONG,
                },
            )

        assert _STRONG not in repr(sent.mock_calls)
        assert sent.send_set_password_link.called
