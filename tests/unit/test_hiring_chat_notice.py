"""SEC-06: the platform-wide hiring Telegram chat never receives applicant PII."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.v1.endpoints import public

_PII = {
    "first": "Jonathan",
    "last": "Quillfeather",
    "phone": "+15557654321",
    "email": "jonathan.quillfeather@example.com",
}


def _driver() -> MagicMock:
    driver = MagicMock()
    driver.id = 321
    driver.client_id = 7
    driver.first_name = _PII["first"]
    driver.last_name = _PII["last"]
    driver.phone = _PII["phone"]
    driver.email = _PII["email"]
    driver.client = MagicMock()
    driver.client.name = "Acme Freight"
    return driver


def _settings(token: str = "123:abc", chat: str = "-1001") -> MagicMock:
    s = MagicMock()
    s.TELEGRAM_BOT_TOKEN.get_secret_value.return_value = token
    s.TELEGRAM_HIRING_CHAT_ID = chat
    s.FRONTEND_BASE_URL = "https://app.example.com/"
    return s


def _http_client(post: AsyncMock) -> MagicMock:
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=MagicMock(post=post))
    cm.__aexit__ = AsyncMock(return_value=False)
    return MagicMock(return_value=cm)


class TestBuildHiringChatNotice:
    def test_contains_carrier_and_candidate_id_and_link(self):
        text = public.build_hiring_chat_notice(
            carrier_name="Acme Freight",
            client_id=7,
            candidate_id=321,
            frontend_base_url="https://app.example.com/",
        )
        assert "Acme Freight" in text
        assert "321" in text
        assert "https://app.example.com/carriers/7/hiring/candidates/321" in text

    def test_contains_no_applicant_fields(self):
        text = public.build_hiring_chat_notice(
            carrier_name="Acme Freight",
            client_id=7,
            candidate_id=321,
            frontend_base_url="https://app.example.com",
        )
        for label in ("Driver:", "Phone:", "Email:", "N/A", "@"):
            assert label not in text


class TestPostHiringChatNotice:
    async def test_sent_message_has_no_pii(self):
        post = AsyncMock()
        with (
            patch("src.settings.settings.get_settings", return_value=_settings()),
            patch.object(public.httpx, "AsyncClient", _http_client(post)),
        ):
            await public._post_hiring_chat_notice(AsyncMock(), _driver())

        post.assert_awaited_once()
        sent = json.dumps(post.await_args.kwargs["json"])
        assert post.await_args.kwargs["json"]["chat_id"] == "-1001"
        for value in _PII.values():
            assert value not in sent
        assert "Acme Freight" in sent
        assert "321" in sent

    @pytest.mark.parametrize("token,chat", [("", "-1001"), ("123:abc", "")])
    async def test_nothing_is_sent_when_unconfigured(self, token: str, chat: str):
        post = AsyncMock()
        with (
            patch(
                "src.settings.settings.get_settings",
                return_value=_settings(token, chat),
            ),
            patch.object(public.httpx, "AsyncClient", _http_client(post)),
        ):
            await public._post_hiring_chat_notice(AsyncMock(), _driver())
        post.assert_not_awaited()

    async def test_provider_failure_never_raises(self):
        post = AsyncMock(side_effect=RuntimeError("telegram down"))
        with (
            patch("src.settings.settings.get_settings", return_value=_settings()),
            patch.object(public.httpx, "AsyncClient", _http_client(post)),
        ):
            await public._post_hiring_chat_notice(AsyncMock(), _driver())
