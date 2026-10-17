"""No outbound request writes a credential into the application log (ENG-1076).

httpx logs every request's full URL at INFO, and three of ours carry a secret
in it: the Telegram Bot API (token in the path), Google's revoke endpoint
(refresh token in the query, before the fix) and FMCSA QCMobile (``webKey``).
In production that line went to CloudWatch, because the transport loggers
were quieted only when ``DEBUG`` was on.
"""

from __future__ import annotations

import json
import logging
from urllib.parse import parse_qs

import httpx
import pytest
import structlog

from src.services import connector_token_service
from src.settings import settings
from src.utils import logging as app_logging
from src.utils.logging import redact_credentials, setup_global_logging

_BOT_SECRET = "AAH-fake_SECRET-token"
_REFRESH_SECRET = "1%2F%2FFAKE-refresh"
_WEBKEY_SECRET = "FAKEWEBKEY0123"
_SECRETS = (_BOT_SECRET, _REFRESH_SECRET, "FAKE-refresh", _WEBKEY_SECRET)

_URLS = (
    f"https://api.telegram.org/bot1234567:{_BOT_SECRET}/sendMessage",
    f"https://oauth2.googleapis.com/revoke?token={_REFRESH_SECRET}",
    f"https://mobile.fmcsa.dot.gov/qc/services/carriers/1?webKey={_WEBKEY_SECRET}",
)
_LIBRARIES = ("httpx", "httpcore", "httpx2", "httpcore2")


@pytest.fixture
def configure_logging(monkeypatch, capsys):
    """Run ``setup_global_logging`` for real, then put the test's logging back."""
    root = logging.getLogger()
    saved_root = (root.handlers[:], root.level)
    saved_levels = {name: logging.getLogger(name).level for name in _LIBRARIES}
    src_level = logging.getLogger("src").level
    saved_structlog = structlog.get_config()
    monkeypatch.setattr(settings, "LOG_FILE_ENABLED", False)

    def configure(*, debug: bool):
        monkeypatch.setattr(settings, "DEBUG", debug)
        capsys.readouterr()
        setup_global_logging()
        return lambda: capsys.readouterr().out

    yield configure

    root.handlers[:] = saved_root[0]
    root.setLevel(saved_root[1])
    for name, level in saved_levels.items():
        logging.getLogger(name).setLevel(level)
    logging.getLogger("src").setLevel(src_level)
    structlog.configure(**saved_structlog)


@pytest.mark.parametrize("debug", [False, True])
def test_the_url_logging_libraries_are_held_at_warning(configure_logging, debug):
    configure_logging(debug=debug)

    levels = {name: logging.getLogger(name).getEffectiveLevel() for name in _LIBRARIES}

    assert levels == dict.fromkeys(_LIBRARIES, logging.WARNING)
    assert set(_LIBRARIES) == set(app_logging._URL_LOGGING_LIBRARIES)


# httpx2 arrives only through fleetmule-agents' dependencies; if that chain
# drops it, its own case skips by name rather than the module failing collection.
@pytest.mark.parametrize("transport_module", ["httpx", "httpx2"])
async def test_an_outbound_request_logs_no_credential(
    configure_logging, transport_module
):
    module = pytest.importorskip(transport_module)
    output = configure_logging(debug=False)
    # The capture is live, and a line the app writes is redacted too.
    logging.getLogger("src.probe").warning("probe %s", _URLS[0])

    transport = module.MockTransport(lambda request: module.Response(200))
    async with module.AsyncClient(transport=transport) as client:
        for url in _URLS:
            await client.get(url)

    out = output()
    assert "probe https://api.telegram.org/bot<redacted>/sendMessage" in out
    assert [secret for secret in _SECRETS if secret in out] == []


def test_a_traceback_is_redacted_and_the_line_stays_json(configure_logging):
    output = configure_logging(debug=False)
    request = httpx.Request("GET", _URLS[2])
    error = httpx.HTTPStatusError(
        f"Client error '403 Forbidden' for url '{request.url}'",
        request=request,
        response=httpx.Response(403, request=request),
    )

    try:
        raise error
    except httpx.HTTPStatusError:
        structlog.get_logger("src.probe").exception("fmcsa_failed", url=_URLS[1])

    [line] = [line for line in output().splitlines() if "fmcsa_failed" in line]
    record = json.loads(line)
    assert record["url"] == "https://oauth2.googleapis.com/revoke?token=<redacted>"
    assert "webKey=<redacted>" in json.dumps(record)
    assert [secret for secret in _SECRETS if secret in line] == []


class TestRedactCredentials:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("/bot123:AA-b_c/getMe", "/bot<redacted>/getMe"),
            ("?webKey=abc&size=2", "?webKey=<redacted>&size=2"),
            ("?WEBKEY=abc", "?WEBKEY=<redacted>"),
            ("?a=1&access_token=abc#x", "?a=1&access_token=<redacted>#x"),
            (
                "?X-Amz-Signature=ab12&X-Amz-Date=1",
                "?X-Amz-Signature=<redacted>&X-Amz-Date=1",
            ),
            ('"url": "https://x/?key=abc"', '"url": "https://x/?key=<redacted>"'),
        ],
    )
    def test_redacts(self, text, expected):
        assert redact_credentials(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "?size=10&search=Ana&keyword=fuel&monkey=1&tokens=3",
            "robot123:abc and bot status",
            "key=value in prose is not a query",
            "/api/v1/carriers/6/documents/?entity_type=driver",
        ],
    )
    def test_leaves_alone(self, text):
        assert redact_credentials(text) == text


async def test_revoke_sends_the_refresh_token_in_the_body(monkeypatch):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        connector_token_service.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    assert await connector_token_service.revoke_refresh_token("1//FAKE") is True

    [request] = seen
    assert request.url.query == b""
    assert str(request.url) == connector_token_service.GOOGLE_REVOKE_URL
    assert parse_qs(request.content.decode()) == {"token": ["1//FAKE"]}
