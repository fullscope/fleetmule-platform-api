"""FMCSA error text is safe to log and return (ENG-993).

QCMobile's key travels in the URL query string, and httpx errors quote the URL.
"""

from unittest.mock import patch

import httpx

from src.api.v1.endpoints import research
from src.api.v1.endpoints.research import _log_fmcsa_failure
from src.utils.fmcsa_errors import SYNC_STEP_FAILED, public_sync_step, redact_webkey

_URL = "https://mobile.fmcsa.dot.gov/qc/services/carriers/1?webKey=SECRET-KEY&x=1"


def test_redact_webkey_keeps_the_rest_of_the_text():
    assert (
        redact_webkey(f"for url '{_URL}'")
        == "for url 'https://mobile.fmcsa.dot.gov/qc/services/carriers/1"
        "?webKey=<redacted>&x=1'"
    )


def test_public_sync_step_replaces_only_an_error():
    assert public_sync_step(None) is None
    assert public_sync_step({"records_found": 2}) == {"records_found": 2}
    assert public_sync_step({"status": "failed", "error": "boom"}) == {
        "status": "failed",
        "error": SYNC_STEP_FAILED,
    }


def test_research_failure_log_carries_the_status_but_not_the_key():
    request = httpx.Request("GET", _URL)
    error = httpx.HTTPStatusError(
        f"Client error '429 Too Many Requests' for url '{_URL}'",
        request=request,
        response=httpx.Response(429, request=request),
    )

    # The module's own logger, not capture_logs(): once the app has configured
    # structlog, loggers are cached on first use and capture_logs() misses them
    # in a full-suite run.
    with patch.object(research, "logger") as logger:
        _log_fmcsa_failure("research_fmcsa_failed", error, dot="1")

    (event,), fields = logger.error.call_args
    assert event == "research_fmcsa_failed"
    assert fields["status_code"] == 429
    assert "SECRET-KEY" not in repr(fields)
