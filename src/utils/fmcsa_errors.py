"""Error text from the FMCSA integrations, made safe to log or return.

QCMobile takes its key as a URL query parameter and an httpx error quotes the
URL, so ``str(exc)`` from ``FMCSAService`` carried the key into Logfire. The
pinned fleetmule-core raises that text unredacted; the release after
``fix(fmcsa): keep the QCMobile webKey out of error text`` redacts it at the
source, after which ``redact_webkey`` here only guards text built elsewhere.
"""

import re
from typing import Any

_WEBKEY_IN_TEXT = re.compile(r"(webKey=)[^&\s'\"]*")

#: What a sync step reports when it failed. The cause is logged where it
#: happened; the response goes to people and to Molly, and exception text
#: carries SQL, bound parameters and provider URLs.
SYNC_STEP_FAILED = "This step failed and was logged. Try the sync again later."


def redact_webkey(text: str) -> str:
    """``text`` with any QCMobile ``webKey`` value replaced."""
    return _WEBKEY_IN_TEXT.sub(r"\1<redacted>", text)


def public_sync_step(step: dict[str, Any] | None) -> dict[str, Any] | None:
    """A sync step's result with any error text replaced by :data:`SYNC_STEP_FAILED`."""
    if not step or step.get("error") is None:
        return step
    return {**step, "error": SYNC_STEP_FAILED}
