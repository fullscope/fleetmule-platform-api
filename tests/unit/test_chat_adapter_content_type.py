"""PAI-C5 row 6: pydantic-ai 2.44 makes UI adapters demand a JSON Content-Type.

The check lives in ``UIAdapter.from_request`` / ``dispatch_request``, which read
the Starlette request. The web chat route does not use them: it validates its
own body model and builds ``VercelAIAdapter(agent=..., run_input=...)`` directly
from a ``SubmitMessage`` it composed, so there is no request header for the
adapter to reject and the browser's content type is irrelevant to it.

This test fails if the route moves to ``from_request`` / ``dispatch_request``.
At that point the web client must be checked to send ``application/json`` (the
route's own body model already requires it) or ``allowed_content_types`` set.
"""

from __future__ import annotations

import re
from pathlib import Path

_CHAT_ROUTE = Path(__file__).resolve().parents[2] / "src" / "routes" / "chat.py"


def test_chat_route_does_not_hand_the_request_to_the_adapter() -> None:
    source = _CHAT_ROUTE.read_text(encoding="utf-8")

    assert "from_request" not in source
    assert "dispatch_request" not in source
