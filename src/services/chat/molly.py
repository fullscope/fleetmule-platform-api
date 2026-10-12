"""The process's one ``Molly`` for web chat (CS-22).

Built on first use (after ``configure_agents()``) with the web surface, the DB
history store and the web usage sink; reset on shutdown. Per-request state never
lives here: it travels on each turn's ``PlatformDeps``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fleetmule_agents import Molly


@lru_cache(maxsize=1)
def get_molly() -> Molly:
    from fleetmule_agents import Molly
    from fleetmule_core.services.chat import DbHistoryStore, WebChatUsageSink

    from src.services.chat.web_surface import WebSurface

    surface = WebSurface()
    return Molly(
        surface=surface,
        history=DbHistoryStore(),
        usage=WebChatUsageSink(),
        system_prompt_prefix=surface.system_prompt_prefix,
    )


def reset_molly() -> None:
    """Drop the cached instance (shutdown, or a config reload in tests)."""
    get_molly.cache_clear()
