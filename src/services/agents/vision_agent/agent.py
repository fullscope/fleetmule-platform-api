from functools import lru_cache

from pydantic_ai import Agent


@lru_cache(maxsize=1)
def _create_vision_agent() -> Agent:
    return Agent("google-gla:gemini-2.5-flash")


class _LazyAgent:
    """Proxy that defers Agent creation until first attribute access."""

    def __getattr__(self, name: str):
        return getattr(_create_vision_agent(), name)


vision_agent: Agent = _LazyAgent()  # type: ignore[assignment]
