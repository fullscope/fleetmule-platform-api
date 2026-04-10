from functools import lru_cache

from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

from src.settings import get_settings


@lru_cache(maxsize=1)
def _create_vision_agent() -> Agent:
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    provider = GoogleProvider(api_key=s.GOOGLE_API_KEY)
    return Agent(GoogleModel("gemini-2.5-flash", provider=provider))


class _LazyAgent:
    """Proxy that defers Agent creation until first attribute access."""

    def __getattr__(self, name: str):
        return getattr(_create_vision_agent(), name)


vision_agent: Agent = _LazyAgent()  # type: ignore[assignment]
