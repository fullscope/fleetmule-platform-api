from functools import lru_cache

from pydantic_ai import Agent


@lru_cache(maxsize=1)
def _create_audio_agent() -> Agent:
    return Agent(
        "google-gla:gemini-2.5-flash",
        system_prompt="You are an expert audio transcriber. Your task is to transcribe voice messages exactly as spoken.",
    )


class _LazyAgent:
    """Proxy that defers Agent creation until first attribute access."""

    def __getattr__(self, name: str):
        return getattr(_create_audio_agent(), name)


audio_agent: Agent = _LazyAgent()  # type: ignore[assignment]
