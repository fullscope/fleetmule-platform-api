from pydantic import Field
from pydantic_settings import BaseSettings


class AgentSettings(BaseSettings):
    # Gemini (pydantic-ai)
    GOOGLE_API_KEY: str = Field("", validation_alias="GOOGLE_API_KEY")
