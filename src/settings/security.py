from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings


class SecuritySettings(BaseSettings):
    SECRET_KEY: SecretStr = ""

    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7

    CORS_ORIGINS: str = ""

    ENCRYPTION_KEY: str = Field("", validation_alias="APP_ENCRYPTION_KEY")

    BOT_API_KEY: str = ""

    MCP_PATH: str = "/mcp-9f7b2c4e1a3d"
    MCP_BASE_URL: str = ""  # Public URL for MCP OAuth callbacks

    # @field_validator("SECRET_KEY")
    # @classmethod
    # def check_secret_key_length(cls, v: SecretStr) -> SecretStr:
    #     if len(v.get_secret_value()) < 32:
    #         raise ValueError("SECRET_KEY must be at least 32 characters")
    #     return v
