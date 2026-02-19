from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings


class SecuritySettings(BaseSettings):
    SECRET_KEY: SecretStr = ""

    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7

    CORS_ORIGINS: str = ""
    FRONTEND_BASE_URL: str = "http://localhost:5173"

    # Google OAuth2 Credentials
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""

    # @field_validator("SECRET_KEY")
    # @classmethod
    # def check_secret_key_length(cls, v: SecretStr) -> SecretStr:
    #     if len(v.get_secret_value()) < 32:
    #         raise ValueError("SECRET_KEY must be at least 32 characters")
    #     return v
