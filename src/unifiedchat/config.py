from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class UnifiedChatSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="APP_",
        extra="ignore",
    )

    # General
    url_prefix: str = "/unifiedchat"
    base_url: str = "http://localhost:8000"

    # Telegram
    telegram_bot_token: str = Field(default="", validation_alias="TELEGRAM_BOT_TOKEN")

    # AgentMail — UC-specific overrides (UC_AGENTMAIL_*).
    # When blank the webhook handler / client fall back to the main app
    # settings (APP_AGENTMAIL__*) via get_settings().
    agentmail_api_key: str = Field(
        default="", validation_alias="APP_AGENTMAIL__API_KEY"
    )
    agentmail_webhook_secret: str = ""

    # Twilio
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_api_key_sid: str = ""
    twilio_api_key_secret: str = ""
    twilio_twiml_app_sid: str = ""


settings = UnifiedChatSettings()
