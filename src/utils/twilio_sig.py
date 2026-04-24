"""Shared Twilio webhook signature verification."""

from twilio.request_validator import RequestValidator

from src.settings.settings import get_settings


def validate_twilio_signature(
    url: str, form: dict[str, str], signature: str | None
) -> bool:
    """Verify Twilio webhook signature using the Auth Token.

    Returns True when signature is valid or when validation is disabled
    (no auth token configured -- development mode).
    """
    token = get_settings().unifiedchat.twilio.auth_token.get_secret_value()
    if not token:
        return True
    if not signature:
        return False
    validator = RequestValidator(token)
    return validator.validate(url, form, signature)
