"""HTTP Basic auth resolution for downloading Twilio call recordings.

Recordings live on the Twilio account that placed/received the call, so a
custom inbox's recording must be fetched with the carrier's credentials —
fetching with the platform's API key against a sub-account's media URL
returns 401. Both the operator-facing playback endpoint and the background
transcription worker need the same per-inbox lookup, so it lives here in a
neutral module rather than inside either caller.

Which URL those credentials are sent to needs the same care as which
credentials are sent. The URL is read off the call message's
``content_attributes``, which are the provider's word only on a message that
came from the provider: the send route refuses these keys now, but a message
sent before it did may carry whatever its sender wrote. Only Twilio's own media
hosts may receive the credentials: ``is_twilio_media_url``.
"""

from urllib.parse import urlsplit

from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.unifiedchat_service.inbox_channels import get_phone_credentials
from src.settings import settings


def is_twilio_media_url(url: str) -> bool:
    """Is *url* Twilio's own, over HTTPS — somewhere these credentials may go?

    ``api.twilio.com``, or a regional edge such as ``api.dublin.ie1.twilio.com``.
    """
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (
        host == "twilio.com" or host.endswith(".twilio.com")
    )


async def resolve_recording_auth(
    db: AsyncSession, message: UcMessage
) -> tuple[str, str]:
    """Return ``(sid, secret)`` for HTTP Basic auth against Twilio's media URL.

    Falls back to platform settings creds for messages whose inbox is the
    primary one (or whose inbox can't be resolved, which only happens for
    legacy data).

    Prefers API Key auth (SID + Secret) when configured because the REST
    media endpoint accepts either, and API keys are revocable per
    integration without rotating the account auth token.
    """
    inbox = await UcInbox.find(db, message.inbox_id) if message.inbox_id else None
    if inbox is not None and inbox.type != UcInboxType.primary:
        creds = get_phone_credentials(inbox)
        if creds["twilio_api_key_sid"] and creds["twilio_api_key_secret"]:
            return creds["twilio_api_key_sid"], creds["twilio_api_key_secret"]
        if creds["twilio_account_sid"] and creds["twilio_auth_token"]:
            return creds["twilio_account_sid"], creds["twilio_auth_token"]

    twilio = settings.unifiedchat.twilio
    secret = twilio.api_key_secret
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    return twilio.api_key_sid, secret
