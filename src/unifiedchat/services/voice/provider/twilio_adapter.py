import structlog
from twilio.rest import Client

from src.unifiedchat.config import settings

logger = structlog.get_logger(__name__)


class TwilioAdapter:
    """Wrapper around the Twilio Voice API."""

    def __init__(self):
        self.client = Client(settings.twilio_account_sid, settings.twilio_auth_token)

    def create_call(
        self,
        from_: str,
        to: str,
        twiml_url: str,
        status_callback: str,
    ):
        call = self.client.calls.create(
            from_=from_,
            to=to,
            url=twiml_url,
            status_callback=status_callback,
            status_callback_event=["initiated", "ringing", "answered", "completed"],
        )
        logger.info("twilio_call_created", call_sid=call.sid, to=to)
        return call

    def generate_access_token(self, identity: str) -> str:
        """Generate a Twilio access token for WebRTC voice client."""
        from twilio.jwt.access_token import AccessToken
        from twilio.jwt.access_token.grants import VoiceGrant

        token = AccessToken(
            settings.twilio_account_sid,
            settings.twilio_api_key_sid,
            settings.twilio_api_key_secret,
            identity=identity,
        )
        grant = VoiceGrant(
            outgoing_application_sid=settings.twilio_twiml_app_sid,
            incoming_allow=True,
        )
        token.add_grant(grant)
        return token.to_jwt()
