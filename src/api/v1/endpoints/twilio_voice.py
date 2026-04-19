"""Twilio Voice SDK — browser client access tokens and outbound TwiML."""

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant
from twilio.twiml.voice_response import VoiceResponse

from src.api.deps import CurrentUser
from src.settings import settings

logger = structlog.get_logger(__name__)
router = APIRouter()


class VoiceTokenResponse(BaseModel):
    token: str
    identity: str
    ttl: int


# Shared identity used by every operator browser. Twilio rings all Devices
# registered under the same identity in parallel, so the first connected
# browser to click Answer wins the call — no inbox-member table needed.
OPERATOR_IDENTITY = "fleetmule-operator"


@router.post("/voice-token", response_model=VoiceTokenResponse)
async def mint_voice_token(current_user: CurrentUser) -> Any:
    """Mint a short-lived Twilio Voice SDK access token for an operator browser.

    All authenticated users register under the same `fleetmule-operator`
    identity, so an inbound call fans out to every connected browser and the
    first to answer wins.
    """
    account_sid = settings.TWILIO_ACCOUNT_SID
    api_key_sid = settings.TWILIO_API_KEY_SID
    api_key_secret = settings.TWILIO_API_KEY_SECRET
    twiml_app_sid = settings.TWILIO_TWIML_APP_SID

    if not (account_sid and api_key_sid and api_key_secret):
        raise HTTPException(
            status_code=503,
            detail=(
                "Twilio Voice SDK is not configured — "
                "set TWILIO_ACCOUNT_SID, TWILIO_API_KEY_SID, TWILIO_API_KEY_SECRET"
            ),
        )

    identity = OPERATOR_IDENTITY
    ttl = 3600  # 1 hour

    token = AccessToken(
        account_sid,
        api_key_sid,
        api_key_secret,
        identity=identity,
        ttl=ttl,
    )
    voice_grant = VoiceGrant(
        incoming_allow=True,
        outgoing_application_sid=twiml_app_sid or None,
    )
    token.add_grant(voice_grant)

    logger.info("twilio_voice_token_minted", user_id=current_user.id, identity=identity)

    return VoiceTokenResponse(token=token.to_jwt(), identity=identity, ttl=ttl)


@router.post("/voice/outgoing")
async def outgoing_voice(request: Request):
    """TwiML endpoint invoked by Twilio when the browser SDK places an outbound
    call via the TwiML App.

    The browser passes `To` (destination phone number) as a Device.connect()
    parameter; we dial it using the inbox's configured caller ID.
    """
    form = await request.form()
    to_number = str(form.get("To") or "").strip()
    if not to_number:
        vr = VoiceResponse()
        vr.say("Missing destination number.")
        vr.hangup()
        return Response(content=str(vr), media_type="application/xml")

    caller_id = settings.TWILIO_PHONE_NUMBER or None

    vr = VoiceResponse()
    dial = vr.dial(caller_id=caller_id, answer_on_bridge=True)
    dial.number(to_number)
    logger.info("twilio_voice_outgoing", to=to_number, caller_id=caller_id)
    return Response(content=str(vr), media_type="application/xml")
