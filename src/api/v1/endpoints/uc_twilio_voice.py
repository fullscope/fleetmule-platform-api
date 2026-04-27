"""Twilio Voice SDK — browser client access tokens.

Outbound TwiML for browser-SDK calls is served by the unified voice webhook
at ``/api/v1/unifiedchat/webhooks/calls/voice`` (configured on the platform
TwiML App at startup). This module only mints the access tokens that let
operator browsers register as Devices under ``OPERATOR_IDENTITY``.

The TwiML App SID embedded in each token is resolved from the caller's
inbox (primary for system users, carrier-specific for tenant users) — not
from a global setting — so voice-enabled tenants can each have their own
TwiML App.
"""

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant

from src.api.deps import AsyncSessionDep, CurrentUser
from src.services.unifiedchat_service.inbox_resolver import resolve_inbox_for_user
from src.settings import settings

logger = structlog.get_logger(__name__)
router = APIRouter()


class VoiceTokenRequest(BaseModel):
    carrier_id: int | None = None


class VoiceTokenResponse(BaseModel):
    token: str
    identity: str
    ttl: int


# Shared identity used by every operator browser. Twilio rings all Devices
# registered under the same identity in parallel, so the first connected
# browser to click Answer wins the call — no inbox-member table needed.
OPERATOR_IDENTITY = "fleetmule-operator"


@router.post("/token", response_model=VoiceTokenResponse)
async def mint_voice_token(
    current_user: CurrentUser,
    db: AsyncSessionDep,
    body: VoiceTokenRequest | None = None,
) -> Any:
    """Mint a short-lived Twilio Voice SDK access token for an operator browser.

    Routing:
      - System users (super_admin / admin / manager): always use the
        platform primary inbox; ``carrier_id`` is ignored.
      - Carrier users: must pass ``carrier_id`` — the token uses that
        carrier's TwiML App SID.

    All authenticated users share the ``fleetmule-operator`` identity, so an
    inbound call fans out to every connected browser and the first to
    answer wins.
    """
    account_sid = settings.unifiedchat.twilio.account_sid
    api_key_sid = settings.unifiedchat.twilio.api_key_sid
    api_key_secret = settings.unifiedchat.twilio.api_key_secret.get_secret_value()

    if not (account_sid and api_key_sid and api_key_secret):
        raise HTTPException(
            status_code=503,
            detail=(
                "Twilio Voice SDK is not configured — set "
                "APP_UNIFIEDCHAT__TWILIO__ACCOUNT_SID, "
                "APP_UNIFIEDCHAT__TWILIO__API_KEY_SID, "
                "APP_UNIFIEDCHAT__TWILIO__API_KEY_SECRET"
            ),
        )

    carrier_id = body.carrier_id if body else None
    inbox = await resolve_inbox_for_user(db, current_user, carrier_id=carrier_id)
    if not inbox.twiml_app_sid:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Inbox {inbox.id} has no TwiML App SID — "
                "voice is not provisioned for this inbox yet"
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
        outgoing_application_sid=inbox.twiml_app_sid,
    )
    token.add_grant(voice_grant)

    logger.info(
        "twilio_voice_token_minted",
        user_id=current_user.id,
        identity=identity,
        inbox_id=inbox.id,
        inbox_type=str(inbox.type),
    )

    return VoiceTokenResponse(token=token.to_jwt(), identity=identity, ttl=ttl)
