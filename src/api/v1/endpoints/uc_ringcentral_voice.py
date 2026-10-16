"""RingCentral Web Phone SDK token endpoints.

Mirrors ``uc_twilio_voice.mint_voice_tokens`` but returns the bearer token
and server URL the RC Web Phone SDK needs to register a SIP client.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import User
from pydantic import BaseModel
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    CurrentUser,
    UcCarrierScope,
    get_uc_dispatcher,
    uc_scope_filter,
)
from src.events.types import UcEventType
from src.services.unifiedchat_service.channel_permissions import (
    allowed_channels_for_inboxes,
    get_allowed_channels,
    message_viewable_by,
)
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_PHONE,
    PHONE_PROVIDER_RINGCENTRAL,
    get_phone_provider,
)
from src.services.unifiedchat_service.message_attributes import reread_for_update
from src.services.unifiedchat_service.providers import get_ringcentral_service_for_inbox
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralServiceError,
)

logger = structlog.get_logger(__name__)
router = APIRouter()


class RingCentralTokenEntry(BaseModel):
    inbox_id: int
    inbox_name: str
    carrier_id: int | None
    server_url: str
    access_token: str
    expires_at: float
    from_number: str
    extension: str
    # SIP provisioning payload (the WSS ``sipInfo[0]`` entry) the browser
    # feeds to ``new WebPhone({ sipInfo })``. Empty dict when provisioning
    # failed — the frontend treats a missing domain/authorizationId as
    # "voice not registerable for this inbox".
    sip_info: dict[str, Any] = {}


class RingCentralTokensResponse(BaseModel):
    tokens: list[RingCentralTokenEntry]
    skipped: list[dict[str, Any]] = []


async def _list_rc_inboxes_for_user(
    db: AsyncSessionDep, scope: UcCarrierScope, user: User
) -> list[UcInbox]:
    """RingCentral inboxes in the caller's scope whose phone channel the
    caller's role holds — the rule ``list_voice_inboxes_for_user`` applies
    to Twilio voice."""
    where = uc_scope_filter(UcInbox.carrier_id, scope)
    if where is None:
        return []
    result = await db.exec(select(UcInbox).where(where))
    rows = [
        i for i in result.all() if get_phone_provider(i) == PHONE_PROVIDER_RINGCENTRAL
    ]
    allowed = await allowed_channels_for_inboxes(db, user, rows)
    return [i for i in rows if CHANNEL_PHONE in allowed[i.id]]


@router.post("/tokens", response_model=RingCentralTokensResponse)
async def mint_ringcentral_tokens(
    current_user: CurrentUser,
    scope: UcCarrierScope,
    db: AsyncSessionDep,
) -> Any:
    """Mint RingCentral Web Phone SDK credentials for each accessible inbox.

    The browser uses ``access_token`` + ``server_url`` to register one
    SIP client per inbox (analogous to one Twilio Device per inbox). Only
    inboxes whose phone provider is ``ringcentral`` and whose phone channel
    the caller's role holds are returned.
    """
    inboxes = await _list_rc_inboxes_for_user(db, scope, current_user)

    tokens: list[RingCentralTokenEntry] = []
    skipped: list[dict[str, Any]] = []
    for inbox in inboxes:
        if inbox.type == UcInboxType.primary:
            # Platform-level RC isn't browser-routed in this iteration.
            continue
        service = get_ringcentral_service_for_inbox(inbox)
        if not service.is_configured():
            skipped.append(
                {
                    "inbox_id": inbox.id,
                    "carrier_id": inbox.carrier_id,
                    "reason": "ringcentral_not_configured",
                }
            )
            continue
        try:
            creds = await service.create_webrtc_credentials()
        except Exception as exc:  # noqa: BLE001 — partial failure shouldn't 500 the mint
            logger.warning(
                "rc_token_mint_failed",
                inbox_id=inbox.id,
                error=str(exc),
            )
            skipped.append(
                {
                    "inbox_id": inbox.id,
                    "carrier_id": inbox.carrier_id,
                    "reason": "auth_failed",
                }
            )
            continue
        tokens.append(
            RingCentralTokenEntry(
                inbox_id=inbox.id,
                inbox_name=inbox.name,
                carrier_id=inbox.carrier_id,
                server_url=creds["server_url"],
                access_token=creds["access_token"] or "",
                expires_at=float(creds["expires_at"] or 0),
                from_number=creds.get("from_number") or "",
                extension=creds.get("extension") or "~",
                sip_info=creds.get("sip_info") or {},
            )
        )

    logger.info(
        "rc_tokens_minted",
        user_id=current_user.id,
        granted=len(tokens),
        skipped=len(skipped),
    )
    return RingCentralTokensResponse(tokens=tokens, skipped=skipped)


@router.post("/refresh/{inbox_id}", response_model=RingCentralTokenEntry)
async def refresh_ringcentral_token(
    inbox_id: int,
    current_user: CurrentUser,
    scope: UcCarrierScope,
    db: AsyncSessionDep,
) -> Any:
    """Refresh a single inbox's RC token (browser calls this before expiry).

    Same access as the mint: an inbox outside the caller's scope, or whose
    phone channel the caller's role does not hold, reads as missing.
    """
    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
        raise HTTPException(status_code=404, detail="Inbox not found")
    in_scope = (
        inbox.carrier_id in scope.carrier_ids
        if inbox.carrier_id is not None
        else scope.include_null
    )
    if not in_scope:
        raise HTTPException(status_code=404, detail="Inbox not found")
    if CHANNEL_PHONE not in await get_allowed_channels(db, current_user, inbox):
        raise HTTPException(status_code=404, detail="Inbox not found")
    if get_phone_provider(inbox) != PHONE_PROVIDER_RINGCENTRAL:
        raise HTTPException(
            status_code=400, detail="Inbox is not configured for RingCentral"
        )

    service = get_ringcentral_service_for_inbox(inbox)
    if not service.is_configured():
        raise HTTPException(
            status_code=503, detail="RingCentral credentials not configured"
        )
    creds = await service.create_webrtc_credentials()
    logger.info("rc_token_refreshed", inbox_id=inbox.id, user_id=current_user.id)
    return RingCentralTokenEntry(
        inbox_id=inbox.id,
        inbox_name=inbox.name,
        carrier_id=inbox.carrier_id,
        server_url=creds["server_url"],
        access_token=creds["access_token"] or "",
        expires_at=float(creds["expires_at"] or 0),
        from_number=creds.get("from_number") or "",
        extension=creds.get("extension") or "~",
        sip_info=creds.get("sip_info") or {},
    )


class RingCentralSwitchResponse(BaseModel):
    ok: bool
    session_id: str


def _inbox_in_scope(inbox: UcInbox, scope: UcCarrierScope) -> bool:
    if inbox.carrier_id is None:
        return scope.include_null
    return inbox.carrier_id in scope.carrier_ids


@router.post("/calls/{session_id}/switch", response_model=RingCentralSwitchResponse)
async def switch_ringcentral_call(
    session_id: str,
    current_user: CurrentUser,
    scope: UcCarrierScope,
    db: AsyncSessionDep,
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Hand an answered inbound RingCentral call back to the operator pool.

    RingCentral's analogue of the Twilio switch. All operators on an inbox
    register softphones against the same RC extension, so we blind-transfer
    the **caller** party (stamped on the message at ring time) to that
    extension — RC re-forks the INVITE to every other registered device and
    drops the operator who initiated the switch out of the bridge. Other
    operators' modals re-open from the re-emitted ``CALL_STATUS_UPDATED``
    event, exactly like an original inbound ring.

    There is no server-side presence for RC softphones (a registered SIP
    client *is* the presence), so unlike the Twilio path we can't pre-count
    eligible operators — if nobody else is registered the transferred call
    follows the extension's normal no-answer routing (voicemail).
    """
    result = await db.exec(select(UcMessage).where(UcMessage.source_id == session_id))
    message = result.first()
    if not message:
        raise HTTPException(status_code=404, detail="Call not found")

    inbox = await UcInbox.find(db, message.inbox_id) if message.inbox_id else None
    if inbox is None or not _inbox_in_scope(inbox, scope):
        raise HTTPException(status_code=404, detail="Call not found")
    # Per-role channel access, as the Twilio switch applies it.
    if not await message_viewable_by(db, current_user, message):
        raise HTTPException(status_code=404, detail="Call not found")

    data = dict((message.content_attributes or {}).get("data") or {})
    if (data.get("call_direction") or "inbound") != "inbound":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only inbound calls can be switched.",
        )
    if data.get("status") in ("completed", "failed", "busy", "no-answer"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Call is no longer active.",
        )
    party_id = data.get("party_id")
    if not party_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Call has no transferable party.",
        )

    service = get_ringcentral_service_for_inbox(inbox)
    if not service.is_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RingCentral voice is not configured for this inbox.",
        )

    # Prefer the concrete extension number; fall back to the inbox DID when the
    # extension is the "~" self-reference (not a valid transfer target).
    ext = service.extension
    transfer_kwargs: dict[str, str] = (
        {"extension_number": ext}
        if ext and ext != "~"
        else {"phone_number": service.from_number}
    )
    if "phone_number" in transfer_kwargs and not transfer_kwargs["phone_number"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No transfer target available for this inbox.",
        )

    try:
        await service.transfer_call(session_id, str(party_id), **transfer_kwargs)
    except RingCentralServiceError as exc:
        logger.warning("rc_call_switch_failed", session_id=session_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to transfer call via RingCentral.",
        ) from exc

    now_iso = datetime.now(UTC).isoformat()
    await reread_for_update(db, message)
    attrs = dict(message.content_attributes or {})
    data = dict(attrs.get("data") or {})
    history = list(data.get("switch_history") or [])
    history.append({"from_user_id": current_user.id, "at": now_iso})
    data["switch_history"] = history
    data["switched_by_user_id"] = current_user.id
    data["switched_at"] = now_iso
    data["status"] = "ringing"
    attrs["data"] = data
    message.content_attributes = attrs
    flag_modified(message, "content_attributes")
    await message.save(db)

    contact = (
        await UcContact.find(db, message.contact_id) if message.contact_id else None
    )
    event: dict[str, Any] = {
        "carrier_id": message.carrier_id,
        "inbox_id": message.inbox_id,
        "conversation_id": message.conversation_id,
        "message_id": message.id,
        "event": UcEventType.CALL_STATUS_UPDATED.value,
        "call_sid": session_id,
        "call_status": "ringing",
        "call_direction": "inbound",
        "provider": "ringcentral",
        "from": data.get("from"),
        "to": data.get("to"),
        "contact_name": contact.name if contact else None,
        "contact_phone": contact.phone_number if contact else None,
        "call_duration": data.get("call_duration"),
        # Lets the initiating operator's frontend close its modal instead of
        # reopening from this re-ring event (mirrors the Twilio switch).
        "switched_by_user_id": current_user.id,
    }
    await dispatcher.dispatch(UcEventType.CALL_STATUS_UPDATED, event)

    logger.info(
        "rc_call_switched",
        session_id=session_id,
        switched_by_user_id=current_user.id,
        target=transfer_kwargs,
    )
    return RingCentralSwitchResponse(ok=True, session_id=session_id)
