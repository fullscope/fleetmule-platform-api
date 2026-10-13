"""Ask drivers whether their truck has winter chains, and show what they said.

Mounted ahead of the vehicles router, whose ``/{vehicle_id}`` would otherwise
take this path.
"""

from datetime import datetime
from typing import Literal

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.uc_message import ChannelType
from fleetmule_core.models.user import User
from fleetmule_core.services import chains_outreach_service
from fleetmule_core.services.agent_identity_service import MOLLY_DISPLAY_NAME
from fleetmule_core.services.uc_inbox_defaults import get_carrier_default_inbox
from pydantic import BaseModel, Field

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.endpoints.vehicles import require_chains_enabled
from src.deps.rbac import require_carrier_permission
from src.services.unifiedchat_service.channel_permissions import (
    assert_can_send_channel,
)
from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox

logger = structlog.get_logger()

router = APIRouter()

_CHANNEL_LABEL = {"sms": "an SMS number", "email": "an email address"}

#: How ``summary`` names a reason. It is read by people and repeated by the
#: model, so codes stay out of it; the codes themselves are in ``not_sent``.
_NOT_SENT_WORDS = {
    "no_driver": "no driver assigned",
    "driver_inactive": "driver inactive",
    "no_contact": "no phone or email on file",
    "opted_out": "opted out of texts",
}


class ChainsOutreachRequest(BaseModel):
    vehicle_ids: list[int] | None = Field(
        default=None,
        min_length=1,
        max_length=chains_outreach_service.MAX_UNITS_PER_OUTREACH,
        description=(
            "Units to ask about, tagged or not. Omit to ask about every "
            "in-service unit not yet tagged as carrying chains."
        ),
    )
    channels: list[Literal["sms", "email"]] = Field(
        default_factory=lambda: ["sms"], min_length=1, max_length=2
    )
    message: str | None = Field(
        default=None,
        max_length=480,
        description=(
            'Your own wording. {driver_first_name}, {units} ("units 101 and '
            '102") and {carrier_name} are filled in. Omit for the standard '
            "question."
        ),
    )


class ChainsOutreachStarted(BaseModel):
    batch_id: str
    #: Units the request matched. More than were handled when ``truncated``.
    units_in_scope: int
    truncated: bool
    #: Drivers and units whose question is queued — sent within a minute or so.
    drivers_queued: int
    units_queued: int
    #: Units whose driver was asked in the last 24 hours and has not answered —
    #: not asked again, and not in this batch's results.
    already_asked: int
    #: Units that cannot be asked, by reason: no_driver, driver_inactive,
    #: no_contact, opted_out. A send that fails later shows in the results.
    not_sent: dict[str, int]
    #: The same facts as one sentence.
    summary: str


class ChainsOutreachRow(BaseModel):
    vehicle_id: int
    unit_number: str | None
    driver_id: int | None
    driver_name: str | None
    #: confirmed | no_chains | unclear | queued (being sent) | sent (no reply
    #: yet) | not_sent | superseded (replaced by a later question)
    status: str
    not_sent_reason: str | None
    channels: str | None
    sent_at: datetime | None
    replied_at: datetime | None
    reply_text: str | None
    reply_summary: str | None
    #: The driver's answer tagged this unit as carrying chains.
    auto_tagged: bool
    uc_conversation_id: int | None


class ChainsOutreachResults(BaseModel):
    #: Null when this carrier has never run an outreach — not "nobody answered".
    batch_id: str | None = None
    started_at: datetime | None = None
    requested_by: str | None = None
    #: Units per status, over the whole batch.
    counts: dict[str, int] = {}
    total: int = 0
    rows: list[ChainsOutreachRow] = []


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _summary(result: chains_outreach_service.OutreachResult) -> str:
    parts = [
        f"Queued a message to {_plural(result.drivers_queued, 'driver')} about "
        f"{_plural(result.units_queued, 'unit')}; it goes out within a minute."
    ]
    if result.truncated:
        parts.append(
            f"The request matched {result.units_in_scope} units; only the first "
            f"{chains_outreach_service.MAX_UNITS_PER_OUTREACH} were handled."
        )
    if result.already_asked:
        parts.append(
            f"{_plural(result.already_asked, 'unit')} skipped: asked in the last "
            "24 hours and not answered yet."
        )
    if result.not_sent:
        reasons = ", ".join(
            f"{_NOT_SENT_WORDS.get(code, code)}: {n}"
            for code, n in sorted(result.not_sent.items())
        )
        parts.append(
            f"{_plural(sum(result.not_sent.values()), 'unit')} cannot be asked "
            f"({reasons})."
        )
    return " ".join(parts)


# Refusals are checked before anything is queued: a channel the Inbox cannot
# send on, or one the caller's role may not use, would otherwise surface as
# every driver "not_sent" after the fact. Deliberately no fallback to the shared
# platform number — see ``driver_outreach_channel``. The send itself runs in
# ``tasks/chains_outreach.send_outreach``: one provider call per driver outlasts
# the agent surface's request timeout well before the cap.
@router.post(
    "",
    response_model=ChainsOutreachStarted,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="start_chains_outreach",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Texts/emails drivers asking if their unit has winter chains; a clear yes tags it. Messages real drivers: confirm. Answers: get_chains_outreach_results.",
        params={
            "channels": 'How to ask: ["sms"], ["email"] or both. Default ["sms"]. Refused if the Inbox has no number or address for a channel.'
        },
    ),
)
async def start_chains_outreach(
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    # A default, because a bare call — ask about every untagged unit — is the
    # common one, and the agent surface sends no body when it has no field.
    data: ChainsOutreachRequest = ChainsOutreachRequest(),  # noqa: B008
):
    """Text or email drivers asking if their unit has winter chains on board.
    A clear yes tags the unit. Omit vehicle_ids to ask about every in-service
    unit not yet tagged. Answers take hours: read them with
    get_chains_outreach_results rather than calling this again, which skips
    drivers asked in the last 24 hours.

    Refused when Winter Chains is off for the carrier, when its Inbox has no
    number or address for a requested channel, or when your role may not send
    on it.
    """
    require_chains_enabled(client)
    client_id = client.id

    inbox = await get_carrier_default_inbox(db, client_id)
    if inbox is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Drivers are messaged from your Inbox, and this carrier has none yet. "
            "Set one up in Settings → Inbox.",
        )
    for channel in data.channels:
        try:
            transport = await resolve_transport_inbox(
                db, inbox, "phone" if channel == "sms" else "email"
            )
        except Exception:
            # An inbox set to use the platform default before one exists.
            logger.warning(
                "chains_outreach_transport_unresolved",
                inbox_id=inbox.id,
                channel=channel,
                exc_info=True,
            )
            transport = None
        usable = transport is not None and (
            transport.phone_number
            if channel == "sms"
            else transport.email or transport.agentmail_mailbox_id
        )
        if not usable:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Your Inbox has no {_CHANNEL_LABEL[channel]} to send from. "
                "Choose another channel or add one in Settings → Inbox.",
            )
        await assert_can_send_channel(
            db,
            current_user,
            inbox,
            ChannelType.sms if channel == "sms" else ChannelType.email,
        )

    try:
        result = await chains_outreach_service.start_outreach(
            db,
            carrier=client,
            actor=current_user,
            vehicle_ids=data.vehicle_ids,
            channels=data.channels,
        )
    except DomainValidationError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except chains_outreach_service.OutreachUnavailable as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Driver messaging is not available right now.",
        ) from exc

    if result.units_queued:
        from src.workers.tasks.chains_outreach import send_outreach  # noqa: PLC0415

        try:
            send_outreach.delay(
                {
                    "client_id": client_id,
                    "batch_id": result.batch_id,
                    "message": data.message,
                }
            )
        except Exception as exc:
            # Nothing has been sent. Close the queued rows so they neither read
            # as "sending" nor block asking again for a day, and say so.
            logger.exception(
                "chains_outreach_enqueue_failed",
                client_id=client_id,
                batch_id=result.batch_id,
            )
            await chains_outreach_service.abandon_queued_outreach(
                db, client_id=client_id, batch_id=result.batch_id
            )
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "The messages could not be queued, so none were sent. Try again "
                "in a few minutes.",
            ) from exc

    return ChainsOutreachStarted(
        batch_id=result.batch_id,
        units_in_scope=result.units_in_scope,
        truncated=result.truncated,
        drivers_queued=result.drivers_queued,
        units_queued=result.units_queued,
        already_asked=result.already_asked,
        not_sent=result.not_sent,
        summary=_summary(result),
    )


@router.get(
    "",
    response_model=ChainsOutreachResults,
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="get_chains_outreach_results",
    openapi_extra=agent_brief(
        "Winter-chains replies for the latest (or given) outreach batch: a row per unit with status and driver reply, plus counts. To ask: start_chains_outreach."
    ),
)
async def get_chains_outreach_results(
    client: ClientDep,
    db: AsyncSessionDep,
    batch_id: str | None = Query(
        default=None,
        max_length=36,
        description="A batch_id from start_chains_outreach. Omit for the latest.",
    ),
):
    """Results of a winter-chain outreach, one row per unit asked about.
    Each row is confirmed, no_chains, unclear, queued, sent (no reply yet) or
    not_sent (with the reason), plus the driver's reply; counts covers the
    whole batch. A null batch_id means no outreach has been run yet, not that
    nobody answered.
    """
    report = await chains_outreach_service.outreach_report(
        db, client_id=client.id, batch_id=batch_id
    )
    if report is None:
        if batch_id is not None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Outreach batch not found")
        return ChainsOutreachResults()

    return ChainsOutreachResults(
        batch_id=report.batch_id,
        started_at=report.started_at,
        requested_by=await _requester_name(db, report.requested_by_user_id),
        counts=report.counts,
        total=report.total,
        rows=[ChainsOutreachRow(**row.__dict__) for row in report.rows],
    )


async def _requester_name(db, user_id: int | None) -> str | None:
    """Who started the outreach, as a person reads it.

    Molly's service account — the requester when one of her unattended runs
    started it — is named as her, never by its internal address.
    """
    if user_id is None:
        return None
    user = await db.get(User, user_id)
    if user is None:
        return None
    if user.is_service:
        return MOLLY_DISPLAY_NAME
    return f"{user.first_name or ''} {user.last_name or ''}".strip() or user.email
