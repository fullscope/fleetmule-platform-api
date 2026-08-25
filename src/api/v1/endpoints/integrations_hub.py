"""Integrations hub — aggregate connector-status endpoint.

One call, one loading state: the carrier Settings ▸ Integrations hub renders
a card per connector (telematics, screening, permit portals, FMCSA
compliance, communication) and needs all of their statuses at once instead
of issuing a request per card.
"""

from typing import Any

from fastapi import APIRouter, Depends

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.integration import HubStatusRead
from src.services.integrations_hub_service import collect_hub_status

router = APIRouter()


@router.get(
    "/hub-status",
    response_model=HubStatusRead,
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    operation_id="get_integrations_hub_status",
)
async def get_integrations_hub_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Return a status card for every connector in the hub, in one call.

    **Permission rationale.** Gated on the single read-only
    ``integrations.view`` permission rather than a bespoke hub key. Every
    field this endpoint returns is strictly *less* information than what the
    corresponding detail endpoint already exposes to the same permission
    (``GET /integrations/``, ``GET /integrations/motive/status``, permit
    portal config reads, etc.) — it is a presence/health summary, not
    credentials or configuration detail. Domain *actions* (connecting,
    disconnecting, editing credentials, triggering syncs) stay behind their
    own stricter gates (``integrations.manage``, ``permits.manage``,
    ``hiring.manage`` for screening provider selection, ``inboxes.manage``
    for UnifiedChat channels) — this endpoint never mutates anything. Note
    that the MedStop/AccuSource/Quest "configured" booleans, which elsewhere
    require ``integrations.view`` to read individually, are deliberately
    re-exposed here under that same weaker key — nothing new is disclosed.

    **Why no ``agent:*`` tag.** Deliberately excluded from the MCP/tgbot
    sub-agent surface. Each connector already has its own per-domain agent
    tools (e.g. Samsara/Motive integration reads under ``agent:safety``,
    permit config under ``agent:fleet``) that report the same information in
    the shape that domain's sub-agent expects; a flat 20-connector dump adds
    no capability for an agent and would just be noise in its tool list — and
    an unshaped one, since a tool result with no projection reaches the model
    whole, on every call, for the whole conversation that follows.
    """
    return await collect_hub_status(db, client)
