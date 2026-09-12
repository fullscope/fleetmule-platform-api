"""Is this user actually on this carrier?

Membership, not permission. One question, asked wherever a user id arrives
from somewhere that cannot vouch for it — which is any of:

* a plain integer in a request body, naming an assignee for a conversation or
  a triage decision, with no relation to the carrier in the URL;
* a promoted autopilot rule's ``config``, read at execution time long after
  the rule was approved;
* a starter template somebody seeded.

All of them end at a ``*.assignee_id`` column, so an unchecked id assigns a
carrier-A record to a carrier-B user — a tenant leak in the one direction the
``ClientDep`` gate cannot see, because the carrier in the path is the caller's
own and it is the *assignee* that is foreign.

Callers today are ``api/v1/endpoints/autopilot.py``,
``api/v1/endpoints/uc_conversations.py`` and
``services/autopilot/triage_service.py``. It lived under ``services/autopilot``
while autopilot was the only one; it is here now because the rule is about
carrier membership rather than about rules, and the next caller should not have
to import a neighbour's package to ask it.

There is deliberately no equivalent for a *team* destination: no teams table
exists, ``uc_conversations.team_id`` is a bare integer with no referent, and
nothing resolves a team to a user. A team is an opaque label that can never
become an assignment, so there is nothing to check and nothing to leak.
"""

from __future__ import annotations

from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

__all__ = ["is_carrier_member"]


async def is_carrier_member(
    db: AsyncSession, *, carrier_id: int, user_id: int | None
) -> bool:
    """True when *user_id* holds any carrier role on *carrier_id*.

    Membership, not permission: this answers "may this person be handed work
    here at all", which is the question an assignment asks. Whether they can
    also manage rules is ``require_carrier_permission``'s job.

    A ``None`` user id is *not* a member — unassigning is expressed by clearing
    the destination, never by routing to nobody.
    """
    if user_id is None:
        return False
    result = await db.exec(
        select(UserCarrierRole.id).where(
            UserCarrierRole.user_id == user_id,
            UserCarrierRole.carrier_id == carrier_id,
        )
    )
    return result.first() is not None
