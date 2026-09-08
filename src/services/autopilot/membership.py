"""Is this user actually on this carrier?

A destination is the half of a pattern key that names *where a message goes*,
and the only kind that resolves to a real person is ``user:<id>`` (see
``taxonomy.destination_token``). That id reaches the system two ways, and
neither is trustworthy on its own:

* off the wire, when an operator records a triage decision or seeds a starter
  template — a plain integer in a request body, with no relation to the carrier
  in the URL;
* off a promoted rule's ``config``, at execution time, long after the rule was
  approved.

Both end at ``UcConversation.assignee_id``, so an unchecked id assigns a
carrier-A conversation to a carrier-B user — a tenant leak in the one direction
the ``ClientDep`` gate cannot see, because the carrier in the path is the
caller's own.

There is deliberately no equivalent for ``team:<id>``: no teams table exists,
``uc_conversations.team_id`` is a bare integer with no referent, and nothing
resolves a team to a user. A team destination is an opaque label that can never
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
