"""Display names for the records documents are filed against.

Shared by the document counts endpoint and the document export, so both apply
the same rule about which names a documents reader may see.
"""

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import EntityType
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select


async def entity_names(
    db: AsyncSession,
    client: Client,
    current_user: User,
    entity_type: EntityType,
    entity_ids: list[int],
) -> dict[int, str]:
    """Display names for *entity_ids*; ids with no name are simply absent.

    An id can be missing from the result for three unrelated reasons, and the
    caller cannot tell them apart — ``get_document_counts``' docstring says so,
    because a model that reads a null as "this record has no name" reports it
    that way to the user:

    1. The type has no display name at all (an inspection).
    2. The row points outside this carrier. ``entity_id`` is a polymorphic
       column with no foreign key, so that is a shape the schema permits;
       every lookup here is tenant-scoped on the name table as well as on the
       documents it was reached from, which turns such a row into a nameless
       one rather than into someone the caller may not see.
    3. The caller may read documents but not the entity — see the vehicle
       branch.
    """
    if not entity_ids:
        return {}

    names: dict[int, str] = {}

    if entity_type in (EntityType.driver, EntityType.candidate):
        # No extra permission check, unlike vehicles: `list_drivers` carries
        # no carrier-permission gate of its own, so any member of this
        # carrier can already read every driver's name. Withholding it here
        # would protect nothing while making the rollup less useful. If that
        # route ever grows a gate, this is the second place that has to know.
        #
        # Candidates are Driver rows in an earlier lifecycle stage — the same
        # table, so the same lookup answers both.
        rows = await db.exec(
            select(Driver.id, Driver.first_name, Driver.last_name).where(
                Driver.client_id == client.id,
                col(Driver.id).in_(entity_ids),
            )
        )
        names = {r.id: f"{r.first_name} {r.last_name}" for r in rows}

    elif entity_type == EntityType.vehicle:
        # A unit number is `fleet.view` data — that is what `list_vehicles`
        # asks for — and the routes calling this are gated on `documents.view`,
        # which is not the same set: `recruiter` and `driver_ops` hold the second and not
        # the first. Returning the name unconditionally would hand them fleet
        # identity no other call gives them, so the counts come back and the
        # name does not. Deliberately not symmetrical with the driver branch
        # above, for the reason given there.
        if not await has_carrier_permission(db, current_user, client.id, "fleet.view"):
            return {}
        rows = await db.exec(
            select(Vehicle.id, Vehicle.unit_number).where(
                Vehicle.client_id == client.id,
                col(Vehicle.id).in_(entity_ids),
            )
        )
        names = {r.id: r.unit_number for r in rows}

    elif entity_type == EntityType.carrier:
        names = {client.id: client.name} if client.id in entity_ids else {}

    # Every name column read above is non-nullable, and none of them is
    # non-empty: a driver with blank name fields joins to `""`, and so would a
    # blank unit number. That is a fourth `entity_name` state on top of the
    # three documented above, and the one a model reports as "named, with an
    # empty name" rather than as a name it could not get. Dropping it here
    # rather than in each branch is what makes a branch added later inherit
    # it — the three states above are the whole contract, and this keeps them
    # the whole contract.
    return {
        entity_id: stripped
        for entity_id, name in names.items()
        if (stripped := name.strip())
    }
