"""VIN comparison for permit lookups.

One helper, imported by every permit path that matches a caller-supplied VIN
against a stored one, because the two sides are normalized differently and a
second copy of that reasoning is a second chance to get it wrong.
"""


def vin_matches(column, vin: str):
    """Compare a stored VIN against a caller-normalized one.

    Callers upper-case and strip the VIN they were given; the column holds
    whatever was typed in. Nothing validates ``vehicles.vin`` or
    ``permit_portal_vehicles.vin`` on write — the schemas carry no validator
    and the model is a bare length-capped field — and the inventory sync
    already concedes as much by building its own lookup with
    ``.strip().upper()``. So an exact comparison silently misses a vehicle
    stored with padding or in lower case.

    On the cancellation path that miss is expensive and invisible: the state
    cancels, the permit row keeps its old status, and the renewal sweep —
    which selects on exactly that status — re-orders and re-charges the
    permit the carrier just cancelled. Normalizing both sides costs a
    sequential filter over one carrier's rows, which the carrier-scoped
    predicate every caller pairs this with already bounds.
    """
    from sqlalchemy import func

    return func.upper(func.trim(column)) == vin.strip().upper()
