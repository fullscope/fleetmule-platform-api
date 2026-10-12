"""Active drivers and units on past dates.

Routes:
  GET /api/v1/carriers/{client_id}/active-counts

Its own router rather than a route on ``usage``: that router is gated on
``usage.view``, billing data only the owner and a billing manager hold — not
Molly's own role — while "how many trucks did we run last Monday" is a fleet
question anyone who can list the fleet and the drivers may ask.
"""

from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep
from src.deps.rbac import require_carrier_permission
from src.schemas.active_counts import ActiveCountsOnDate, ActiveCountsResponse
from src.services import active_counts

logger = structlog.get_logger(__name__)

router = APIRouter()

#: Dates per request. Each is one filtered-aggregate column per metric in the
#: two count statements, so this bounds the width of those statements; a
#: month of daily figures fits.
MAX_DATES = 31


@router.get(
    "",
    response_model=ActiveCountsResponse,
    dependencies=[
        Depends(require_carrier_permission("fleet.view")),
        Depends(require_carrier_permission("drivers.read")),
    ],
    operation_id="get_active_counts",
    openapi_extra=agent_brief(
        "Active drivers, tractors and trailers on given dates, up to 31. Past dates are estimates; today is exact. The roster itself: list_drivers, list_vehicles."
    ),
)
async def get_active_counts(
    db: AsyncSessionDep,
    client: ClientDep,
    dates: list[date] = Query(
        ...,
        min_length=1,
        max_length=MAX_DATES,
        description=(
            "Dates to count, YYYY-MM-DD "
            "(e.g. every Monday of a month). Today or earlier."
        ),
    ),
) -> Any:
    """Active drivers, tractors (active_units) and trailers on each given date, at the end of that day UTC. Past dates are estimates (estimated=true): a driver or unit taken out of service since may still be counted, and one that left and came back may be missed, so say "about" when quoting one. Today is the exact live count. Up to 31 dates per call; future dates are refused.

    ``active_units`` counts tractors only, as counts-mom's does; trailers are
    ``active_trailers``, and the two together are the Overview's Active Units.
    """
    now = datetime.now(UTC)
    today = now.date()
    wanted = sorted(set(dates))
    future = [d for d in wanted if d > today]
    if future:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Dates after today ({today.isoformat()}, UTC) have no count yet: "
                + ", ".join(d.isoformat() for d in future)
            ),
        )

    # End of each day in UTC — a carrier records no timezone of its own. Today's
    # "end" is now, which makes it the live count.
    instants = [
        min(datetime.combine(d + timedelta(days=1), time.min, tzinfo=UTC), now)
        for d in wanted
    ]
    counts = await active_counts.count_active_at(
        db, client_id=client.id, instants=instants
    )

    logger.info("active_counts_fetched", carrier_id=client.id, dates=len(wanted))

    return ActiveCountsResponse(
        carrier_id=client.id,
        counts=[
            ActiveCountsOnDate(
                date=d,
                active_drivers=c.drivers,
                active_units=c.tractors,
                active_trailers=c.trailers,
                estimated=d < today,
            )
            for d, c in zip(wanted, counts, strict=True)
        ],
    )
