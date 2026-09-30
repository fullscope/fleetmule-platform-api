import datetime as dt

from pydantic import BaseModel


class ActiveCountsOnDate(BaseModel):
    """Active drivers and vehicles at the end of one date (UTC)."""

    date: dt.date
    active_drivers: int
    active_units: int
    """Active tractors, as counts-mom counts them; with ``active_trailers`` it
    is the Overview's Active Units figure."""
    active_trailers: int
    estimated: bool
    """True for a past date, whose figure is an estimate; false for today, the
    live count."""


class ActiveCountsResponse(BaseModel):
    carrier_id: int
    counts: list[ActiveCountsOnDate]
    """One entry per requested date, oldest first, duplicates removed."""
