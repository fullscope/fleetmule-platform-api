"""Search schemas for the global carrier search endpoint."""

from typing import Literal

from pydantic import BaseModel


class SearchResultItem(BaseModel):
    entity_type: Literal["driver", "vehicle"]
    id: int
    title: str
    subtitle: str | None = None
    #: A vehicle's status. A driver has none: ``lifecycle_stage`` is theirs.
    status: str | None = None
    lifecycle_stage: str | None = None
    url: str
    archived: bool
    carrier_id: int | None = None
    carrier_name: str | None = None
    # Direct contact fields — populated for drivers so the command palette
    # can prefill the "new conversation" modal without an extra fetch.
    email: str | None = None
    phone: str | None = None


class ActionItem(BaseModel):
    """A quick-action shortcut surfaced in the command palette.

    Actions are filtered server-side by user permission so the frontend never
    has to know which roles can do what. Routing is owned by the frontend —
    it maps ``id`` (+ ``carrier_id`` for scope) to a concrete route, the same
    way it derives result routes from raw search data.
    """

    id: str
    title: str
    subtitle: str | None = None
    icon: str | None = None
    carrier_id: int | None = None


class SearchResponse(BaseModel):
    results: list[SearchResultItem]
    actions: list[ActionItem] = []
    query: str
    count: int
