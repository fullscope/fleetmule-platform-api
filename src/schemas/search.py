"""Search schemas for the global carrier search endpoint."""

from typing import Literal

from pydantic import BaseModel


class SearchResultItem(BaseModel):
    entity_type: Literal["driver", "vehicle"]
    id: int
    title: str
    subtitle: str | None = None
    status: str | None = None
    lifecycle_stage: str | None = None
    url: str
    archived: bool
    carrier_id: int | None = None
    carrier_name: str | None = None


class SearchResponse(BaseModel):
    results: list[SearchResultItem]
    query: str
    count: int
