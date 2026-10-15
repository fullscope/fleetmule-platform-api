"""Adding and removing tags on drivers, candidates and units (ENG-818).

A tag is the carrier's own key and optional value; tagging a record again with
a key it carries replaces the value. Adding takes a list and removing takes the
keys, and both answer with every tag the record then carries — what the page
showing them needs to redraw. The reads and lists of each record carry its
``tags`` (``resource_tag_params.attach_tags``), and the catalog routes list the
keys and values in use, for a filter or an autocomplete.

None of this is on the assistant's tool surface: the routers are mounted
without an ``agent:*`` tag. Tags exist for people to sort their own records
by, and nothing yet tells a model what a carrier's tags mean.

A person's tags hang off the one ``drivers`` row whether it is reached as a
driver or as a candidate, so the two route families write the same tags, each
behind the permission its own edits need. Mounted only when the pinned
fleetmule-core carries ``resource_tag_service`` (``api.py``).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.exceptions import Conflict
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.resource_tag import MAX_TAGS_PER_RESOURCE
from fleetmule_core.models.user import User
from fleetmule_core.schemas.resource_tag import TagCatalogRead, TagRead, TagsSet
from fleetmule_core.services import resource_tag_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import (
    AsyncSessionDep,
    CandidateDep,
    CarrierVehicleDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    VehicleDep,
)
from src.deps.rbac import require_carrier_permission

driver_router = APIRouter()
candidate_router = APIRouter()
vehicle_router = APIRouter()
catalog_router = APIRouter()

_KEYS_DESCRIPTION = "Key of a tag to remove. Repeat for more."


def _read(tags) -> list[TagRead]:
    return [TagRead(key=t.key, value=t.value) for t in tags]


async def _set(
    db: AsyncSession,
    user: User,
    target: resource_tag_service.TagTarget,
    resource: Driver | Vehicle,
    body: TagsSet,
) -> list[TagRead]:
    try:
        tags = await resource_tag_service.set_tags(
            db, actor=user, target=target, resource=resource, tags=body.tags
        )
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Conflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    return _read(tags)


async def _remove(
    db: AsyncSession,
    user: User,
    target: resource_tag_service.TagTarget,
    resource: Driver | Vehicle,
    keys: list[str],
) -> list[TagRead]:
    tags = await resource_tag_service.remove_tags(
        db, actor=user, target=target, resource=resource, keys=keys
    )
    return _read(tags)


# ── drivers ──────────────────────────────────────────────────────────────────


@driver_router.post(
    "/{driver_id}/tags",
    response_model=list[TagRead],
    dependencies=[Depends(require_carrier_permission("drivers.edit"))],
    operation_id="set_driver_tags",
)
async def set_driver_tags(
    body: TagsSet, driver: DriverDep, db: AsyncSessionDep, current_user: CurrentUser
) -> list[TagRead]:
    """Add tags to a driver, or replace the value of a key they carry.

    Keys not named are kept. Answers with every tag the driver then carries.
    """
    return await _set(db, current_user, "driver", driver, body)


@driver_router.delete(
    "/{driver_id}/tags",
    response_model=list[TagRead],
    dependencies=[Depends(require_carrier_permission("drivers.edit"))],
    operation_id="remove_driver_tags",
)
async def remove_driver_tags(
    driver: DriverDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    key: list[str] = Query(
        ...,
        min_length=1,
        max_length=MAX_TAGS_PER_RESOURCE,
        description=_KEYS_DESCRIPTION,
    ),
) -> list[TagRead]:
    """Remove tags from a driver by key; a key they do not carry is skipped."""
    return await _remove(db, current_user, "driver", driver, key)


# ── candidates ───────────────────────────────────────────────────────────────


@candidate_router.post(
    "/{candidate_id}/tags",
    response_model=list[TagRead],
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="set_candidate_tags",
)
async def set_candidate_tags(
    body: TagsSet,
    candidate: CandidateDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> list[TagRead]:
    """Add tags to a candidate, or replace the value of a key they carry.

    Keys not named are kept. Answers with every tag the candidate then carries.
    """
    return await _set(db, current_user, "driver", candidate, body)


@candidate_router.delete(
    "/{candidate_id}/tags",
    response_model=list[TagRead],
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="remove_candidate_tags",
)
async def remove_candidate_tags(
    candidate: CandidateDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    key: list[str] = Query(
        ...,
        min_length=1,
        max_length=MAX_TAGS_PER_RESOURCE,
        description=_KEYS_DESCRIPTION,
    ),
) -> list[TagRead]:
    """Remove tags from a candidate by key; a key they do not carry is skipped."""
    return await _remove(db, current_user, "driver", candidate, key)


# ── units ────────────────────────────────────────────────────────────────────


@vehicle_router.post(
    "/{vehicle_id}/tags",
    response_model=list[TagRead],
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="set_vehicle_tags",
)
async def set_vehicle_tags(
    body: TagsSet, vehicle: VehicleDep, db: AsyncSessionDep, current_user: CurrentUser
) -> list[TagRead]:
    """Add tags to a unit, or replace the value of a key it carries.

    Keys not named are kept. Refused on an archived unit, like its other edits.
    Answers with every tag the unit then carries.
    """
    return await _set(db, current_user, "vehicle", vehicle, body)


@vehicle_router.delete(
    "/{vehicle_id}/tags",
    response_model=list[TagRead],
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="remove_vehicle_tags",
)
async def remove_vehicle_tags(
    vehicle: CarrierVehicleDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    key: list[str] = Query(
        ...,
        min_length=1,
        max_length=MAX_TAGS_PER_RESOURCE,
        description=_KEYS_DESCRIPTION,
    ),
) -> list[TagRead]:
    """Remove tags from a unit by key; a key it does not carry is skipped.

    Allowed on an archived unit, which still shows its tags: that is cleanup.
    """
    return await _remove(db, current_user, "vehicle", vehicle, key)


# ── catalog ──────────────────────────────────────────────────────────────────


@catalog_router.get(
    "/drivers",
    response_model=TagCatalogRead,
    dependencies=[Depends(require_carrier_permission("drivers.view"))],
    operation_id="list_driver_tag_keys",
)
async def list_driver_tag_keys(
    client: ClientDep, db: AsyncSessionDep
) -> TagCatalogRead:
    """Tag keys used on this carrier's people, drivers and candidates alike,
    each with the values it is used with."""
    return await resource_tag_service.tag_catalog(
        db, client_id=client.id, target="driver"
    )


@catalog_router.get(
    "/vehicles",
    response_model=TagCatalogRead,
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="list_vehicle_tag_keys",
)
async def list_vehicle_tag_keys(
    client: ClientDep, db: AsyncSessionDep
) -> TagCatalogRead:
    """Tag keys used on this carrier's units, each with its values."""
    return await resource_tag_service.tag_catalog(
        db, client_id=client.id, target="vehicle"
    )
