"""Global carrier search endpoint.

GET /api/v1/carriers/{client_id}/search?q=<query>&type=<driver|vehicle>&limit=<n>
GET /api/v1/search?q=<query>&type=<driver|vehicle>&limit=<n>

Searches across Driver and Vehicle entities for a given carrier (or across ALL
carriers the user belongs to), returning typed results suitable for a command
palette UI.
"""

import re
from dataclasses import dataclass
from typing import Annotated, Literal

import structlog
from fastapi import APIRouter, Query
from fleetmule_core.db.utils import (
    DATE_SEARCH_TERM_HELP,
    escape_ilike,
    parse_date_search_term,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import or_, select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, CarrierScope, ClientDep, CurrentUser
from src.schemas.search import ActionItem, SearchResponse, SearchResultItem

logger = structlog.get_logger(__name__)

router = APIRouter()
global_router = APIRouter()


# Published on the ``q`` parameter of both palette endpoints, so the schema a
# caller reads names the same columns the predicates below match. A column a
# caller does not know is unsearched is one whose empty result reads as an
# absent record. A parity test holds this text and the predicates together.
#
# The person half also disclaims what it does NOT match, which the vehicle
# half does not. That asymmetry is deliberate: middle name is the attribute a
# caller reaches for and silently misses, and an explicit "not matched" tells
# them to look elsewhere, where a positive list only invites the inference.
PALETTE_SEARCH_DESCRIPTION = (
    "Search term. For people, matches first name, last name, full name, "
    "email, phone number, CDL number, and — when the term parses as a "
    f"calendar date — an exact date of birth. {DATE_SEARCH_TERM_HELP} "
    "Middle name is not matched. "
    "For vehicles, matches unit number, VIN, make, model, license plate, "
    "and the unit's notes."
)


# Stripped before a word is tested as a date: a term typed into a palette
# carries the punctuation of the sentence it came from, and ``(02/01/1994)``
# is the same disclosure as the bare date.
_DATE_ADJACENT_PUNCT = "(),.;:'\"[]"


def _loggable_query(q: str) -> str:
    """The search term in a form that is safe to keep in a log sink.

    A term that parses as a date is replaced rather than recorded. This
    endpoint is what makes a date of birth a *documented* way to find a
    person — it is in the parameter description, the tool manifest, and the
    sub-agent's instructions — so the predictable steady state is
    ``name`` and ``date_of_birth`` arriving as a pair and sitting in one
    cross-tenant log stream indefinitely, readable by anyone with log access.
    On an FCRA / PSP / Clearinghouse platform that is the wrong place for it,
    and a log sink is the hardest place to unpublish from.

    Only the date is dropped: the term is also how an operator answers "why
    did this search return nothing", and a name in a log is the pre-existing,
    far weaker exposure. It is the *pairing* this removes.

    One function rather than a redaction at each logging call: three call
    sites already log this term, sources of the same value multiply, and a
    fourth added later would be written by someone who never read this.
    ``test_no_endpoint_logs_the_raw_search_term`` fails on that bypass.

    Applied per word rather than to the whole term, because the whole term is
    not the shape the exposure arrives in. Typing a name and a date together
    is ordinary palette behaviour — it is how anyone disambiguates two people
    with the same name — and ``"Nkezabera 02/01/1994"`` parses as no date at
    all, so a whole-term test leaves precisely the pairing untouched while
    redacting the lone date that carries no name with it. Splitting on
    whitespace and testing each word through the same parser keeps the
    redacted set equal to the matchable set by construction, which is what
    stops this drifting into a second date regex.
    """
    return " ".join(
        "<date>" if parse_date_search_term(word.strip(_DATE_ADJACENT_PUNCT)) else word
        for word in q.split()
    )


def _ilike_pattern(term: str) -> str:
    """Wrap a raw search term as a substring ILIKE pattern.

    Escaping belongs here rather than at the call sites: every predicate below
    consumes the result, so a caller that builds its own pattern is a caller
    that can forget to escape it and turn ``100%`` into a wildcard.
    """
    return f"%{escape_ilike(term)}%"


def _driver_search_conditions(term: str) -> list[ColumnElement[bool]]:
    """Columns a palette query matches on a person.

    Both palette endpoints build the same predicate; keeping it in one place
    is what stops the carrier-scoped and global searches from answering the
    same question differently.
    """
    pattern = _ilike_pattern(term)
    # ``||`` rather than ``concat()``: both dialects render it, while ``concat``
    # is a PostgreSQL function SQLite has no equivalent of, so every palette
    # search test raised "no such function: concat" against the in-memory
    # engine. The two agree here because both columns are ``nullable=False`` —
    # ``||`` yields NULL on a NULL operand where ``concat`` treats it as empty.
    full_name = Driver.first_name + " " + Driver.last_name
    conditions: list[ColumnElement[bool]] = [
        Driver.first_name.ilike(pattern),
        Driver.last_name.ilike(pattern),
        full_name.ilike(pattern),
        Driver.email.ilike(pattern),
        Driver.phone.ilike(pattern),
        Driver.license_number.ilike(pattern),
    ]
    # Licence numbers are stored as bare letters and digits (``Z333525223``),
    # while people type them as the card prints them (``Z-333-52-5223``).
    # Searching the typed form's letters and digits too finds the record
    # whichever way round the two were written.
    license_term = re.sub(r"[^A-Za-z0-9]", "", term)
    if len(license_term) >= 3 and license_term != term:
        conditions.append(Driver.license_number.ilike(_ilike_pattern(license_term)))
    # A date term can never match a text column, so without this the palette
    # answers "nobody" to a question it simply never asked.
    dob = parse_date_search_term(term)
    if dob is not None:
        conditions.append(Driver.date_of_birth == dob)
    return conditions


def _vehicle_search_conditions(term: str) -> list[ColumnElement[bool]]:
    """Columns a palette query matches on a vehicle — see above for why one place.

    ``notes`` is free text, and matching it widens what both palettes answer,
    neither of which carries a carrier-tier permission gate: a carrier member
    without ``fleet.view`` cannot read a unit's notes through the fleet list,
    but can learn from a palette that some unit of a carrier they belong to
    has a note containing a given substring. Accepted rather than overlooked —
    a note is the only place a carrier records why a unit came and went, so a
    palette that skips it sends the user to a page with no such filter. What
    it never does is quote the note: ``_build_vehicle_result`` composes the
    row from the unit number, specs and plate, and only ``list_vehicles`` and
    ``get_vehicle`` — both behind ``fleet.view`` — return the text itself.
    """
    pattern = _ilike_pattern(term)
    return [
        Vehicle.unit_number.ilike(pattern),
        Vehicle.vin.ilike(pattern),
        Vehicle.make.ilike(pattern),
        Vehicle.model.ilike(pattern),
        Vehicle.license_plate.ilike(pattern),
        Vehicle.notes.ilike(pattern),
    ]


# Both palettes cap results at ``limit``, so with no ORDER BY "the first N
# matches" is whatever Postgres hands back — which can differ between the
# carrier-scoped and the global palette, and between two identical searches
# once the table has been vacuumed. Alphabetical rather than by relevance:
# it promises nothing the ranking cannot keep. The id tiebreak makes the
# order total, so equal names cannot shuffle between requests.
_DRIVER_SEARCH_ORDER = (Driver.last_name, Driver.first_name, Driver.id)
_VEHICLE_SEARCH_ORDER = (Vehicle.unit_number, Vehicle.id)


def _build_driver_result(
    driver: Driver, client_id: int, carrier_name: str | None = None
) -> SearchResultItem:
    """Build a SearchResultItem from a Driver instance."""
    title = f"{driver.first_name} {driver.last_name}"

    subtitle_parts = []
    if driver.license_number:
        subtitle_parts.append(f"CDL: {driver.license_number}")
    if driver.email:
        subtitle_parts.append(driver.email)
    subtitle = " | ".join(subtitle_parts) if subtitle_parts else None

    return SearchResultItem(
        entity_type="driver",
        id=driver.id,
        title=title,
        subtitle=subtitle,
        status=driver.status.value if driver.status else None,
        url=f"/carriers/{client_id}/drivers/{driver.id}",
        archived=driver.status == DriverStatus.archived,
        carrier_id=client_id,
        carrier_name=carrier_name,
        email=driver.email,
        phone=driver.phone,
    )


def _build_vehicle_result(
    vehicle: Vehicle, client_id: int, carrier_name: str | None = None
) -> SearchResultItem:
    """Build a SearchResultItem from a Vehicle instance."""
    year_make_model_parts = []
    if vehicle.year:
        year_make_model_parts.append(str(vehicle.year))
    if vehicle.make:
        year_make_model_parts.append(vehicle.make)
    if vehicle.model:
        year_make_model_parts.append(vehicle.model)

    if year_make_model_parts:
        title = f"{vehicle.unit_number} | {' '.join(year_make_model_parts)}"
    else:
        title = vehicle.unit_number

    subtitle_parts = []
    if vehicle.vin:
        subtitle_parts.append(f"VIN: {vehicle.vin}")
    if vehicle.license_plate:
        subtitle_parts.append(f"Plate: {vehicle.license_plate}")
    subtitle = " | ".join(subtitle_parts) if subtitle_parts else None

    return SearchResultItem(
        entity_type="vehicle",
        id=vehicle.id,
        title=title,
        subtitle=subtitle,
        status=vehicle.status.value if vehicle.status else None,
        url=f"/carriers/{client_id}/vehicles/{vehicle.id}",
        archived=vehicle.archived_at is not None,
        carrier_id=client_id,
        carrier_name=carrier_name,
    )


@dataclass(frozen=True)
class _ActionSpec:
    """Static definition of a command-palette quick-action.

    The backend owns *which* actions surface (keyword match + permission
    gate) and their carrier context; the frontend owns routing — it maps the
    returned ``id`` (+ ``carrier_id``) to a concrete route.

    Scope semantics:

    * ``"carrier"``  — requires an active ``carrier_id``; skipped otherwise.
      Emitted carrying that ``carrier_id``.
    * ``"global"``   — app-wide (e.g. inbox); emitted with no ``carrier_id``.
    * ``"adaptive"`` — surfaces in both contexts. Emitted with ``carrier_id``
      when there is an active carrier (and the caller holds ``permission_key``
      if set); otherwise emitted with no ``carrier_id`` so the frontend routes
      to the global variant.

    ``permission_key`` is the carrier-tier RBAC key required for the action to
    surface in carrier context; ``None`` means "any user with carrier access".
    """

    id: str
    title: str
    subtitle: str | None
    icon: str | None
    keywords: tuple[str, ...]
    scope: Literal["carrier", "global", "adaptive"]
    permission_key: str | None


_ACTION_REGISTRY: tuple[_ActionSpec, ...] = (
    _ActionSpec(
        id="open_tasks",
        title="Open tasks",
        subtitle="Go to the tasks page",
        icon="ListChecks",
        keywords=("tasks", "open tasks", "view tasks"),
        scope="adaptive",
        permission_key=None,
    ),
    _ActionSpec(
        id="create_task",
        title="Create a task",
        subtitle="Open the new-task form",
        icon="Plus",
        keywords=("create task", "new task", "add task"),
        scope="carrier",
        permission_key="tasks.create",
    ),
    _ActionSpec(
        id="add_driver",
        title="Add a driver",
        subtitle="Open the new-driver form",
        icon="UserPlus",
        keywords=("add driver", "new driver", "create driver"),
        scope="carrier",
        permission_key="drivers.create",
    ),
    _ActionSpec(
        id="add_candidate",
        title="Add a candidate",
        subtitle="Open the new-candidate form",
        icon="UserPlus",
        keywords=("add candidate", "new candidate", "hire", "hiring", "applicant"),
        scope="carrier",
        permission_key="hiring.manage",
    ),
    _ActionSpec(
        id="open_inbox",
        title="Open inbox",
        subtitle="Go to the unified inbox",
        icon="Inbox",
        keywords=("inbox", "open inbox", "messages"),
        scope="global",
        permission_key=None,
    ),
    _ActionSpec(
        id="add_insurance_contact",
        title="Add insurance contact",
        subtitle="Open the new insurance contact form",
        icon="Plus",
        keywords=(
            "insurance",
            "add insurance",
            "insurance contact",
            "new insurance",
        ),
        scope="carrier",
        permission_key="settings.manage",
    ),
    _ActionSpec(
        id="new_incident",
        title="New incident",
        subtitle="Open the new incident form",
        icon="AlertTriangle",
        keywords=("incident", "new incident", "create incident", "claim"),
        scope="carrier",
        permission_key="incidents.manage",
    ),
    _ActionSpec(
        id="create_automation",
        title="Create automation",
        subtitle="Open the new automation form",
        icon="Zap",
        keywords=("automation", "create automation", "new automation"),
        scope="carrier",
        permission_key="automations.manage",
    ),
    _ActionSpec(
        id="invite_team_member",
        title="Invite team member",
        subtitle="Open the invite-member dialog",
        icon="UserPlus",
        keywords=("invite", "team", "invite member", "invite team", "add member"),
        scope="carrier",
        permission_key="members.invite",
    ),
    _ActionSpec(
        id="add_truck",
        title="Add a truck",
        subtitle="Open the new tractor form",
        icon="Truck",
        keywords=("truck", "tractor", "add truck", "new truck", "add tractor"),
        scope="carrier",
        permission_key="fleet.manage",
    ),
    _ActionSpec(
        id="add_trailer",
        title="Add a trailer",
        subtitle="Open the new trailer form",
        icon="Container",
        keywords=("trailer", "add trailer", "new trailer"),
        scope="carrier",
        permission_key="fleet.manage",
    ),
)


async def _get_matching_actions(
    db: AsyncSession,
    user: User,
    query: str,
    carrier_id: int | None,
) -> list[ActionItem]:
    """Return the command-palette actions matching ``query`` for ``user``.

    Filters by (1) substring match against title + keywords and (2) per-action
    permission gate. Carrier-scoped actions are skipped when ``carrier_id`` is
    ``None``. Permission resolution uses the per-request RBAC cache, so
    repeated calls are cheap.
    """
    q_lower = query.lower().strip()
    if not q_lower:
        return []

    matches: list[ActionItem] = []
    for spec in _ACTION_REGISTRY:
        haystacks = (spec.title.lower(), *spec.keywords)
        if not any(q_lower in h for h in haystacks):
            continue

        if spec.scope == "carrier":
            if carrier_id is None:
                continue
            if spec.permission_key is not None:
                allowed = await has_carrier_permission(
                    db, user, carrier_id, spec.permission_key
                )
                if not allowed:
                    continue
            item_carrier_id: int | None = carrier_id
        elif spec.scope == "adaptive":
            # Emit with carrier context when there is an active carrier and
            # the caller holds the permission; otherwise emit without a
            # carrier so the frontend routes to the global variant.
            in_carrier_ctx = carrier_id is not None
            if in_carrier_ctx and spec.permission_key is not None:
                in_carrier_ctx = await has_carrier_permission(
                    db, user, carrier_id, spec.permission_key
                )
            item_carrier_id = carrier_id if in_carrier_ctx else None
        else:  # "global"
            item_carrier_id = None

        matches.append(
            ActionItem(
                id=spec.id,
                title=spec.title,
                subtitle=spec.subtitle,
                icon=spec.icon,
                carrier_id=item_carrier_id,
            )
        )

    return matches


@router.get(
    "/",
    response_model=SearchResponse,
    operation_id="search_carrier",
    openapi_extra=agent_brief(
        "Finds drivers and vehicles by name, phone, email, CDL, unit, VIN, plate or notes; archived too. Full lists: list_drivers, list_vehicles.",
        params={
            "type": "Search only 'driver' or only 'vehicle'; omit to search both.",
            "limit": "Max results per type (drivers, vehicles), 1-50, default 20.",
        },
    ),
)
async def search_carrier(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    q: Annotated[
        str,
        Query(min_length=2, max_length=200, description=PALETTE_SEARCH_DESCRIPTION),
    ],
    entity_type: Annotated[
        Literal["driver", "vehicle"] | None, Query(alias="type")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> SearchResponse:
    """Search across drivers and vehicles for a carrier.

    Returns typed results suitable for a command palette UI. Drivers are
    returned first, then vehicles. Each entity type is independently limited
    by the ``limit`` parameter. All statuses are included — archived entities
    are also returned.

    No carrier-tier permission gate — any authenticated user with carrier
    access (via ``ClientDep``) can search. This is intentional: the search
    palette is a navigation aid, not a privileged operation.
    """
    results: list[SearchResultItem] = []

    # --- Driver search ---
    if entity_type in (None, "driver"):
        driver_stmt = (
            select(Driver)
            .where(Driver.client_id == client.id)
            .where(or_(*_driver_search_conditions(q)))
            .order_by(*_DRIVER_SEARCH_ORDER)
            .limit(limit)
        )
        driver_rows = await db.exec(driver_stmt)
        drivers = driver_rows.all()
        for driver in drivers:
            results.append(
                _build_driver_result(driver, client.id, carrier_name=client.name)
            )

    # --- Vehicle search ---
    if entity_type in (None, "vehicle"):
        vehicle_stmt = (
            select(Vehicle)
            .where(Vehicle.client_id == client.id)
            .where(or_(*_vehicle_search_conditions(q)))
            .order_by(*_VEHICLE_SEARCH_ORDER)
            .limit(limit)
        )
        vehicle_rows = await db.exec(vehicle_stmt)
        vehicles = vehicle_rows.all()
        for vehicle in vehicles:
            results.append(
                _build_vehicle_result(vehicle, client.id, carrier_name=client.name)
            )

    actions = await _get_matching_actions(db, current_user, q, client.id)

    logger.info(
        "carrier_search",
        client_id=client.id,
        query=_loggable_query(q),
        entity_type=entity_type,
        result_count=len(results),
        action_count=len(actions),
    )

    return SearchResponse(
        results=results,
        actions=actions,
        query=q,
        count=len(results),
    )


@global_router.get("/", response_model=SearchResponse, operation_id="search_global")
async def search_global(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_ids: CarrierScope,
    q: Annotated[
        str,
        Query(min_length=2, max_length=200, description=PALETTE_SEARCH_DESCRIPTION),
    ],
    entity_type: Annotated[
        Literal["driver", "vehicle"] | None, Query(alias="type")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    carrier_id: Annotated[int | None, Query(ge=1)] = None,
) -> SearchResponse:
    """Search across drivers and vehicles for all carriers the user belongs to.

    Returns typed results suitable for a command palette UI. Each result
    includes ``carrier_id`` and ``carrier_name`` so the caller can display
    which carrier each result belongs to.

    Drivers are returned before vehicles. Each entity type is independently
    limited by the ``limit`` parameter. All statuses are included — archived
    entities are also returned.

    No explicit permission gate is needed — ``CarrierScope`` already restricts
    results to the carrier IDs the current user is a member of. A user with
    zero carrier memberships receives an empty response.

    .. note::

        System admins (``super_admin`` / ``admin``) with no explicit carrier
        memberships receive an empty result — ``CarrierScope`` does **not**
        bypass the membership check.  Use the per-carrier endpoint
        (``GET /carriers/{client_id}/search``) for admin-scoped queries.
    """
    # Only honor ``carrier_id`` if the caller is actually a member of it — this
    # prevents probing permissions on carriers the user does not belong to.
    effective_carrier_id = (
        carrier_id if carrier_id is not None and carrier_id in carrier_ids else None
    )

    if not carrier_ids:
        actions = await _get_matching_actions(db, current_user, q, effective_carrier_id)
        logger.info(
            "global_search_no_carriers",
            user_id=current_user.id,
            query=_loggable_query(q),
            action_count=len(actions),
        )
        return SearchResponse(results=[], actions=actions, query=q, count=0)

    # Fetch carrier names once so we can annotate each result.
    carrier_stmt = select(Client).where(Client.id.in_(carrier_ids))
    carrier_rows = await db.exec(carrier_stmt)
    carrier_map: dict[int, str] = {c.id: c.name for c in carrier_rows.all()}

    results: list[SearchResultItem] = []

    # --- Driver search across all accessible carriers ---
    if entity_type in (None, "driver"):
        driver_stmt = (
            select(Driver)
            .where(Driver.client_id.in_(carrier_ids))
            .where(or_(*_driver_search_conditions(q)))
            .order_by(*_DRIVER_SEARCH_ORDER)
            .limit(limit)
        )
        driver_rows = await db.exec(driver_stmt)
        for driver in driver_rows.all():
            results.append(
                _build_driver_result(
                    driver,
                    driver.client_id,
                    carrier_name=carrier_map.get(driver.client_id),
                )
            )

    # --- Vehicle search across all accessible carriers ---
    if entity_type in (None, "vehicle"):
        vehicle_stmt = (
            select(Vehicle)
            .where(Vehicle.client_id.in_(carrier_ids))
            .where(or_(*_vehicle_search_conditions(q)))
            .order_by(*_VEHICLE_SEARCH_ORDER)
            .limit(limit)
        )
        vehicle_rows = await db.exec(vehicle_stmt)
        for vehicle in vehicle_rows.all():
            results.append(
                _build_vehicle_result(
                    vehicle,
                    vehicle.client_id,
                    carrier_name=carrier_map.get(vehicle.client_id),
                )
            )

    actions = await _get_matching_actions(db, current_user, q, effective_carrier_id)

    logger.info(
        "global_search",
        user_id=current_user.id,
        carrier_count=len(carrier_ids),
        query=_loggable_query(q),
        entity_type=entity_type,
        result_count=len(results),
        action_count=len(actions),
    )

    return SearchResponse(
        results=results,
        actions=actions,
        query=q,
        count=len(results),
    )
