"""Carriers router — canonical RBAC v2 endpoints (RBV2.4, cleaned up RBV2.7).

Mounted at:
- ``/api/v1/carriers``  — sole canonical path (RBV2.7: BC ``/clients`` shim removed)

Handler functions use ``carrier_id`` path parameters. Service-layer kwargs
still use ``client_id=`` naming (DB column rename deferred to RBV2.8).
"""

import asyncio
from typing import Any

import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Path,
    Query,
    status,
)
from fleetmule_core.constants.required_documents import (
    get_configured_required_documents,
    new_carrier_settings,
)
from fleetmule_core.exceptions import Conflict
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import (
    CarrierLifecycleStatus,
    UserClientMembership,
    carrier_status,
)
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    Vehicle,
    VehicleStatus,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac import carrier_ownership_service
from fleetmule_core.rbac.carrier_role_admin_service import (
    create_custom_carrier_role,
    delete_custom_carrier_role,
    list_carrier_permission_catalog,
    list_carrier_roles,
    update_custom_carrier_role,
)
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
    expand_with_legacy_aliases,
    get_carrier_permissions_for,
    list_carrier_members,
    revoke_carrier_role,
)
from fleetmule_core.rbac.errors import (
    PermissionDenied,
    RoleConflict,
    RoleInUse,
    RoleNotFound,
)
from fleetmule_core.services import audit_service, carrier_lifecycle_service
from fleetmule_core.services.client_service import list_clients_for_user
from fleetmule_core.services.compliance_service import (
    system_automations_pausable,
)
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import col, select

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    CarrierDep,
    CurrentUser,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.core.security import generate_password, get_password_hash
from src.db.crud.user import find_user_by_email
from src.deps.rbac import (
    MOLLY_SERVICE_ROLE,
    require_carrier_permission,
    require_system_permission,
)
from src.schemas.carrier import (
    CarrierClosedRead,
    CarrierCreate,
    CarrierMemberAssignRole,
    CarrierMemberInvite,
    CarrierMemberRead,
    CarrierPermissionRead,
    CarrierRead,
    CarrierRoleCreate,
    CarrierRoleRead,
    CarrierRoleUpdate,
    CarrierTransferOwnership,
    OwnerSummary,
)
from src.schemas.client import (
    DEFAULT_ENGAGEMENT_LEVEL,
    DEFAULT_READ_ALL_MESSAGES,
    MAX_ENGAGEMENT_LEVEL,
    MIN_ENGAGEMENT_LEVEL,
    AssistantSettings,
    ClientSettingsRead,
    ClientSettingsUpdate,
    ClientUpdate,
    DefaultProvidersSettings,
    DriverScoreWeights,
    HiringPipelineSettings,
    InsuranceNotificationSettings,
    RequiredDocumentsSettings,
    TelegramBotSettings,
)
from src.services.system_automations import seed_system_automations
from src.utils.telegram_link import telegram_link_fields

log = structlog.get_logger()

router = APIRouter()

# The single-owner role name — assigning/revoking it directly through the
# member-management endpoints is blocked at the core layer (RBV2.9); this
# module maps that specific rejection to a clean 400 pointing callers at the
# dedicated transfer endpoint instead of a raw 403.
_OWNER_ROLE_NAME = "carrier_owner"
_MOLLY_ROLE_ASSIGN_MESSAGE = (
    "molly_agent is the assistant's own service role and cannot be assigned "
    "to a person."
)
_SERVICE_ACCOUNT_ROLES_MESSAGE = (
    "That is the assistant's service account. Its access follows Molly's agent "
    "settings and cannot be changed here."
)
_OWNER_ROLE_ASSIGN_MESSAGE = (
    "The Owner role can't be assigned here. Use “Transfer Ownership” in "
    "the carrier's Advanced settings to change who owns this carrier."
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_telegram_bot_settings(raw: dict) -> dict:
    """``fleetmule-core``'s telegram-bot resolver, with a pin-window fallback.

    The resolver lands in a core release later than the pin this ships against,
    and until it does there is nothing to call. The fallback hands the stored
    block through and lets ``TelegramBotSettings`` fill the default in — the
    same constant reached the same way — so for every value the settings
    endpoint can store, the switch reads alike either side of the bump.

    What it does not carry is the resolver's reading of a value that is not a
    boolean, which only a writer bypassing that endpoint can leave behind:
    ``model_validate`` coerces ``0`` and ``"false"`` to ``False`` and raises on
    what it cannot coerce, where the resolver reads either as unset. That is
    today's behaviour, held for the length of the window. The bump settles it
    and retires this function; call core's resolver from the import block below
    instead.
    """
    try:
        from fleetmule_core.services.telegram_bot_settings import (
            resolve_telegram_bot_settings,
        )
    except ModuleNotFoundError:
        block = raw.get("telegram_bot")
        resolved = dict(block) if isinstance(block, dict) else {}
        # The stored block, unvalidated: the level is read by the shim below.
        resolved.pop("engagement_level", None)
    else:
        resolved = dict(resolve_telegram_bot_settings(raw))
    if "engagement_level" not in resolved:
        _resolve_engagement_level_shim(raw, resolved)
    return resolved


def _resolve_engagement_level_shim(raw: dict, resolved: dict) -> None:
    """Core's ``engagement_level`` reading (ENG-1160), for a core that predates it.

    Same rule as ``resolve_telegram_bot_settings`` in the core release that
    carries the scale: a stored level in range wins; otherwise the switch
    decides, off being level 0. Retires with ``_resolve_telegram_bot_settings``.
    """
    block = raw.get("telegram_bot") if isinstance(raw, dict) else None
    level = block.get("engagement_level") if isinstance(block, dict) else None
    valid = (
        isinstance(level, int)
        and not isinstance(level, bool)
        and MIN_ENGAGEMENT_LEVEL <= level <= MAX_ENGAGEMENT_LEVEL
    )
    if not valid:
        read_all = resolved.get("read_all_messages", DEFAULT_READ_ALL_MESSAGES)
        level = MIN_ENGAGEMENT_LEVEL if read_all is False else DEFAULT_ENGAGEMENT_LEVEL
    resolved["engagement_level"] = level
    resolved["read_all_messages"] = level > MIN_ENGAGEMENT_LEVEL


def _telegram_bot_block_to_store(raw: dict, tb_update: dict) -> dict:
    """The ``telegram_bot`` block a PATCH stores, level and switch in step.

    ``engagement_level`` is the setting; ``read_all_messages`` is stored beside
    it as ``level > 0`` because a bot on a core release before the scale reads
    only the switch, and the two must not disagree while both are deployed.
    A body carrying only the switch (an older client, or Molly through the
    agent tool) maps onto the scale: off is level 0, and on keeps the level
    the carrier already had unless that was 0, which goes back to the default.
    An empty block stays empty — it resolves to the default, as it always has.
    """
    if "engagement_level" in tb_update:
        level = tb_update["engagement_level"]
    elif "read_all_messages" in tb_update:
        if not tb_update["read_all_messages"]:
            level = MIN_ENGAGEMENT_LEVEL
        else:
            current = _resolve_telegram_bot_settings(raw)["engagement_level"]
            level = (
                current if current > MIN_ENGAGEMENT_LEVEL else DEFAULT_ENGAGEMENT_LEVEL
            )
    else:
        return dict(tb_update)
    return {
        **tb_update,
        "engagement_level": level,
        "read_all_messages": level > MIN_ENGAGEMENT_LEVEL,
    }


def _merge_candidate_list(
    settings: dict, lists: dict, candidate: list[str] | None
) -> None:
    """Fold a deprecated ``candidate`` list into ``driver`` in *lists*.

    A candidate is a driver (ENG-947), so there is one list for both. A client
    built when there were two sends both: an addition to each, a removal from
    each. Merging what it sent for candidates into the driver list it sent —
    or, when it sent none, the carrier's current one — keeps either edit. A
    ``candidate`` key left in storage from before the migration goes too.
    """
    lists.pop("candidate", None)
    if not candidate:
        return
    driver = lists.get("driver")
    if driver is None:
        driver = get_configured_required_documents(
            {**settings, "required_documents": lists}
        )["driver"]
    lists["driver"] = [*driver, *(d for d in candidate if d not in driver)]


def _to_client_settings_read(raw: dict) -> ClientSettingsRead:
    """Parse carrier.settings JSON into the API response model."""
    from fleetmule_core.services.assistant_settings import resolve_assistant_settings
    from fleetmule_core.services.chains_season import resolve_chains_settings
    from fleetmule_core.services.permit_auto_enroll import (
        resolve_auto_enroll_settings,
    )
    from fleetmule_core.services.provider_defaults import resolve_default_providers

    rd = (
        RequiredDocumentsSettings.model_validate(raw["required_documents"])
        if "required_documents" in raw
        else None
    )
    hp = (
        HiringPipelineSettings.model_validate(raw["hiring_pipeline"])
        if "hiring_pipeline" in raw
        else None
    )
    ins = (
        InsuranceNotificationSettings.model_validate(raw["insurance_notification"])
        if "insurance_notification" in raw
        else None
    )
    dsw = (
        DriverScoreWeights.model_validate(raw["driver_score_weights"])
        if "driver_score_weights" in raw
        else None
    )
    # Always return effective defaults so the UI can render without null checks.
    resolved = resolve_default_providers(raw)
    dp = DefaultProvidersSettings.model_validate(resolved)
    asst = AssistantSettings.model_validate(resolve_assistant_settings(raw))
    # ENG-870: this answered null for a carrier that had never touched the
    # switch, and the UI's own default for that null said off while
    # ``admin_service.resolve_group`` — what the bot reads on every group
    # message — said on.
    tb = TelegramBotSettings.model_validate(_resolve_telegram_bot_settings(raw))
    # Winter chains resolves to a complete (disabled) config when unset, so the
    # settings form renders the same shape whether or not the carrier opted in.
    chains = resolve_chains_settings(raw)
    # Same reasoning as winter chains: resolve to a complete (disabled) config
    # so the settings form renders without null checks whether or not the
    # carrier has ever opened it.
    auto_enroll = resolve_auto_enroll_settings(raw)
    return ClientSettingsRead(
        required_documents=rd,
        telegram_bot=tb,
        hiring_pipeline=hp,
        hiring_requirements=raw.get("hiring_requirements"),
        insurance_notification=ins,
        driver_score_weights=dsw,
        default_providers=dp,
        assistant=asst,
        winter_chains=chains,
        permit_auto_enroll=auto_enroll,
    )


async def _build_carrier_read(db: AsyncSessionDep, carrier: Client) -> CarrierRead:
    """Build a CarrierRead with computed active driver/vehicle counts."""
    driver_count_stmt = (
        select(func.count())
        .select_from(Driver)
        .where(
            Driver.client_id == carrier.id,
            Driver.status == DriverStatus.active,
        )
    )
    vehicle_count_stmt = (
        select(func.count())
        .select_from(Vehicle)
        .where(
            Vehicle.client_id == carrier.id,
            Vehicle.status == VehicleStatus.active,
            Vehicle.archived_at.is_(None),
        )
    )

    active_drivers = (await db.execute(driver_count_stmt)).scalar_one()
    active_vehicles = (await db.execute(vehicle_count_stmt)).scalar_one()

    owner_summary = None
    if carrier.owner_id is not None:
        owner_user = await User.find(db, carrier.owner_id)
        if owner_user is not None:
            owner_summary = OwnerSummary(
                id=owner_user.id,
                email=owner_user.email,
                first_name=owner_user.first_name,
                last_name=owner_user.last_name,
            )

    return CarrierRead(
        **carrier.model_dump(),
        active_driver_count=active_drivers,
        active_vehicle_count=active_vehicles,
        owner=owner_summary,
        system_automations_pausable=system_automations_pausable(carrier),
    )


async def _build_carrier_read_bulk(
    db: AsyncSessionDep, carriers: list[Client]
) -> list[CarrierRead]:
    """Build CarrierRead items for a list of carriers using 2 GROUP BY queries.

    Instead of firing 2 COUNT queries per carrier (N+1 pattern), this helper
    fetches all driver and vehicle counts for the whole page in exactly 2
    aggregate queries, then assembles the results in Python.
    """
    if not carriers:
        return []

    carrier_ids = [c.id for c in carriers]

    driver_counts_stmt = (
        select(col(Driver.client_id), func.count().label("cnt"))
        .where(
            col(Driver.client_id).in_(carrier_ids),
            Driver.status == DriverStatus.active,
        )
        .group_by(col(Driver.client_id))
    )
    vehicle_counts_stmt = (
        select(col(Vehicle.client_id), func.count().label("cnt"))
        .where(
            col(Vehicle.client_id).in_(carrier_ids),
            Vehicle.status == VehicleStatus.active,
            Vehicle.archived_at.is_(None),
        )
        .group_by(col(Vehicle.client_id))
    )

    driver_rows = (await db.execute(driver_counts_stmt)).all()
    vehicle_rows = (await db.execute(vehicle_counts_stmt)).all()

    driver_counts: dict[int, int] = {row[0]: row[1] for row in driver_rows}
    vehicle_counts: dict[int, int] = {row[0]: row[1] for row in vehicle_rows}

    # Batch-fetch owner summaries in a single query (avoids N+1).
    owner_ids = {c.owner_id for c in carriers if c.owner_id is not None}
    owner_by_id: dict[int, User] = {}
    if owner_ids:
        owner_rows = (
            await db.execute(select(User).where(col(User.id).in_(owner_ids)))
        ).scalars()
        owner_by_id = {u.id: u for u in owner_rows}

    def _owner_summary(carrier_id: int | None) -> OwnerSummary | None:
        owner_user = owner_by_id.get(carrier_id) if carrier_id is not None else None
        if owner_user is None:
            return None
        return OwnerSummary(
            id=owner_user.id,
            email=owner_user.email,
            first_name=owner_user.first_name,
            last_name=owner_user.last_name,
        )

    return [
        CarrierRead(
            **c.model_dump(),
            active_driver_count=driver_counts.get(c.id, 0),
            active_vehicle_count=vehicle_counts.get(c.id, 0),
            owner=_owner_summary(c.owner_id),
            system_automations_pausable=system_automations_pausable(c),
        )
        for c in carriers
    ]


# ---------------------------------------------------------------------------
# Carrier CRUD
# ---------------------------------------------------------------------------


@router.get(
    "/",
    response_model=FleetPage[CarrierRead],
    tags=["agent:settings", "agent:hiring"],
    operation_id="list_carriers",
    openapi_extra=agent_brief(
        "Lists carriers the user belongs to (USDOT/MC, counts). Membership is not access from every chat: a Telegram DM reaches only carriers that allowed it.",
        params={
            "search": "Case-insensitive text matched against the carrier name or USDOT number.",
            "size": "Rows per page, 1-100 (default 50). Ask for the next page with page.",
        },
    ),
)
async def list_carriers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    sort: SortParams = Depends(),
    search: str | None = Query(None, max_length=200),
) -> Any:
    """List carriers visible to the current user.

    All users — including ``super_admin`` and ``admin`` — see only carriers
    they hold a ``user_carrier_roles`` row for.  There is no admin bypass —
    admins must have explicit carrier membership to see a carrier.
    """
    stmt = list_clients_for_user(current_user, search=search)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Client.created_at,
            "name": Client.name,
            "usdot_number": Client.usdot_number,
            "authority_status": Client.authority_status,
            "driver_count": Client.driver_count,
            "vehicle_count": Client.vehicle_count,
        },
        default_column=Client.created_at,
    )

    async def transform(items: list) -> list:
        return await _build_carrier_read_bulk(db, items)

    try:
        return await paginate(db, stmt, transformer=transform)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("list_carriers_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load carriers",
        ) from exc


def _duplicate_detail(label: str, value: str, *, closed: bool = False) -> str:
    if closed:
        # A closed carrier keeps its number (the unique index covers
        # soft-deleted rows) and can never be joined, so "ask to be
        # added" would be a dead end.
        return (
            f"{label} {value} belongs to a carrier that has been closed on "
            "Fleetmule. Contact support to reopen it or release the number."
        )
    return (
        f"{label} {value} is already registered to another carrier on "
        "Fleetmule. Check the number for a typo, or ask an administrator "
        "to add you to the existing carrier."
    )


@router.post(
    "/",
    response_model=CarrierRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_system_permission("system.carriers.create"))],
    operation_id="create_carrier",
)
async def create_carrier(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_in: CarrierCreate,
) -> Any:
    """Create a new carrier and auto-assign the creator as carrier_owner.

    The entire operation is a single atomic transaction: if any step after the
    initial carrier insert fails (role assignment, membership, compliance tasks),
    the carrier row is rolled back and no orphan is left in the DB.
    """

    # Pre-flight uniqueness checks. USDOT is uniquely indexed at the DB level
    # (``ix_carriers_usdot_number``); without an explicit check Postgres
    # raises ``IntegrityError`` inside ``db.flush()`` which bubbles up as an
    # opaque 500. MC has no unique index, so this check is the only thing
    # keeping MC numbers unique — best-effort, a race can still slip past it.
    #
    # The 409 names the field that collided and echoes the value the caller
    # just submitted, so the message is actionable without a support ticket.
    # That trade is deliberate, and it reverses bd8c6c6's generic message: it
    # *does* make this route an oracle for "is this USDOT/MC registered on
    # Fleetmule". ``system.carriers.create`` is granted to every system role
    # down to ``user`` (see research.py), so any authenticated account can ask.
    # What leaks is platform membership, not the FMCSA registry fact. We accept
    # that for the UX, and still do not name the carrier holding the number —
    # carrier visibility is membership-scoped (see ``list_carriers``) and the
    # caller may hold no role on it.

    usdot = (carrier_in.usdot_number or "").strip()
    mc = (carrier_in.mc_number or "").strip() if carrier_in.mc_number else ""
    if usdot:
        existing = await _find_number_holder(db, Client.usdot_number, usdot)
        if existing:
            log.warning(
                "carrier_create_conflict",
                field="usdot_number",
                value=usdot,
                user_id=current_user.id,
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=_duplicate_detail(
                    "USDOT number", usdot, closed=existing.deleted_at is not None
                ),
            )
    if mc:
        existing_mc = await _find_number_holder(db, Client.mc_number, mc)
        if existing_mc:
            log.warning(
                "carrier_create_conflict",
                field="mc_number",
                value=mc,
                user_id=current_user.id,
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=_duplicate_detail(
                    "MC number", mc, closed=existing_mc.deleted_at is not None
                ),
            )

    # Use db.add + db.flush so carrier.id is populated without committing.
    # ``new_carrier_settings`` pins the carrier to the current required-documents
    # baseline; carriers created before it keep resolving the legacy lists.
    carrier = Client(**carrier_in.model_dump(), settings=new_carrier_settings())
    db.add(carrier)
    # Read before the flush: the rollback below expires every loaded object,
    # and reloading current_user from inside the except fails under asyncio.
    user_id = current_user.id
    try:
        await db.flush()  # populates carrier.id without committing
    except IntegrityError as exc:
        # Race-condition safety net — if two requests slip past the pre-check
        # above between the SELECT and the INSERT, Postgres still rejects the
        # duplicate. Translate the low-level DB error into the same 409 so the
        # UI doesn't see a 500, naming USDOT when it is the index violated.
        await db.rollback()
        log.warning(
            "carrier_create_integrity_error",
            error=str(getattr(exc, "orig", exc)),
            user_id=user_id,
        )
        if _is_usdot_violation(exc):
            detail = _duplicate_detail("USDOT number", usdot)
        else:
            detail = (
                "Couldn't create this carrier — one of its details is already "
                "in use by another carrier. Please contact your administrator."
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=detail,
        ) from exc

    # Auto-assign the creating user as carrier_owner (idempotent).
    # Runs in the same uncommitted transaction — any failure rolls back carrier.
    await auto_assign_carrier_owner(db, user=current_user, carrier=carrier)

    # Seed the single billing owner (RBV2.9 — single-carrier-owner). Set the
    # attribute directly rather than calling
    # ``carrier_ownership_service.set_initial_owner`` — that helper commits
    # internally (via ``Carrier.save()``), which would break the atomicity of
    # this transaction. The final ``db.commit()`` below persists it together
    # with everything else.
    carrier.owner_id = current_user.id

    # Also create legacy membership row for backward compat with ClientDep.
    membership = UserClientMembership(
        user_id=current_user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    db.add(membership)

    # Seed system automations for the new carrier (idempotent).
    await seed_system_automations(
        db, carrier.id, pausable=system_automations_pausable(carrier)
    )

    from src.services.permit_credential_service import ensure_permit_portal_credentials

    try:
        await ensure_permit_portal_credentials(db, carrier.id)
    except Exception:
        log.warning(
            "permit_credential_seeding_failed",
            client_id=carrier.id,
            exc_info=True,
        )

    # Single commit — if anything above raised, the exception propagates and
    # FastAPI's session teardown rolls back the transaction automatically.
    await db.commit()
    await db.refresh(carrier)

    # Give the carrier its owner's default permit card. Deliberately after the
    # commit: this writes (and commits) its own row, and it must not enlarge the
    # atomic block above. A failure here is recoverable — the carrier simply has
    # no assignment until the owner's next card add backfills it — so it never
    # fails carrier creation.
    try:
        from fleetmule_core.services.billing import card_service

        await card_service.ensure_carrier_permit_card(db, carrier.id)
    except Exception:
        log.warning(
            "permit_card_default_assign_failed", client_id=carrier.id, exc_info=True
        )

    return await _build_carrier_read(db, carrier)


@router.get(
    "/{carrier_id}",
    response_model=CarrierRead,
    tags=["agent:settings"],
    operation_id="get_carrier",
    openapi_extra=agent_brief(
        "Returns one carrier's company profile: name, USDOT/MC, address, authority status, owner, active counts and raw settings. Typed settings: get_carrier_settings.",
        params={"carrier_id": "Id of the carrier (the current carrier)."},
    ),
)
async def get_carrier(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
) -> Any:
    """Get carrier detail. Verifies access (membership or admin)."""
    try:
        return await _build_carrier_read(db, carrier)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("get_carrier_failed", carrier_id=carrier.id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load carrier",
        ) from exc


@router.patch(
    "/{carrier_id}",
    response_model=CarrierRead,
    dependencies=[Depends(require_carrier_permission("carriers.edit"))],
    tags=["agent:settings"],
    operation_id="update_carrier",
    openapi_extra=agent_action(
        "update_settings",
        brief="Edits the carrier-wide company profile (name, USDOT/MC, address, phone, authority status) for everyone; sends nothing. Settings blocks: update_carrier_settings.",
        params={
            "carrier_id": "Id of the carrier (the current carrier).",
            "name": "Company legal or trade name.",
            "usdot_number": "USDOT number, digits only. Changing it repoints this carrier's FMCSA lookups; it must be unique.",
            "mc_number": "Motor carrier (MC) docket number, e.g. 'MC123456'.",
            "address": "Street address of the carrier's main office.",
            "city": "City of the main office.",
            "state": "State of the main office, two-letter code, e.g. 'TX'.",
            "zip_code": "ZIP code of the main office.",
            "phone": "Main office phone number, up to 32 characters.",
            "authority_status": "Operating authority status: active, pending or inactive.",
            "driver_count": "Declared number of drivers on the carrier profile; not the live active count.",
            "vehicle_count": "Declared number of vehicles on the carrier profile; not the live active count.",
        },
    ),
)
async def update_carrier(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_update: ClientUpdate,
    carrier: CarrierDep,
) -> Any:
    """Update a carrier."""
    previous_usdot = (carrier.usdot_number or "").strip()
    update_data = carrier_update.model_dump(exclude_unset=True)
    # Create's check, for a number being changed: USDOT is unique, so a taken
    # one was the index's IntegrityError as a 500, and MC is held unique by
    # create alone. A number left as it was is not re-checked — the form
    # re-sends every field, and carriers that already share an MC must stay
    # editable.
    for field, column, label in (
        ("usdot_number", Client.usdot_number, "USDOT number"),
        ("mc_number", Client.mc_number, "MC number"),
    ):
        value = (update_data.get(field) or "").strip()
        if not value or value == (getattr(carrier, field) or "").strip():
            continue
        holder = await _find_number_holder(db, column, value)
        if holder and holder.id != carrier.id:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=_duplicate_detail(
                    label, value, closed=holder.deleted_at is not None
                ),
            )
    for field, value in update_data.items():
        setattr(carrier, field, value)

    await carrier.save(db)

    await seed_system_automations(
        db, carrier.id, pausable=system_automations_pausable(carrier)
    )
    await db.commit()

    new_usdot = (carrier.usdot_number or "").strip()
    if previous_usdot != new_usdot:
        from src.api.v1.endpoints.compliance import invalidate_basics_caches

        invalidate_basics_caches(previous_usdot, new_usdot)

    return await _build_carrier_read(db, carrier)


async def _find_number_holder(db: AsyncSessionDep, column, value: str):
    """Return ``(id, deleted_at)`` of the carrier holding *value*, closed or not."""
    return (
        await db.execute(select(Client.id, Client.deleted_at).where(column == value))
    ).first()


#: Postgres names the violated index; SQLite (the test DB) names the column.
_USDOT_UNIQUE_INDEX = "ix_carriers_usdot_number"
_USDOT_SQLITE_MESSAGE = "UNIQUE constraint failed: carriers.usdot_number"


def _is_usdot_violation(exc: IntegrityError) -> bool:
    """Whether *exc* is the USDOT unique index and not some other constraint.

    Matches the constraint name asyncpg reports, not a substring of the error
    text, so a rename of the index fails ``test_carriers_router`` rather than
    silently degrading to the generic message.
    """
    orig = getattr(exc, "orig", None)
    # SQLAlchemy's asyncpg adapter chains the driver's own exception.
    driver_exc = getattr(orig, "__cause__", None) or orig
    constraint = getattr(driver_exc, "constraint_name", None)
    if constraint is not None:
        return constraint == _USDOT_UNIQUE_INDEX
    return _USDOT_SQLITE_MESSAGE in str(orig)


async def _get_carrier_for_closing(
    db: AsyncSessionDep,
    current_user: User,
    carrier_id: int,
    *,
    action: str,
    closable: tuple[CarrierLifecycleStatus, ...],
) -> Client:
    """Fetch a carrier the caller may archive or delete, or raise 404/403.

    A carrier whose status is not in *closable* is answered 404, like one that
    never existed. ``system.carriers.delete`` alone is not enough: only
    platform staff or the carrier's owner (by ``owner_id`` or the
    ``carrier_owner`` role) may close a carrier.
    """
    carrier = await Client.find(db, carrier_id)
    if carrier is None or carrier_status(carrier) not in closable:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Carrier not found"
        )

    is_platform_staff = current_user.role in (
        SystemRoleEnum.super_admin,
        SystemRoleEnum.admin,
    )
    is_owner_by_id = carrier.owner_id == current_user.id
    owner_role_result = await db.exec(
        select(UserCarrierRole)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .where(
            UserCarrierRole.user_id == current_user.id,
            UserCarrierRole.carrier_id == carrier_id,
            CarrierRole.name == "carrier_owner",
        )
        .limit(1)
    )
    is_owner_by_role = owner_role_result.first() is not None
    if not (is_platform_staff or is_owner_by_id or is_owner_by_role):
        log.warning(
            f"carrier_{action}_denied", carrier_id=carrier_id, user_id=current_user.id
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Only the carrier owner can {action} this carrier",
        )
    return carrier


@router.post(
    "/{carrier_id}/archive",
    response_model=CarrierClosedRead,
    dependencies=[Depends(require_system_permission("system.carriers.delete"))],
    operation_id="archive_carrier",
)
async def archive_carrier(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_id: int,
) -> CarrierClosedRead:
    """Archive a carrier, deactivate its stranded members, tear down billing.

    To the rest of the platform an archived carrier is gone exactly as a
    deleted one is (``deleted_at`` is set; see ``Carrier.deleted_at``); only
    the admin carrier list tells them apart. Members with no role on another
    live carrier are deactivated, except ``super_admin``/``admin`` accounts —
    the caller included, which the response reports so the client can sign
    them out. Same permission rule and billing teardown as
    :func:`delete_carrier`.
    """
    carrier = await _get_carrier_for_closing(
        db,
        current_user,
        carrier_id,
        action="archive",
        closable=(CarrierLifecycleStatus.active,),
    )
    owner_id = carrier.owner_id
    await _end_subscription_with_last_carrier(
        db, carrier_id=carrier_id, owner_id=owner_id
    )
    await _disable_scheduled_tasks_on_delete(db, carrier_id=carrier_id)
    deactivated = await carrier_lifecycle_service.archive_carrier(db, carrier)
    # Commits the close with its entry, which names who lost access by it.
    await audit_service.record(
        db,
        actor=current_user,
        action="carrier.archived",
        target_type="carrier",
        target_id=carrier_id,
        metadata={"deactivated_user_ids": deactivated},
        client_id=carrier_id,
    )
    log.info(
        "carrier_archived",
        carrier_id=carrier_id,
        user_id=current_user.id,
        deactivated_user_ids=deactivated,
    )

    await _teardown_billing_on_delete(db, carrier_id=carrier_id, owner_id=owner_id)
    return _closed_read(deactivated, current_user)


def _closed_read(deactivated: list[int], current_user: User) -> CarrierClosedRead:
    return CarrierClosedRead(
        deactivated_user_ids=deactivated,
        caller_deactivated=current_user.id in deactivated,
    )


@router.delete(
    "/{carrier_id}",
    response_model=CarrierClosedRead,
    dependencies=[Depends(require_system_permission("system.carriers.delete"))],
    operation_id="delete_carrier",
)
async def delete_carrier(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_id: int,
) -> CarrierClosedRead:
    """Soft-delete a carrier by setting deleted_at, then tear down billing.

    The carrier row and all linked data (drivers, documents, etc.) are
    retained in the database.  Subsequent lookups treat the carrier as
    non-existent (404).  An archived carrier can be deleted too, which moves
    it from archived to deleted.

    Members with no role on another live carrier are deactivated, except
    ``super_admin``/``admin`` accounts and service accounts — the caller
    included, so a carrier owner deleting their only carrier closes their own
    account. This is new: before archiving existed, DELETE deactivated nobody.
    The response lists who was deactivated and whether the caller was.

    If this is the owner's **last** active carrier, their subscription is set
    to cancel at period end *before* anything is written, so they stop being
    charged for a platform they no longer use; when Stripe refuses, nothing
    is deleted (502). Afterwards, best-effort, the orphaned permit-card
    assignment is removed. The prepaid balance is intentionally left intact
    (surfaced/refunded separately).
    """
    carrier = await _get_carrier_for_closing(
        db,
        current_user,
        carrier_id,
        action="delete",
        closable=(CarrierLifecycleStatus.active, CarrierLifecycleStatus.archived),
    )
    owner_id = carrier.owner_id
    await _end_subscription_with_last_carrier(
        db, carrier_id=carrier_id, owner_id=owner_id
    )
    await _disable_scheduled_tasks_on_delete(db, carrier_id=carrier_id)
    deactivated = await carrier_lifecycle_service.delete_carrier(db, carrier)
    # Commits the close with its entry, which names who lost access by it.
    await audit_service.record(
        db,
        actor=current_user,
        action="carrier.deleted",
        target_type="carrier",
        target_id=carrier_id,
        metadata={"deactivated_user_ids": deactivated},
        client_id=carrier_id,
    )
    log.info(
        "carrier_deleted",
        carrier_id=carrier_id,
        user_id=current_user.id,
        deactivated_user_ids=deactivated,
    )

    await _teardown_billing_on_delete(db, carrier_id=carrier_id, owner_id=owner_id)
    return _closed_read(deactivated, current_user)


async def _disable_scheduled_tasks_on_delete(
    db: AsyncSessionDep, *, carrier_id: int
) -> None:
    """Disable every active scheduled automation for a carrier being soft-deleted.

    Flushed (not committed) here — the caller's ``db.commit()`` commits it
    in the same transaction as the ``deleted_at`` write, so a carrier can never
    end up soft-deleted with its automations still active (unlike billing
    teardown below, which is intentionally best-effort/separate).
    """
    from fleetmule_core.models.scheduled_task import ScheduledTask, ScheduledTaskStatus
    from sqlalchemy import update as sa_update

    await db.execute(
        sa_update(ScheduledTask)
        .where(
            ScheduledTask.client_id == carrier_id,
            ScheduledTask.status == ScheduledTaskStatus.active,
        )
        .values(status=ScheduledTaskStatus.disabled)
    )
    await db.flush()


async def _end_subscription_with_last_carrier(
    db: AsyncSessionDep, *, carrier_id: int, owner_id: int | None
) -> None:
    """Set the owner's subscription to cancel when this is their last carrier.

    Runs before the archive or delete writes anything. It used to run after
    the commit and only log a failure, and the owner, deactivated by the same
    request, could no longer cancel it themselves: the card kept being
    charged. Now a Stripe refusal is a 502 and nothing is closed. If Stripe
    cancels and the close then fails, the subscription still ends at period
    end, which the owner can undo; a closed carrier that keeps billing could
    not be.
    """
    from fleetmule_core.integrations.stripe import get_stripe_service
    from fleetmule_core.services.billing import balance_service, subscription_service

    if owner_id is None:
        return
    owned = await balance_service.list_owned_carrier_ids(db, owner_id)
    if any(cid != carrier_id for cid in owned):
        return

    sub = await subscription_service.get_subscription(db, owner_id)
    if sub is None or not sub.stripe_subscription_id or sub.cancel_at_period_end:
        return

    stripe_svc = get_stripe_service()
    if not stripe_svc.configured:
        log.warning(
            "carrier_delete_subscription_cancel_skipped_no_stripe",
            owner_id=owner_id,
            carrier_id=carrier_id,
        )
        return

    stripe_subscription_id = sub.stripe_subscription_id
    try:
        await asyncio.to_thread(
            lambda: stripe_svc.cancel_subscription(
                stripe_subscription_id, at_period_end=True
            )
        )
    except Exception as exc:  # noqa: BLE001
        log.exception(
            "carrier_delete_subscription_cancel_failed",
            owner_id=owner_id,
            carrier_id=carrier_id,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                "Could not cancel the owner's subscription at Stripe, so nothing "
                "was closed. Try again."
            ),
        ) from exc

    sub.cancel_at_period_end = True
    await sub.save(db)
    log.info(
        "carrier_delete_subscription_cancelled",
        owner_id=owner_id,
        carrier_id=carrier_id,
        stripe_subscription_id=stripe_subscription_id,
    )


async def _teardown_billing_on_delete(
    db: AsyncSessionDep, *, carrier_id: int, owner_id: int | None
) -> None:
    """Drop the permit-card assignment of a just-soft-deleted carrier.

    Best-effort: the carrier soft-delete is already committed, so a failure
    here must not surface as a failed deletion (soft-delete never fires the
    ``client_id`` CASCADE, so the row would otherwise linger). The owner's
    subscription is handled before the close, by
    ``_end_subscription_with_last_carrier``.
    """
    from fleetmule_core.services.billing import card_service

    try:
        await card_service.delete_assignment(db, carrier_id)
    except Exception:  # noqa: BLE001
        log.exception(
            "carrier_delete_permit_assignment_cleanup_failed",
            carrier_id=carrier_id,
            owner_id=owner_id,
        )


# ---------------------------------------------------------------------------
# Hiring pipeline defaults
# ---------------------------------------------------------------------------


@router.get(
    "/hiring/pipeline-defaults",
    tags=["agent:settings"],
    operation_id="get_pipeline_defaults",
    openapi_extra=agent_brief(
        "Returns the platform's default hiring pipeline steps (id, label, enabled, order), not this carrier's own. Carrier's pipeline: get_carrier_settings."
    ),
)
async def get_pipeline_defaults(current_user: CurrentUser) -> Any:
    """Return the platform default hiring pipeline step configuration.

    No carrier permission needed — any authenticated user can read defaults.
    Used by the frontend "Reset to Default" button so the source of truth
    lives in the backend only.
    """
    from fleetmule_core.schemas.pipeline import DEFAULT_PIPELINE_STEPS, STEP_LABELS

    return {
        "steps": [
            {
                "id": s.id,
                "label": STEP_LABELS.get(s.id, s.id),
                "enabled": s.enabled,
                "position": s.position,
            }
            for s in DEFAULT_PIPELINE_STEPS
        ],
        "enforce_order": True,
    }


# ---------------------------------------------------------------------------
# Carrier settings
# ---------------------------------------------------------------------------


@router.get(
    "/{carrier_id}/settings",
    response_model=ClientSettingsRead,
    dependencies=[Depends(require_carrier_permission("settings.view"))],
    tags=["agent:settings"],
    operation_id="get_carrier_settings",
    openapi_extra=agent_brief(
        "Returns this carrier's carrier-wide settings: required documents, hiring pipeline, screening vendors, score weights, Molly, chains. Profile: get_carrier.",
        params={"carrier_id": "Id of the carrier (the current carrier)."},
    ),
)
async def get_carrier_settings(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
) -> Any:
    """Get carrier settings."""
    return _to_client_settings_read(carrier.settings or {})


@router.patch(
    "/{carrier_id}/settings",
    response_model=ClientSettingsRead,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
    tags=["agent:settings"],
    operation_id="update_carrier_settings",
    openapi_extra=agent_action(
        "update_settings",
        brief="Changes carrier-wide settings for every member; only blocks sent change. Chains can text drivers and permit_auto_enroll spends money. Confirm first.",
        params={
            "carrier_id": "Id of the carrier (the current carrier).",
            "required_documents": "Required document types per entity: keys driver, candidate, vehicle, truck, trailer, global_driver, global_vehicle, carrier, each a list of document type names. Only the keys sent replace their list; null resets all to defaults.",
            "telegram_bot": "Molly in Telegram groups: {engagement_level: 0-5}, how readily she answers messages not addressed to her. 0 only when tagged, named or replied to; 1 also follow-ups to her; 2 also explicit record or document requests; 3 also clear work questions; 4 also people stuck or confused; 5 (default) anything she could help with. read_all_messages is the legacy on/off form (false = 0).",
            "hiring_pipeline": "Hiring pipeline: {steps: [{id, enabled, position}], enforce_order: bool, auto_advance: {enabled, rules}}. Replaces the whole block. Step ids: cdl_review, clearinghouse, psp, mvr, background, drug_test, contracts, orientation, road_test, insurance_notification; positions unique. null resets to default.",
            "hiring_requirements": "The carrier's written criteria the AI review applies to each hiring step: {step_id: text up to 5000 characters}. Step ids: cdl_review, mvr, clearinghouse, psp, insurance_notification. Replaces the whole block; null clears it.",
            "insurance_notification": "Insurance-agent notice for candidates: {trigger_point: after_mvr|after_cdl, requirement_level: required|optional|disabled, auto_send: bool, include_mvr_report: bool, include_cdl_info: bool, custom_message}. Replaces the block. auto_send emails the insurer without asking.",
            "driver_score_weights": "Driver score weighting: {samsara_weight, mvr_weight, psp_weight, roadside_weight}, integers 0-100 that must add up to 100 (default 60/10/10/20). Replaces the block.",
            "default_providers": "Default screening vendor per service; only keys sent change. mvr: tazworks, quest, accusource, starpoint or disabled. drug_test: medstop, quest, accusource, i3screen or disabled. disabled stops ordering that service.",
            "assistant": "Molly behaviour for the whole carrier; only keys sent change: alert_nudge_enabled (reply ends with an alert heads-up), proactive_followups_enabled (Molly may message people unprompted), event_agents_enabled.",
            "winter_chains": "Winter-chain compliance: {enabled, applies_to: [tractor|trailer], pre_season_lead_days 0-120, states: [{state, start_month, start_day, end_month, end_day}], notify_staff, notify_drivers}. Replaces the block; notify_drivers texts or emails drivers.",
            "permit_auto_enroll": "Permit auto-enrollment: {enabled: bool (default false), notify_roles: [carrier_owner|carrier_admin|fleet_manager], min_missing: 1-1000}. enabled=true enrols missing units at portals that charge per unit. Replaces the block; null clears it.",
        },
    ),
)
async def update_carrier_settings(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
    settings_in: ClientSettingsUpdate,
) -> Any:
    """Update carrier settings (partial merge)."""
    # Re-read under a row lock: the merge below is read-modify-write of the whole
    # JSON blob, so two overlapping PATCHes (UI + Molly, two tabs) would each
    # write back a copy that lacks the other's keys and silently revert them
    # (e.g. ``assistant.alert_nudge_enabled``).
    await db.refresh(carrier, with_for_update=True)
    current_settings = dict(carrier.settings or {})
    update_data = settings_in.model_dump(exclude_unset=True)

    if "required_documents" in update_data:
        rd_update = update_data["required_documents"]
        if rd_update is None:
            current_settings.pop("required_documents", None)
        else:
            existing_rd = current_settings.get("required_documents", {}) or {}
            for entity_type, doc_list in rd_update.items():
                if doc_list is not None:
                    existing_rd[entity_type] = doc_list
            _merge_candidate_list(
                current_settings,
                existing_rd,
                settings_in.required_documents.candidate
                if settings_in.required_documents is not None
                else None,
            )
            current_settings["required_documents"] = existing_rd

    if "telegram_bot" in update_data:
        tb_update = update_data["telegram_bot"]
        if tb_update is None:
            current_settings.pop("telegram_bot", None)
        else:
            current_settings["telegram_bot"] = _telegram_bot_block_to_store(
                current_settings, tb_update
            )

    if "hiring_pipeline" in update_data:
        hp_update = update_data["hiring_pipeline"]
        if hp_update is None:
            current_settings.pop("hiring_pipeline", None)
        else:
            current_settings["hiring_pipeline"] = hp_update

    if "hiring_requirements" in update_data:
        hr_update = update_data["hiring_requirements"]
        if hr_update is None:
            current_settings.pop("hiring_requirements", None)
        else:
            current_settings["hiring_requirements"] = hr_update

    if "insurance_notification" in update_data:
        ins_update = update_data["insurance_notification"]
        if ins_update is None:
            current_settings.pop("insurance_notification", None)
        else:
            current_settings["insurance_notification"] = ins_update

    if "driver_score_weights" in update_data:
        dsw_update = update_data["driver_score_weights"]
        if dsw_update is None:
            current_settings.pop("driver_score_weights", None)
        else:
            current_settings["driver_score_weights"] = dsw_update

    if "winter_chains" in update_data:
        if settings_in.winter_chains is None:
            current_settings.pop("winter_chains", None)
        else:
            # ``enforcement`` and ``penalty`` are pydantic computed fields on
            # ChainStateSeason, derived from core's CHAIN_LAWS table — a plain
            # model_dump() would include them and we would persist a copy of
            # the law into carrier.settings, stale the day a penalty changes.
            # The season resolver ignores them on read; nothing should write
            # them.
            current_settings["winter_chains"] = settings_in.winter_chains.model_dump(
                exclude_unset=True,
                exclude={"states": {"__all__": {"enforcement", "penalty"}}},
            )

    if "permit_auto_enroll" in update_data:
        pae_update = update_data["permit_auto_enroll"]
        if pae_update is None:
            current_settings.pop("permit_auto_enroll", None)
        else:
            current_settings["permit_auto_enroll"] = pae_update

    if "default_providers" in update_data:
        dp_update = update_data["default_providers"]
        if dp_update is None:
            current_settings.pop("default_providers", None)
        else:
            existing_dp = dict(current_settings.get("default_providers") or {})
            existing_dp.update({k: v for k, v in dp_update.items() if v is not None})
            current_settings["default_providers"] = existing_dp

    if "assistant" in update_data:
        asst_update = update_data["assistant"]
        if asst_update is None:
            current_settings.pop("assistant", None)
        else:
            existing_asst = dict(current_settings.get("assistant") or {})
            existing_asst.update(asst_update)
            current_settings["assistant"] = existing_asst

    carrier.settings = current_settings if current_settings else None
    flag_modified(carrier, "settings")

    if "assistant" in update_data:
        from fleetmule_core.services.assistant_settings import (
            is_proactive_followups_enabled,
        )
        from fleetmule_core.services.proactive_followup_service import (
            sync_proactive_followup_task,
        )

        # Flushed into the same transaction as the settings write below, so
        # the toggle and its automation cannot commit independently.
        await sync_proactive_followup_task(
            db, carrier.id, is_proactive_followups_enabled(carrier.settings)
        )

        # The shipped event triggers, seeded on the same write. Idempotent, so
        # a carrier that already has them gets nothing; the handler set is read
        # off this deploy's own registry rather than listed again, which is
        # what stops a subscription being seeded for something this release
        # cannot run.
        #
        # Skipped outright until the ``fleetmule-core`` pin carries the
        # catalog. This lands in three merges — core, then the pin bump, then
        # this — and nothing enforces that order, so between the first and the
        # second the import is simply absent. Letting it raise would turn a
        # carrier saving *any* setting into a 500 for the length of that
        # window, over an automation they did not ask about; the next settings
        # save after the pin moves seeds them. ``ModuleNotFoundError`` and not
        # ``ImportError``: a module that is there and fails to import is a
        # broken release, and must not be quietly skipped.
        #
        # Logged per save rather than once per process, unlike the relay's
        # equivalent: this line names the carrier that went unseeded, and that
        # list is what somebody needs after the pin moves. A settings save is a
        # person clicking a switch, so there is no burst for it to bury.
        try:
            from fleetmule_core.services.agent_trigger_catalog import (
                ensure_default_agent_triggers,
            )

            from src.workers.tasks.event_handlers import EVENT_HANDLERS
        except ModuleNotFoundError:
            log.warning(
                "agent_trigger_catalog_unavailable",
                client_id=carrier.id,
                remedy=(
                    "bump the fleetmule-core pin in pyproject.toml to a release "
                    "carrying agent_trigger_catalog; the triggers seed on the "
                    "next settings save after that"
                ),
            )
        else:
            await ensure_default_agent_triggers(
                db, carrier.id, available_handlers=frozenset(EVENT_HANDLERS)
            )

    await carrier.save(db)

    return _to_client_settings_read(carrier.settings or {})


@router.delete(
    "/{carrier_id}/settings/required-documents",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
    tags=["agent:settings"],
    operation_id="reset_required_documents",
    openapi_extra=agent_action(
        "update_settings",
        brief="Resets this carrier's required-document lists to platform defaults (carrier-wide setting); custom lists are lost. One list: update_carrier_settings.",
        params={"carrier_id": "Id of the carrier (the current carrier)."},
    ),
)
async def reset_required_documents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
) -> None:
    """Reset required documents to global defaults."""
    if carrier.settings and "required_documents" in carrier.settings:
        settings = dict(carrier.settings)
        del settings["required_documents"]
        carrier.settings = settings if settings else None
        flag_modified(carrier, "settings")
        await carrier.save(db)


# ---------------------------------------------------------------------------
# Member management
# ---------------------------------------------------------------------------


@router.get(
    "/{carrier_id}/members",
    response_model=list[CarrierMemberRead],
    dependencies=[Depends(require_carrier_permission("users.view"))],
    tags=["agent:settings"],
    operation_id="list_members",
    openapi_extra=agent_brief(
        "Lists this carrier's members with their carrier roles and whether their Telegram link works. Paged user records for pickers: list_carrier_members.",
        params={"carrier_id": "Id of the carrier (the current carrier)."},
    ),
)
async def list_members(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
) -> Any:
    """List all members of the carrier with their carrier roles."""
    members = await list_carrier_members(db, carrier.id)
    return [
        CarrierMemberRead(
            user_id=u.id,
            email=u.email,
            first_name=u.first_name,
            last_name=u.last_name,
            roles=[r.name for r in roles],
            **telegram_link_fields(u),
        )
        for u, roles in members
    ]


@router.post(
    "/{carrier_id}/members/invite",
    response_model=CarrierMemberRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("members.invite"))],
    operation_id="invite_member",
)
async def invite_member(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
    data: CarrierMemberInvite,
    background_tasks: BackgroundTasks,
) -> Any:
    """Invite a user to the carrier with the specified carrier role.

    If the user already exists, creates the membership and assigns the role.
    If not, creates a new user, sends an invite email, and assigns the role.
    """
    # Refusals that depend only on the request come before anything is looked
    # up or created, as in ``client_users.invite_client_user``. Below them this
    # route inserts the invitee and queues the invite email, and a check placed
    # after that does all of it for a request it then refuses.
    #
    # Ownership is transfer-only (RBV2.9) — reject before calling the core
    # service so the caller gets a clean 400 instead of a raw 403.
    if data.carrier_role_name == _OWNER_ROLE_NAME:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_OWNER_ROLE_ASSIGN_MESSAGE,
        )
    # Same shape for Molly's service role, and for the same reason: core
    # refuses it too, but as a raw PermissionDenied rather than a clean 400.
    if data.carrier_role_name == MOLLY_SERVICE_ROLE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_MOLLY_ROLE_ASSIGN_MESSAGE,
        )

    # Resolve or create the user.
    existing_user = await find_user_by_email(db, data.email)

    # A service account is never a member anyone invites. Its address is a
    # fixed internal one, so refusing it by name leaks nothing — and letting
    # it through would hand Molly's account whatever role the invite names,
    # outside the identity service that is the only thing meant to grant one.
    if existing_user is not None and getattr(existing_user, "is_service", False):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="That address belongs to a service account and cannot be invited.",
        )

    if existing_user:
        target_user = existing_user
        # Create legacy membership if not present.
        membership_result = await db.exec(
            select(UserClientMembership).where(
                UserClientMembership.user_id == existing_user.id,
                UserClientMembership.client_id == carrier.id,
            )
        )
        if not membership_result.one_or_none():
            membership = UserClientMembership(
                user_id=existing_user.id,
                client_id=carrier.id,
                access_scope="full",
            )
            db.add(membership)
    else:
        raw_password = generate_password()
        hashed_pwd = get_password_hash(raw_password)
        new_user = User(
            email=data.email,
            first_name=data.email.split("@")[0],
            hashed_password=hashed_pwd,
            role=SystemRoleEnum.user,
        )
        db.add(new_user)
        await db.flush()
        await db.refresh(new_user)

        membership = UserClientMembership(
            user_id=new_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        db.add(membership)

        target_user = new_user

        captured_password = raw_password

        # Never the password: this line ships to the log store in every
        # environment, and the temporary password signs the new user in.
        log.info(
            "carrier_invite_user_created",
            user_id=new_user.id,
            carrier_id=carrier.id,
            carrier_role=data.carrier_role_name,
        )

        async def _send_invite() -> None:
            try:
                from fleetmule_core.integrations.email import get_email_service

                get_email_service().send_user_invite(
                    to_email=target_user.email,
                    first_name=target_user.first_name,
                    temporary_password=captured_password,
                    idempotency_key=(
                        f"carrier:invite:{carrier.id}:user:{target_user.id}"
                    ),
                )
            except Exception:
                log.exception("carrier_invite_email_failed", user_id=target_user.id)

        background_tasks.add_task(_send_invite)

    # Assign the carrier role (idempotent).
    try:
        await assign_carrier_role(
            db,
            user=target_user,
            carrier_id=carrier.id,  # service kwargs keep client_id name in RBV2.7
            role_name=data.carrier_role_name,
            actor=current_user,
        )
    except RoleNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except PermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    await db.commit()
    await db.refresh(target_user)

    # Build response.
    members = await list_carrier_members(db, carrier.id)
    for member_user, member_roles in members:
        if member_user.id == target_user.id:
            return CarrierMemberRead(
                user_id=member_user.id,
                email=member_user.email,
                first_name=member_user.first_name,
                last_name=member_user.last_name,
                roles=[r.name for r in member_roles],
                **telegram_link_fields(member_user),
            )

    # Fallback (role not yet in list_carrier_members due to flush timing)
    return CarrierMemberRead(
        user_id=target_user.id,
        email=target_user.email,
        first_name=target_user.first_name,
        last_name=target_user.last_name,
        roles=[data.carrier_role_name],
        **telegram_link_fields(target_user),
    )


@router.post(
    "/{carrier_id}/members/{user_id}/roles",
    response_model=CarrierMemberRead,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_carrier_permission("members.assign_role"))],
    operation_id="assign_member_role",
)
async def assign_member_role(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    data: CarrierMemberAssignRole,
    carrier_id: int = Path(...),
    user_id: int = Path(...),
) -> Any:
    """Assign a carrier role to an existing member of this carrier.

    New people join through ``POST /{carrier_id}/members/invite``.
    """
    # Membership first, answered like an unknown id: without it any platform
    # user could be pulled into this carrier and their email and name read
    # back from the response. Either table counts — invitations still write
    # the legacy row, which revoking the last role removes.
    has_role = select(UserCarrierRole.id).where(
        UserCarrierRole.user_id == user_id,
        UserCarrierRole.carrier_id == carrier_id,
    )
    has_membership = select(UserClientMembership.id).where(
        UserClientMembership.user_id == user_id,
        UserClientMembership.client_id == carrier_id,
    )
    is_member = (await db.exec(has_role.limit(1))).first() is not None or (
        await db.exec(has_membership.limit(1))
    ).first() is not None
    target_user = await db.get(User, user_id) if is_member else None
    if target_user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found"
        )
    # Molly's service account is reachable here by id although the member list
    # leaves it out, and core refuses to change its roles — so refuse it with
    # something a person can read instead of core's raw 403.
    if getattr(target_user, "is_service", False):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_SERVICE_ACCOUNT_ROLES_MESSAGE,
        )

    # Ownership is transfer-only (RBV2.9) — reject before calling the core
    # service so the caller gets a clean 400 instead of a raw 403.
    if data.carrier_role_name == _OWNER_ROLE_NAME:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_OWNER_ROLE_ASSIGN_MESSAGE,
        )
    # Same shape for Molly's service role, and for the same reason: core
    # refuses it too, but as a raw PermissionDenied rather than a clean 400.
    if data.carrier_role_name == MOLLY_SERVICE_ROLE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_MOLLY_ROLE_ASSIGN_MESSAGE,
        )

    try:
        await assign_carrier_role(
            db,
            user=target_user,
            carrier_id=carrier_id,
            role_name=data.carrier_role_name,
            actor=current_user,
        )
    except RoleNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except PermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    await db.commit()

    members = await list_carrier_members(db, carrier_id)
    for member_user, member_roles in members:
        if member_user.id == user_id:
            return CarrierMemberRead(
                user_id=member_user.id,
                email=member_user.email,
                first_name=member_user.first_name,
                last_name=member_user.last_name,
                roles=[r.name for r in member_roles],
                **telegram_link_fields(member_user),
            )

    return CarrierMemberRead(
        user_id=target_user.id,
        email=target_user.email,
        first_name=target_user.first_name,
        last_name=target_user.last_name,
        roles=[data.carrier_role_name],
        **telegram_link_fields(target_user),
    )


@router.delete(
    "/{carrier_id}/members/{user_id}/roles/{role_name}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("members.assign_role"))],
    operation_id="revoke_member_role",
)
async def revoke_member_role(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_id: int = Path(...),
    user_id: int = Path(...),
    role_name: str = Path(...),
) -> None:
    """Revoke a carrier role from a member.

    Returns 204 on success, 409 if attempting to remove the last carrier_owner.
    """
    target_user = await db.get(User, user_id)
    if target_user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found"
        )
    # The revoke half of the rule in ``assign_member_role``: her role goes when
    # her agent settings switch her off, never from here.
    if getattr(target_user, "is_service", False):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_SERVICE_ACCOUNT_ROLES_MESSAGE,
        )

    try:
        await revoke_carrier_role(
            db,
            user=target_user,
            carrier_id=carrier_id,
            role_name=role_name,
            actor=current_user,
        )
    except RoleNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except PermissionDenied as exc:
        # Last-owner guard translates to 409 Conflict.
        if "owner" in str(exc).lower():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    # Clean up the legacy UserClientMembership row when the user has no
    # remaining carrier roles.  Without this, stale rows cause the ghost-carrier
    # bug: /me re-includes a carrier the user was removed from.
    remaining_stmt = (
        select(UserCarrierRole)
        .where(
            UserCarrierRole.user_id == user_id,
            UserCarrierRole.carrier_id == carrier_id,
        )
        .limit(1)
    )
    has_remaining = (await db.exec(remaining_stmt)).first() is not None
    if not has_remaining:
        stale_membership_result = await db.exec(
            select(UserClientMembership).where(
                UserClientMembership.user_id == user_id,
                UserClientMembership.client_id == carrier_id,
            )
        )
        stale_membership = stale_membership_result.one_or_none()
        if stale_membership:
            await db.delete(stale_membership)
            log.info(
                "carrier_member_legacy_membership_removed",
                user_id=user_id,
                carrier_id=carrier_id,
            )

    await db.commit()


# ---------------------------------------------------------------------------
# Ownership transfer (RBV2.9 — single carrier owner)
# ---------------------------------------------------------------------------


@router.post(
    "/{carrier_id}/transfer-ownership",
    response_model=CarrierRead,
    dependencies=[Depends(require_carrier_permission("carriers.transfer_ownership"))],
    operation_id="transfer_carrier_ownership",
)
async def transfer_carrier_ownership(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier: CarrierDep,
    data: CarrierTransferOwnership,
) -> Any:
    """Transfer the carrier's single billing ownership to another member.

    Only the sitting owner (``carrier.owner_id``) may initiate a transfer; the
    ``carriers.transfer_ownership`` permission gate above is necessary but not
    sufficient, since a custom role could in principle be granted that
    permission without actually holding ``carrier.owner_id``.

    The new owner must already be a member of the carrier (any carrier role).
    On success, every other ``carrier_owner`` on the carrier is demoted to
    ``carrier_admin`` and loses billing access. The outgoing owner's prepaid
    balance follows the carrier to the new owner (full signed amount, funds or
    debt), so billing continuity is preserved, and — when this was the outgoing
    owner's last carrier — so do their platform subscription and negotiated
    pricing, so the new owner isn't asked to choose a tier and pay for a plan
    the carrier already has. The recurring Stripe charge stays on the outgoing
    owner's card (Stripe can't move a subscription between customers) until the
    new owner changes the plan themselves.

    Returns 400 if the target user is not a carrier member, 403 if the actor
    is not the sitting owner, and 409 if the outgoing owner's balance is
    shared across other carriers they own (settle it to zero first — there is
    no per-carrier amount to move).
    """
    if carrier.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the current carrier owner can transfer ownership.",
        )
    previous_owner_id = carrier.owner_id

    try:
        carrier = await carrier_ownership_service.transfer_carrier_owner(
            db,
            carrier,
            data.new_owner_user_id,
            actor=current_user,
        )
    except Conflict as exc:
        # Outgoing owner's prepaid balance is shared across other carriers, so
        # there is no unambiguous amount to move — the caller must settle it
        # first. A resource-state conflict, not bad input, so map to 409.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        # new_owner_user_id is not an existing carrier member.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except PermissionDenied as exc:
        # Authorization failure (e.g. a custom role grants
        # ``carriers.transfer_ownership`` without ``members.assign_role``,
        # so the core service can't demote the prior owner) — not a resource
        # conflict, so this maps to 403 like the other authz checks above.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    await audit_service.record(
        db,
        actor=current_user,
        action="carrier.ownership_transferred",
        target_type="carrier",
        target_id=carrier.id,
        metadata={
            "previous_owner_id": previous_owner_id,
            "new_owner_id": data.new_owner_user_id,
        },
        client_id=carrier.id,
    )
    await db.refresh(carrier)

    log.info(
        "carrier_ownership_transferred",
        carrier_id=carrier.id,
        new_owner_id=data.new_owner_user_id,
        actor_id=current_user.id,
    )

    return await _build_carrier_read(db, carrier)


# ---------------------------------------------------------------------------
# Custom role management
# ---------------------------------------------------------------------------


def _derive_category(key: str) -> str:
    """Derive a display category from a permission key's namespace prefix.

    ``drivers.create`` → ``"drivers"``.  Keys without a dot → key itself.
    """
    dot_pos = key.find(".")
    return key[:dot_pos] if dot_pos != -1 else key


@router.get(
    "/{carrier_id}/roles",
    response_model=list[CarrierRoleRead],
    dependencies=[Depends(require_carrier_permission("users.view"))],
    tags=["agent:settings"],
    operation_id="list_roles",
    openapi_extra=agent_brief(
        "Lists this carrier's roles, built-in and custom, with each one's permission keys. Carrier-wide. Keys available: list_permissions_catalog.",
        params={"carrier_id": "Id of the carrier (the current carrier)."},
    ),
)
async def list_roles(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_id: int = Path(...),
) -> Any:
    """List all roles visible to the carrier (built-in + custom).

    Gated by ``users.view`` so the Team page and role-assign dialogs can
    read the list without requiring elevated ``roles.manage``.
    """
    pairs = await list_carrier_roles(db, carrier_id)
    return [
        CarrierRoleRead(
            id=role.id,
            name=role.name,
            description=role.description,
            is_system=role.is_system,
            carrier_id=role.carrier_id,
            permissions=perm_keys,
        )
        for role, perm_keys in pairs
    ]


@router.get(
    "/{carrier_id}/permissions-catalog",
    response_model=list[CarrierPermissionRead],
    dependencies=[Depends(require_carrier_permission("roles.manage"))],
    tags=["agent:settings"],
    operation_id="list_permissions_catalog",
    openapi_extra=agent_brief(
        "Lists every permission key a custom role can hold, with description and category. Needed for create_role and update_role; needs roles.manage.",
        params={"carrier_id": "Id of the carrier (the current carrier)."},
    ),
)
async def list_permissions_catalog(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_id: int = Path(...),
) -> Any:
    """Return all available carrier permissions for the role editor.

    Gated by ``roles.manage`` — only users who can manage custom roles need
    to see the full catalog.
    """
    permissions = await list_carrier_permission_catalog(db)
    return [
        CarrierPermissionRead(
            key=p.key,
            description=p.description,
            category=_derive_category(p.key),
        )
        for p in permissions
    ]


async def _refuse_keys_beyond_actor(
    db: AsyncSessionDep, actor: User, carrier_id: int, permission_keys: list[str]
) -> None:
    """403 naming any key the actor does not hold at this carrier.

    ``roles.manage`` and ``members.assign_role`` together let a role holder
    write a custom role and give it to themselves, so without this a
    ``carrier_admin`` reached ``billing.view``, ``usage.view`` and
    ``members.remove``, which their own role withholds.
    """
    held = await get_carrier_permissions_for(db, actor, carrier_id)
    held |= expand_with_legacy_aliases(set(held))
    # Unknown keys are left to the role service, which answers them with 422.
    known = {p.key for p in await list_carrier_permission_catalog(db)}
    beyond = sorted((set(permission_keys) & known) - held)
    if beyond:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "A role can only be given permissions you hold yourself. "
                f"You do not hold: {', '.join(beyond)}."
            ),
        )


@router.post(
    "/{carrier_id}/roles",
    response_model=CarrierRoleRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("roles.manage"))],
    tags=["agent:settings"],
    operation_id="create_role",
    openapi_extra=agent_action(
        "update_settings",
        brief="Creates a custom carrier-wide role with the given permissions; assigned to nobody yet. Name clash gives 409. Undo: delete_role. Confirm permissions first.",
        params={
            "carrier_id": "Id of the carrier (the current carrier).",
            "name": "Role name; must not match a built-in or existing custom role.",
            "description": "What the role is for, free text.",
            "permission_keys": "Permission keys the role grants; keys from list_permissions_catalog, e.g. 'drivers.read'. Unknown keys are refused.",
        },
    ),
)
async def create_role(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    data: CarrierRoleCreate,
    carrier_id: int = Path(...),
) -> Any:
    """Create a new custom role scoped to the carrier.

    Returns 409 on name conflict (built-in or existing custom role),
    422 if an unknown permission key is supplied, 403 if a key is one the
    caller does not hold themselves.
    """
    await _refuse_keys_beyond_actor(db, current_user, carrier_id, data.permission_keys)
    try:
        role = await create_custom_carrier_role(
            db,
            carrier_id=carrier_id,
            name=data.name,
            description=data.description,
            permission_keys=data.permission_keys,
            actor=current_user,
        )
    except RoleConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except PermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    await db.commit()

    # Re-fetch permissions for the response (flush populated the ID; permissions
    # were inserted in the same flush so they are visible in this session).
    pairs = await list_carrier_roles(db, carrier_id)
    for r, perm_keys in pairs:
        if r.id == role.id:
            return CarrierRoleRead(
                id=r.id,
                name=r.name,
                description=r.description,
                is_system=r.is_system,
                carrier_id=r.carrier_id,
                permissions=perm_keys,
            )

    # Fallback: return with empty permissions list (should not happen).
    return CarrierRoleRead(
        id=role.id,
        name=role.name,
        description=role.description,
        is_system=role.is_system,
        carrier_id=role.carrier_id,
        permissions=[],
    )


@router.put(
    "/{carrier_id}/roles/{role_id}",
    response_model=CarrierRoleRead,
    dependencies=[Depends(require_carrier_permission("roles.manage"))],
    tags=["agent:settings"],
    operation_id="update_role",
    openapi_extra=agent_action(
        "update_settings",
        brief="Changes a custom role's description and permission set; everyone holding it gains or loses access at once. Built-in roles refuse. Carrier-wide. Confirm first.",
        params={
            "carrier_id": "Id of the carrier (the current carrier).",
            "role_id": "Id of the custom role; find it with list_roles.",
            "description": "New description of the role; replaces the old text.",
            "permission_keys": "The full permission set the role should have afterwards (replaces, does not add); keys from list_permissions_catalog.",
        },
    ),
)
async def update_role(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    data: CarrierRoleUpdate,
    carrier_id: int = Path(...),
    role_id: int = Path(...),
) -> Any:
    """Update the description and/or permission set of a custom role.

    Returns 403 if the role is built-in or belongs to a different carrier, or
    a key being *added* is one the caller does not hold themselves (keys the
    role already carries stay, so a description edit is never refused); 404 if
    the role does not exist; 422 on unknown permission keys.
    """
    existing = next(
        (
            set(keys)
            for r, keys in await list_carrier_roles(db, carrier_id)
            if r.id == role_id
        ),
        set(),
    )
    await _refuse_keys_beyond_actor(
        db,
        current_user,
        carrier_id,
        [k for k in data.permission_keys if k not in existing],
    )
    try:
        role = await update_custom_carrier_role(
            db,
            carrier_id=carrier_id,
            role_id=role_id,
            description=data.description,
            permission_keys=data.permission_keys,
            actor=current_user,
        )
    except RoleNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except PermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    await db.commit()

    # Re-fetch permissions for the response.
    pairs = await list_carrier_roles(db, carrier_id)
    for r, perm_keys in pairs:
        if r.id == role.id:
            return CarrierRoleRead(
                id=r.id,
                name=r.name,
                description=r.description,
                is_system=r.is_system,
                carrier_id=r.carrier_id,
                permissions=perm_keys,
            )

    return CarrierRoleRead(
        id=role.id,
        name=role.name,
        description=role.description,
        is_system=role.is_system,
        carrier_id=role.carrier_id,
        permissions=[],
    )


@router.delete(
    "/{carrier_id}/roles/{role_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("roles.manage"))],
    tags=["agent:settings"],
    operation_id="delete_role",
    openapi_extra=agent_action(
        "update_settings",
        brief="PERMANENTLY deletes a custom carrier-wide role (refused for built-in roles or one with members). No undo. Confirm with the user first.",
        params={
            "carrier_id": "Id of the carrier whose role it is (the current carrier).",
            "role_id": "Id of the custom role; list_roles.",
        },
    ),
)
async def delete_role(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_id: int = Path(...),
    role_id: int = Path(...),
) -> None:
    """Delete a custom carrier role.

    Returns 204 on success, 403 if built-in or cross-carrier,
    404 if not found, 409 if the role has active member assignments.
    """
    try:
        await delete_custom_carrier_role(
            db,
            carrier_id=carrier_id,
            role_id=role_id,
            actor=current_user,
        )
    except RoleNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except RoleInUse as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except PermissionDenied as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    await db.commit()
