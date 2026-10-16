from datetime import UTC, date, datetime
from typing import Any

import structlog
from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fleetmule_core.db.utils import PERSON_SEARCH_DESCRIPTION
from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.driver import Driver, DriverType, DrivingMode
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.schemas.candidate import CandidateActivityRead
from fleetmule_core.schemas.driver import DriverAnnualReviewRequest
from fleetmule_core.services import (
    driver_archive,
    driver_service,
    fleet_service,
    hiring_service,
    medical_examiner_verification_service,
)
from sqlalchemy import func
from sqlmodel import select

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    get_uc_dispatcher,
)
from src.api.v1.agent_person_fields import person_params, person_server_owned
from src.api.v1.pagination import (
    FleetPage,
    apply_sorting,
    paginate,
    sort_params_for,
)
from src.api.v1.person_date_params import (
    LICENSE_ISSUE_DATE_COLUMN,
    PersonDateRangeParams,
)
from src.api.v1.resource_tag_params import TagFilterParams, attach_tags
from src.deps.rbac import require_carrier_permission
from src.schemas.driver import (
    CDLScanResult,
    DriverCreate,
    DriverDetailRead,
    DriverRead,
    DriverTerminateRequest,
    DriverUpdate,
    PossibleDuplicateRead,
)
from src.schemas.driver_list import (
    DriverListItemExtended,
    _derive_medical_card_status,
)
from src.schemas.safety_event import EvaluationResetCreate, EvaluationResetRead
from src.schemas.vehicle import VehicleAssignmentRead
from src.services import attribution_read, duplicate_read
from src.services.archive_fields import fill_archive_fields
from src.services.termination_followup_service import (
    create_termination_followup_tasks,
)
from src.utils.integration_fields import refuse_integration_fields
from src.utils.person_name import user_display_name
from src.utils.recruiter import resolve_recruiter_assignment
from src.utils.uploads import read_upload, require_scannable

logger = structlog.get_logger()

router = APIRouter()

#: ``POST /{driver_id}/archive``, kept for the web app and mounted with no
#: ``agent:*`` tag. It does exactly what ``archive_driver`` (DELETE) does, so
#: tagged it was a second tool for one action, and a model choosing between
#: two spellings of "archive" is one more place to mix it up with terminate
#: (CA-02). A tag is per router, hence a router of its own.
untagged_router = APIRouter()

MAX_CDL_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# What ``sort_by`` accepts on the list, and — through ``DriverSortParams`` —
# what its description tells a caller it accepts.
_DRIVER_SORT_COLUMNS: dict[str, Any] = {
    "created_at": Driver.created_at,
    # First name, then last name, case-insensitive — the list shows a middle
    # name between them but does not sort on it. id keeps drivers sharing a
    # name in a stable order across pages.
    "name": (
        func.lower(Driver.first_name),
        func.lower(Driver.last_name),
        Driver.id,
    ),
    "first_name": Driver.first_name,
    "last_name": Driver.last_name,
    "status": Driver.status,
    "license_number": Driver.license_number,
    "license_state": Driver.license_state,
    "license_expiry": Driver.license_expiry,
    **(
        {"license_issue_date": LICENSE_ISSUE_DATE_COLUMN}
        if LICENSE_ISSUE_DATE_COLUMN is not None
        else {}
    ),
    "date_of_birth": Driver.date_of_birth,
    "driver_type": Driver.driver_type,
    "source": Driver.source,
    "date_of_hire": Driver.date_of_hire,
    "archived_at": driver_archive.latest_archive_at(),
}
# CDL slots as core names them (``CDL_DOC_TYPES``) plus the bare "CDL" some
# uploads carry, in the lower(trim()) spelling the query compares against.
_CDL_DOCUMENT_TYPE_KEYS = ("cdl", "cdl front", "cdl back")
_DRIVER_DATE_SORTS = frozenset(
    {"license_expiry", "license_issue_date", "date_of_birth", "date_of_hire"}
)
DriverSortParams = sort_params_for(_DRIVER_SORT_COLUMNS)


@router.get(
    "/",
    response_model=FleetPage[DriverListItemExtended],
    operation_id="list_drivers",
    openapi_extra=agent_brief(
        "Lists employed drivers (active, inactive, terminated), paged, with medical-card, drug-test, MVR and Clearinghouse status. Hiring pipeline: list_candidates.",
        params={
            "archived_only": "True lists only drivers archived as drivers, instead of the live roster.",
            "driver_type": "Only drivers of this type: company, owner_operator, lease or lease_to_own.",
            "driving_mode": "Only solo or only team drivers. A driver with neither recorded is left out of both.",
            "include_archived": "True adds drivers archived as drivers to the live roster. Ignored with archived_only.",
            "recruiter_user_id": "Only drivers assigned to this recruiter (a user id).",
            "size": "Rows per page, 1-100 (default 50). Ask for the next page with page.",
            "status": "Exact status to list: lead, screening, background_check, offer, onboarding, active, inactive, terminated or archived. Omit for active, inactive and terminated.",
        },
    ),
)
async def list_drivers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: DriverSortParams = Depends(),
    dates: PersonDateRangeParams = Depends(),
    search: str | None = Query(
        None, max_length=200, description=PERSON_SEARCH_DESCRIPTION
    ),
    # ``status`` on the wire; named apart from fastapi's ``status`` module,
    # which the error branches below use.
    driver_status: str | None = Query(None, alias="status"),
    include_archived: bool = False,
    archived_only: bool = False,
    driver_type: DriverType | None = None,
    driving_mode: DrivingMode | None = None,
    recruiter_user_id: int | None = None,
    tag_filter: TagFilterParams = Depends(),
) -> Any:
    """List drivers for this client with pagination and sorting.

    By default only non-archived drivers are returned.
    Pass ``archived_only=true`` to return only archived drivers, or
    ``include_archived=true`` to return all drivers regardless of archive status.
    Pass ``recruiter_user_id`` to filter to drivers assigned to that recruiter.
    ``driving_mode`` matches only drivers with solo or team on file; one with
    none recorded is left out of either.

    Response items include:
    - ``dot_medical_expiration`` — DOT medical card expiry, from the driver's
      uploaded Medical-card document and nowhere else
    - ``medical_card_status`` — ``valid`` / ``expiring_soon`` / ``expired`` / null
    - ``medical_examiner_status`` — outcome of the latest National Registry
      examiner check: ``verified`` / ``not_found`` / ``removed`` /
      ``not_certified_on_exam_date`` / null (never checked)
    - ``drug_test_status`` — pre-employment drug test status
    - ``clearinghouse_status`` — FMCSA Clearinghouse query status
    - ``mvr_status`` — provider-agnostic MVR screening status
    """
    from fleetmule_core.models.driver import DriverStatus

    date_filters = dates.service_kwargs()
    status_enum = DriverStatus(driver_status) if driver_status else None

    stmt = await driver_service.list_for_client(
        db,
        client_id=client.id,
        search=search,
        status=status_enum,
        include_archived=include_archived,
        archived_only=archived_only,
        driver_type=driver_type,
        driving_mode=driving_mode,
        recruiter_user_id=recruiter_user_id,
        **date_filters,
    )
    tag_clause = tag_filter.clause("driver")
    if tag_clause is not None:
        stmt = stmt.where(tag_clause)
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns=_DRIVER_SORT_COLUMNS,
        default_column=Driver.created_at,
        nulls_last=_DRIVER_DATE_SORTS,
    )

    async def transform(items: list) -> list:
        driver_dicts = [d.model_dump() for d in items]
        enriched = await fleet_service.enrich_drivers_with_vehicle(db, driver_dicts)

        # One grouped query for the whole page, not one per driver. The ids
        # come from the carrier-scoped query above, so filtering on them adds
        # no cross-tenant reach.
        driver_ids = [d["id"] for d in enriched]
        medical_map: dict[int, date] = {}
        if driver_ids:
            med_stmt = (
                select(
                    EntityDocument.entity_id,
                    func.max(EntityDocument.expiry_date).label("max_expiry"),
                )
                .where(
                    EntityDocument.entity_type == EntityType.driver,
                    EntityDocument.entity_id.in_(driver_ids),  # type: ignore[union-attr]
                    # Spelled the way fm-core's compliance scan spells it, not
                    # the way this query used to: ``lower(trim(...))`` against
                    # the same literal, and rejected documents excluded. A
                    # driver whose Medical card was rejected still carries its
                    # future ``expiry_date``, so without the status filter this
                    # column reads "valid" for a driver the compliance alerts
                    # are flagging — two screens disagreeing about one driver,
                    # with this one the reassuring answer.
                    func.lower(func.trim(EntityDocument.document_type))
                    == "medical card",
                    EntityDocument.status != DocumentStatus.rejected,
                    EntityDocument.expiry_date.isnot(None),  # type: ignore[union-attr]
                )
                .group_by(EntityDocument.entity_id)
            )
            for row in (await db.exec(med_stmt)).all():
                # A timezone-aware datetime in the column, a plain date in the
                # comparison _derive_medical_card_status makes against today.
                raw = row.max_expiry
                medical_map[row.entity_id] = raw.date() if hasattr(raw, "date") else raw

        # A driver whose own license_expiry was never filled in (the scan only
        # writes it when the card is confirmed) can still have a CDL document
        # carrying the date. Same one-query-per-page shape as the medical card;
        # the record's own value always wins.
        cdl_ids = [d["id"] for d in enriched if d.get("license_expiry") is None]
        cdl_map: dict[int, datetime] = {}
        if cdl_ids:
            cdl_stmt = (
                select(
                    EntityDocument.entity_id,
                    func.max(EntityDocument.expiry_date).label("max_expiry"),
                )
                .where(
                    EntityDocument.entity_type == EntityType.driver,
                    EntityDocument.entity_id.in_(cdl_ids),  # type: ignore[union-attr]
                    func.lower(func.trim(EntityDocument.document_type)).in_(
                        _CDL_DOCUMENT_TYPE_KEYS
                    ),
                    EntityDocument.status != DocumentStatus.rejected,
                    EntityDocument.expiry_date.isnot(None),  # type: ignore[union-attr]
                )
                .group_by(EntityDocument.entity_id)
            )
            for row in (await db.exec(cdl_stmt)).all():
                cdl_map[row.entity_id] = row.max_expiry
        for d in enriched:
            if d.get("license_expiry") is None and d["id"] in cdl_map:
                d["license_expiry"] = cdl_map[d["id"]]

        # Latest examiner verification per driver: one batched query, none for
        # an empty page. The service skips checks of rejected cards.
        examiner_latest = (
            await medical_examiner_verification_service.latest_for_driver_ids(
                db, client_id=client.id, driver_ids=driver_ids
            )
        )
        for d in enriched:
            record = examiner_latest.get(d["id"])
            d["medical_examiner_status"] = record.outcome if record else None

        for d in enriched:
            # Only the Medical-card document decides this. There is a
            # dot_medical_expiration on driver_applications too, and falling
            # back to it would report a date nobody has a document for.
            expiry = medical_map.get(d["id"])
            d["dot_medical_expiration"] = expiry
            d["medical_card_status"] = _derive_medical_card_status(expiry)
        await fill_archive_fields(db, enriched)
        rows = [DriverListItemExtended.model_validate(d) for d in enriched]
        await attach_tags(db, client_id=client.id, target="driver", items=rows)
        return rows

    try:
        return await paginate(db, stmt, transformer=transform)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "list_drivers_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load drivers",
        ) from exc


@router.post(
    "/",
    response_model=DriverRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("drivers.create"))],
    operation_id="create_driver",
    openapi_extra=agent_action(
        "create_candidate",
        brief="Adds a driver who already works for the carrier. Sends and orders nothing. Check for a duplicate first. New applicants: create_candidate.",
        params=person_params(creating=True),
        server_owned=person_server_owned(creating=True, record="driver"),
    ),
)
# ``driver_service.create_driver`` takes the application-backed keys out of the
# payload before building the ``Driver`` row — see
# ``schemas.driver.APPLICATION_BACKED_FIELDS``.  Kept out of the docstring: that
# goes to the MCP tool description in full, and this is for the next maintainer.
async def create_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver_in: DriverCreate,
    client: ClientDep,
) -> Any:
    """Create a new driver under this client. Address (street_address, city,
    state_province, zip_postal) and endorsements are stored on the driver's
    application record, so the response does not echo them; a 200 means
    they were saved. Send the address as those four separate parts, never
    as one line — an MVR or drug-screen order reads it from there and is
    refused naming whichever part is missing.
    """
    try:
        data = driver_in.model_dump()
        await resolve_recruiter_assignment(db, client.id, data)
        return await driver_service.create_driver(
            db,
            actor=current_user,
            client_id=client.id,
            data=data,
        )
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "create_driver_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create driver",
        ) from exc


#: Newest activity entries ``get_driver`` returns.
DRIVER_ACTIVITY_LIMIT = 30


@router.get(
    "/{driver_id}",
    response_model=DriverDetailRead,
    operation_id="get_driver",
    openapi_extra=agent_brief(
        "Returns one driver's profile: status, CDL and contact, current truck, screening statuses, hire date, recent activity, SSN on file. Candidates: get_candidate.",
        params={
            "driver_id": "Id of the driver; find it with list_drivers.",
        },
    ),
)
async def get_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> Any:
    """Get driver detail."""
    vehicle_id, unit_number, role = await fleet_service.get_driver_current_vehicle(
        db, driver.id
    )
    response_data = driver.model_dump()
    response_data["current_vehicle_id"] = vehicle_id
    response_data["current_vehicle_unit_number"] = unit_number
    response_data["current_vehicle_role"] = role
    await fill_archive_fields(db, [response_data])
    detail = DriverDetailRead.model_validate(response_data)
    # Where they came from and what they answered to the carrier's own
    # questions — the same two blocks the candidate profile shows, because a
    # candidate becomes a driver without either changing.
    detail.question_answers = await attribution_read.load_question_answers(db, driver)
    detail.referral = await attribution_read.build_referral_read(db, driver)
    detail.ssn_on_file = await driver_service.ssn_on_file(db, driver.id)
    await attach_tags(db, client_id=driver.client_id, target="driver", items=[detail])
    # The hiring activity log carries application diffs and rejection reasons;
    # it stays behind the same ``hiring.view`` gate as the candidate routes.
    if await has_carrier_permission(db, current_user, driver.client_id, "hiring.view"):
        activities = await hiring_service.get_candidate_activities(db, driver.id)
        detail.activities = [
            CandidateActivityRead.model_validate(a)
            for a in activities[:DRIVER_ACTIVITY_LIMIT]
        ]
    return detail


@router.get(
    "/{driver_id}/possible-duplicates",
    response_model=list[PossibleDuplicateRead],
    dependencies=[Depends(require_carrier_permission("drivers.view"))],
    operation_id="list_driver_possible_duplicates",
    openapi_extra=agent_brief(
        "Other live records here that look like the same person as this driver. Usually empty. Read-only; merges nothing. Candidates: list_candidate_possible_duplicates.",
        params={
            "driver_id": "Id of the driver; find it with list_drivers.",
        },
    ),
)
async def list_driver_possible_duplicates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> Any:
    """Other live records at this carrier that look like the same person.

    Empty for almost every driver.  A non-empty answer means this person's
    history is split across two rows — documents, PEV and the application are
    each keyed to one row id, so one of the two profiles will look partly
    empty.  Reading this merges nothing.
    """
    return await duplicate_read.list_possible_duplicates(db, driver)


@router.get(
    "/{driver_id}/vehicle-assignments",
    response_model=list[VehicleAssignmentRead],
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="list_driver_vehicle_assignments",
    openapi_extra=agent_brief(
        "Lists every truck assignment this driver has had, current and ended, with role and dates. Read-only. The truck itself: get_vehicle.",
        params={
            "driver_id": "Id of the driver; find it with list_drivers.",
        },
    ),
)
async def list_driver_vehicle_assignments(
    driver: DriverDep,
    client: ClientDep,
    db: AsyncSessionDep,
) -> Any:
    """List all vehicle assignments for a driver."""
    rows = await fleet_service.list_driver_assignments(db, driver.id, client.id)
    return [VehicleAssignmentRead.model_validate(r) for r in rows]


@router.get(
    "/{driver_id}/evaluation-resets",
    response_model=list[EvaluationResetRead],
    dependencies=[Depends(require_carrier_permission("safety.view"))],
    operation_id="list_driver_evaluation_resets",
    openapi_extra=agent_brief(
        "Lists a driver's safety-evaluation resets (coaching window starts), newest first. Separate from Samsara/Motive coaching. Create: create_driver_evaluation_reset",
        params={
            "driver_id": "Id of the driver; find it with list_drivers.",
            "limit": "Maximum resets returned, 1-200 (default 50).",
        },
    ),
)
async def list_driver_evaluation_resets(
    driver: DriverDep,
    client: ClientDep,
    db: AsyncSessionDep,
    limit: int = Query(default=50, ge=1, le=200),
) -> Any:
    """List Fleetmule evaluation resets (coaching window starts) for a driver.

    These are independent of Samsara/Motive event ``coached`` state.
    """
    from fleetmule_core.services import driver_safety_score_service as score_svc

    rows = await score_svc.list_evaluation_resets(
        db, client_id=client.id, driver_id=driver.id, limit=limit
    )
    return [EvaluationResetRead.model_validate(r) for r in rows]


@router.post(
    "/{driver_id}/evaluation-resets",
    response_model=EvaluationResetRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("drivers.edit"))],
    operation_id="create_driver_evaluation_reset",
    openapi_extra=agent_action(
        "update_driver",
        brief="Starts a new safety-score window for a driver after coaching or training; past events stay for comparison. Sends nothing. No undo tool.",
        params={
            "driver_id": "Id of the driver; find it with list_drivers.",
            "body": "Optional. {reason: coaching (default), training, manual or other; note: text up to 2000 chars; reset_at: ISO 8601 date-time with timezone, not in the future, default now}.",
        },
    ),
)
async def create_driver_evaluation_reset(
    driver: DriverDep,
    client: ClientDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: EvaluationResetCreate | None = Body(default=None),
) -> Any:
    """Start a new evaluation window after coaching/training.

    Does **not** change provider coaching states on safety events. Past events
    remain for before/after comparison; new metrics count from ``reset_at``.

    Intentionally agent-callable: the drivers router is tagged
    ``agent:hiring`` / ``agent:driver_ops``, so Molly can reset the window
    the same way a dispatcher would after coaching.
    """
    from fleetmule_core.services import driver_safety_score_service as score_svc

    payload = body or EvaluationResetCreate()
    try:
        row = await score_svc.create_evaluation_reset(
            db,
            client_id=client.id,
            driver_id=driver.id,
            reset_at=payload.reset_at,
            reason=payload.reason,
            note=payload.note,
            created_by_user_id=current_user.id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await db.commit()
    await db.refresh(row)
    return EvaluationResetRead.model_validate(row)


@router.patch(
    "/{driver_id}",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("drivers.edit"))],
    operation_id="update_driver",
    openapi_extra=agent_action(
        "update_driver",
        brief="Edits a driver's profile (contact, CDL, address, hire date, recruiter). Sends nothing. Not terminate_driver, archive_driver or hiring-step results.",
        params=person_params(
            creating=False, driver_id="Id of the driver; find it with list_drivers."
        ),
        server_owned=person_server_owned(creating=False, record="driver"),
    ),
)
async def update_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver_in: DriverUpdate,
    driver: DriverDep,
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Update a driver. Address (street_address, city, state_province, zip_postal)
    and endorsements are stored on the driver's application record, so the
    response does not echo them; a 200 means they were saved. Send the
    address as those four separate parts, never as one line — an MVR or
    drug-screen order reads it from there and is refused naming whichever
    part is missing.

    An explicit null on any of those five clears the stored value, if one is
    stored; omitting the key leaves it alone.

    ``ssn`` goes on the application too, write-only: a blank or null keeps the
    one on file. Sending one needs hiring permission (403 without it), the
    same as ordering the MVR it is for.
    """
    if (driver_in.ssn or "").strip() and not await has_carrier_permission(
        db, current_user, driver.client_id, "hiring.manage"
    ):
        # ``drivers.edit`` is held by driver_ops and molly_agent, neither of
        # which may write an SSN through the application's own route; this
        # route must not be the way around that (ENG-1048).
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Entering an SSN needs hiring permission, the same as "
                "ordering an MVR. Nothing was saved."
            ),
        )
    try:
        from fleetmule_core.services.driver_service import CDL_FIELDS, COMPLIANCE_FIELDS

        from src.services.unifiedchat_service.driver_contact_sync import (
            driver_contact_fields_changed,
            sync_driver_to_contact,
        )
        from src.workers.tasks.agent_work_sweep import sync_carrier_agent_work
        from src.workers.tasks.driver_post_save import (
            relink_fmcsa_inspections,
            run_compliance_scan,
        )

        data = driver_in.model_dump(exclude_unset=True)
        refuse_integration_fields(data)
        await resolve_recruiter_assignment(db, driver.client_id, data)

        if "is_reviewed" in data:
            if data["is_reviewed"]:
                data["reviewed_at"] = datetime.now(UTC)
                data["reviewed_by"] = current_user.email
            else:
                data["reviewed_at"] = None
                data["reviewed_by"] = None
                data["next_review_date"] = None
                data["review_frequency"] = None

        compliance_changed = bool(COMPLIANCE_FIELDS & data.keys())
        cdl_changed = bool(CDL_FIELDS & data.keys())

        result = await driver_service.update_driver(
            db,
            actor=current_user,
            driver=driver,
            data=data,
            defer_side_effects=True,
        )

        # Dispatch heavy post-save work to Celery background tasks.
        # Wrapped in try/except so a Redis outage doesn't turn a successful
        # driver save into a 500 — the scheduled compliance beat task will
        # catch up on the next run.
        #
        # Enqueued off the request path (``dispatch_off_request``): with Redis
        # down ``.delay`` retries for ~30s, which used to hold this PATCH — and
        # Molly's tool call on it — until it timed out.
        try:
            from src.utils.broker_dispatch import dispatch_off_request

            if compliance_changed:
                dispatch_off_request(
                    "driver_compliance_scan",
                    run_compliance_scan.delay,
                    driver.client_id,
                )
            if cdl_changed:
                dispatch_off_request(
                    "driver_relink_fmcsa",
                    relink_fmcsa_inspections.delay,
                    driver.client_id,
                )
            # Any edit can clear or create a blockage — a licence number filled in
            # unblocks the MVR, a consent withdrawn blocks it again — so this is
            # not gated on the compliance/CDL field sets above. It is a no-op for
            # carriers that have not switched agent tasks on, and the daily sweep
            # is the backstop when this dispatch fails.
            #
            # Scoped to the driver that was edited. Without the id this reconciles
            # every candidate on the carrier, on every PATCH — so a bulk import
            # queues one full-carrier pass per updated row, each under a 120s
            # limit, for an edit that can only have changed one person's blockage.
            dispatch_off_request(
                "driver_agent_work_sync",
                sync_carrier_agent_work.delay,
                driver.client_id,
                driver_id=driver.id,
            )
        except Exception:
            logger.warning(
                "driver_post_save_dispatch_failed",
                driver_id=driver.id,
                client_id=driver.client_id,
                exc_info=True,
            )

        # Mirror name/email/phone edits into the linked UnifiedChat contact so
        # the inbox stays in sync. Failures here must not break the driver save.
        if driver_contact_fields_changed(data.keys()):
            try:
                await sync_driver_to_contact(db, driver=result, dispatcher=dispatcher)
            except Exception:
                logger.warning(
                    "driver_contact_sync_failed",
                    driver_id=driver.id,
                    client_id=driver.client_id,
                    exc_info=True,
                )

        return result
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "update_driver_failed",
            driver_id=driver.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update driver",
        ) from exc


@router.post(
    "/{driver_id}/review",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("drivers.edit"))],
    operation_id="annual_review_driver",
    openapi_extra=agent_action(
        "update_driver",
        brief="Records the annual driving-record review (49 CFR 391.25): files a PDF, marks the driver reviewed, sets next review date. Sends nothing. Use the user's answers",
        params={
            "driver_id": "Id of the driver; find it with list_drivers.",
            "mvr_reviewed": "Whether the driver's MVR was reviewed: yes, no or missing_record (none could be obtained).",
            "driver_qualification": "Outcome: meets_requirements, disqualified or needs_review (adds a manual-review flag to the PDF).",
            "corrective_action": "Action taken: no_action, coaching, suspension or other.",
            "corrective_action_details": "Details of the corrective action, up to 2000 chars; optional.",
            "review_frequency": "How often the driver is reviewed: 12_months or 6_months. Sets the next review date that far ahead.",
        },
    ),
)
async def annual_review_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver: DriverDep,
    review_in: DriverAnnualReviewRequest,
) -> Any:
    """Perform annual review of driving record (49 CFR 391.25).

    Generates a DOT-compliant PDF, uploads to S3, attaches as a document,
    and marks the driver as reviewed with next review date.
    """
    from dateutil.relativedelta import relativedelta
    from fleetmule_core.services.docs.pdf import pdf_service
    from fleetmule_core.services.screening_report_service import attach_screening_report

    # Build driver name in "Last, First MI" format
    driver_name = f"{driver.last_name}, {driver.first_name}"
    if driver.middle_name:
        driver_name += f" {driver.middle_name[0]}"

    # Build actions text from the review form
    def _build_actions_text(r: DriverAnnualReviewRequest) -> str | None:
        parts = []
        if r.corrective_action == "no_action":
            return "No corrective action required."
        elif r.corrective_action == "coaching":
            parts.append("Coaching required.")
        elif r.corrective_action == "suspension":
            parts.append("Suspension pending review.")
        elif r.corrective_action == "other":
            parts.append("Other action required.")
        if r.corrective_action_details:
            parts.append(r.corrective_action_details)
        return " ".join(parts) if parts else None

    actions_text = _build_actions_text(review_in)

    if review_in.driver_qualification == "needs_review":
        prefix = "Needs manual review."
        actions_text = f"{prefix} {actions_text}" if actions_text else prefix

    # Format carrier address
    addr_parts = [client.address, client.city, client.state, client.zip_code]
    carrier_address = ", ".join(p for p in addr_parts if p)

    # Build home terminal
    if client.city and client.state:
        home_terminal = f"{client.city}, {client.state}"
    elif client.city:
        home_terminal = client.city
    elif client.state:
        home_terminal = client.state
    else:
        home_terminal = None

    now = datetime.now(UTC)

    import asyncio

    pdf_bytes = await asyncio.to_thread(
        pdf_service.generate_annual_review_pdf,
        driver_name=driver_name,
        date_of_hire=driver.date_of_hire.strftime("%m/%d/%Y")
        if driver.date_of_hire
        else None,
        home_terminal=home_terminal,
        license_number=driver.license_number,
        license_state=driver.license_state,
        license_expiry=driver.license_expiry.strftime("%m/%d/%Y")
        if driver.license_expiry
        else None,
        meets_requirements=(review_in.driver_qualification == "meets_requirements"),
        is_disqualified=(review_in.driver_qualification == "disqualified"),
        actions_taken=actions_text,
        carrier_name=client.name,
        carrier_address=carrier_address,
        reviewer_name=user_display_name(current_user),
        review_date=now.strftime("%m/%d/%Y"),
    )

    filename = f"annual_review_{driver.last_name}_{now.strftime('%Y%m%d')}.pdf"

    _s3_key, _doc_id = await attach_screening_report(
        db,
        driver,
        pdf_bytes,
        document_type="Annual Review",
        filename=filename,
        uploaded_by_id=str(current_user.id),
    )

    months = 6 if review_in.review_frequency == "6_months" else 12

    driver.is_reviewed = True
    driver.reviewed_at = now
    driver.reviewed_by = current_user.email
    driver.review_frequency = review_in.review_frequency
    driver.next_review_date = now + relativedelta(months=months)
    await driver.save(db)

    return driver


@untagged_router.post(
    "/{driver_id}/archive",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("drivers.delete"))],
    operation_id="archive_driver_post",
)
async def archive_driver_post(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> None:
    """Archive via POST: status ``archived``, recorded as an activity."""
    await driver_service.archive_driver(db, actor=current_user, driver=driver)


@router.delete(
    "/{driver_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("drivers.delete"))],
    operation_id="archive_driver",
    openapi_extra=agent_action(
        "update_driver",
        brief="Archives a driver record (hidden, history kept; restore_driver undoes it). Does NOT end employment: use terminate_driver. Candidates: archive_candidate.",
        params={"driver_id": "Id of the driver; find it with list_drivers."},
    ),
)
async def archive_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    driver: DriverDep,
) -> None:
    """Archive via DELETE: status ``archived``, recorded as an activity."""
    await driver_service.archive_driver(db, actor=current_user, driver=driver)


@router.post(
    "/{driver_id}/restore",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("drivers.delete"))],
    operation_id="restore_driver",
    openapi_extra=agent_action(
        "update_driver",
        brief="Restores an archived driver: back to inactive, or terminated if they were. Does not reactivate them; set status afterwards. Candidates: restore_candidate.",
        params={
            "driver_id": "Id of the ARCHIVED driver; find it with list_drivers (archived_only=true)."
        },
    ),
)
async def restore_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
) -> Any:
    """Restore an archived driver: back to inactive, or terminated if they were."""
    try:
        driver = await driver_service.find_by_id_for_client(db, driver_id, client.id)
        return await driver_service.restore_driver(
            db, actor=current_user, driver=driver
        )
    except DomainNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@router.post(
    "/{driver_id}/terminate",
    response_model=DriverRead,
    dependencies=[Depends(require_carrier_permission("drivers.edit"))],
    operation_id="terminate_driver",
    openapi_extra=agent_action(
        "terminate_driver",
        brief="Ends employment: status terminated, truck assignments ended, closeout tasks opened. Can email insurance/driver. Not archiving. Confirm first; no undo tool.",
        params={
            "driver_id": "Id of the driver; find it with list_drivers.",
            "termination_date": "Last day of employment, ISO date (YYYY-MM-DD). Required; ask the user if they did not give it.",
            "reason": "Why employment ended, in the user's words. Kept on the activity log; optional.",
            "send_insurance_email": "True emails the carrier's insurance contacts that the driver was removed. Default false; set only if the user asks.",
            "send_driver_email": "True emails the driver a termination notice (skipped if they have no email). Default false; set only if the user asks.",
        },
    ),
)
async def terminate_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver: DriverDep,
    terminate_in: DriverTerminateRequest,
) -> Any:
    """Terminate a driver: set status to terminated, end active vehicle
    assignments, optionally send insurance emails and/or a driver-facing
    termination email, and log activity.

    Also opens the two closeout tasks a termination always needs — AP/final pay
    and insurance removal. Both are idempotent, so terminating twice does not
    open them twice.
    """
    try:
        result = await driver_service.terminate_driver(
            db,
            actor=current_user,
            client_id=client.id,
            driver=driver,
            termination_date=terminate_in.termination_date,
            reason=terminate_in.reason,
            send_insurance_email=terminate_in.send_insurance_email,
            send_driver_email=terminate_in.send_driver_email,
        )
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    # Non-fatal: the driver is already terminated by here, and failing the
    # request over a follow-up task would leave the caller unable to tell which
    # half happened.
    try:
        await create_termination_followup_tasks(
            db,
            driver=driver,
            actor_id=current_user.id,
        )
    except Exception:
        logger.warning(
            "termination_followup_tasks_failed",
            driver_id=driver.id,
            client_id=client.id,
            exc_info=True,
        )

    return result


@router.post(
    "/scan-cdl",
    response_model=CDLScanResult,
    dependencies=[Depends(require_carrier_permission("drivers.create"))],
    operation_id="scan_cdl",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Reads a CDL photo (front, optional back) with AI and returns licence and address fields, with quality warnings. Saves nothing; feed it to create_driver.",
    ),
)
async def scan_cdl(
    current_user: CurrentUser,
    client: ClientDep,
    front: UploadFile = File(..., description="Front of CDL image"),
    back: UploadFile | None = File(None, description="Back of CDL image (optional)"),
) -> Any:
    """Scan CDL front (and optional back) to extract driver data. No DB writes."""
    from fleetmule_core.services.docs.documents import (
        detect_document_type,
        extract_cdl_data,
        preprocess_image,
    )

    front_bytes = await read_upload(
        front,
        max_bytes=MAX_CDL_FILE_SIZE,
        too_large_detail="File too large (max 10 MB)",
    )
    require_scannable(front_bytes, front.content_type)

    processed_front = preprocess_image(front_bytes)

    # Detect document type and collect quality issues
    doc_validation = await detect_document_type(processed_front)
    quality_issues = list(doc_validation.quality_issues)

    # Extract CDL data from front
    cdl_data = await extract_cdl_data(processed_front)

    # If back is provided, extract and merge supplemental data
    if back:
        back_bytes = await read_upload(
            back,
            max_bytes=MAX_CDL_FILE_SIZE,
            too_large_detail="File too large (max 10 MB)",
            allow_empty=True,
        )
        if back_bytes:
            require_scannable(back_bytes, back.content_type)
            processed_back = preprocess_image(back_bytes)
            back_validation = await detect_document_type(processed_back)
            quality_issues.extend(back_validation.quality_issues)

            try:
                back_data = await extract_cdl_data(processed_back)
                # Merge: back supplements front (endorsements etc.)
                if back_data.endorsements:
                    all_e = set(cdl_data.endorsements) | set(back_data.endorsements)
                    cdl_data.endorsements = sorted(all_e)
                # Fill in any missing fields from back
                supplement_fields = (
                    "first_name",
                    "middle_name",
                    "last_name",
                    "date_of_birth",
                    "license_number",
                    "state",
                    "expiration_date",
                    "cdl_class",
                    "address_street",
                    "address_city",
                    "address_state",
                    "address_zip",
                )
                for field in supplement_fields:
                    if not getattr(cdl_data, field) and getattr(back_data, field):
                        setattr(cdl_data, field, getattr(back_data, field))
            except Exception:
                logger.warning("cdl_back_extraction_failed", exc_info=True)

    exp = cdl_data.expiration_date
    return CDLScanResult(
        first_name=cdl_data.first_name,
        middle_name=cdl_data.middle_name,
        last_name=cdl_data.last_name,
        date_of_birth=(str(cdl_data.date_of_birth) if cdl_data.date_of_birth else None),
        license_number=cdl_data.license_number,
        license_state=cdl_data.state,
        license_class=cdl_data.cdl_class,
        license_expiry=str(exp) if exp else None,
        license_issue_date=(str(cdl_data.issue_date) if cdl_data.issue_date else None),
        street_address=cdl_data.address_street,
        city=cdl_data.address_city,
        state_province=cdl_data.address_state,
        zip_postal=cdl_data.address_zip,
        endorsements=cdl_data.endorsements,
        confidence_score=cdl_data.confidence_score,
        document_type=doc_validation.document_type,
        quality_issues=quality_issues,
        is_limited_term=cdl_data.is_limited_term,
    )
