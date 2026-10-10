"""HTTP half of changing a driver's status (ENG-968).

``POST /carriers/{client_id}/drivers/{driver_id}/status`` and its mirror
under ``/candidates/{candidate_id}/status`` both land in :func:`change`; the
change itself is ``fleetmule_core.services.driver_status_service.change_status``,
the only thing that changes a status. The ordinary PATCH refuses one
(``driver_status_service.take_status_from_update``).

The driver page's own buttons (ENG-1092) are fixed cases of the same change,
each on a route of its own — ``/move-to-hiring``, ``/activate``,
``/deactivate`` — that names the statuses it starts from
(:func:`require_current_status`) and then lands in :func:`change` too.

Who may make a change depends on the record and on where it goes, so the
routes' gate is :func:`require_status_change_permission` rather than one
fixed key (:func:`required_permission`):

* a record in hiring — a stage move, the hire, archiving it — takes
  ``hiring.manage``, as ``/advance`` and the candidate archive did;
* restoring an archived record takes what archiving it took:
  ``hiring.manage`` for one archived as a candidate, ``drivers.delete``
  otherwise (``record_merge.archive_permission``);
* archiving a hired driver takes ``drivers.delete``;
* a hired driver's other moves (active, inactive, terminated, and back into
  a hiring stage) take ``drivers.edit``.

The agent policy middleware asks the same question before it holds a
request for approval (``resolve_permission_key`` on the dependency), so an
approver never carries out a change the person asking could not make.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection
from typing import Any

import structlog
from fastapi import HTTPException, Request, status
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.integrations.datatruck.datatruck_service import (
    get_datatruck_service,
)
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.schemas.driver_status import (
    DriverStatusChangeRequest,
    StatusChangeTarget,
)
from fleetmule_core.services import datatruck_sync_service, driver_status_service
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.candidate import DatatruckHireResult
from src.schemas.driver import DriverRead
from src.schemas.driver_status import DriverStatusChangeRead
from src.services import record_merge
from src.services.archive_fields import fill_archive_fields_on
from src.services.termination_followup_service import (
    create_termination_followup_tasks,
)

logger = structlog.get_logger(__name__)


async def required_permission(
    db: AsyncSession, driver: Driver, target: StatusChangeTarget
) -> str:
    """The carrier permission that sends ``driver`` to ``target``."""
    if target == StatusChangeTarget.restore or driver.status == DriverStatus.archived:
        return await record_merge.archive_permission(db, driver)
    if driver.status in driver_status_service.HIRING_STATUSES:
        return "hiring.manage"
    if target == StatusChangeTarget.archived:
        return "drivers.delete"
    return "drivers.edit"


def require_current_status(
    driver: Driver, allowed: Collection[DriverStatus], refusal: str
) -> None:
    """400 with ``refusal`` unless ``driver`` has one of the ``allowed``
    statuses — a dedicated route makes one move, from the statuses it names."""
    if driver.status not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"{refusal}; this record is "
                f"{driver_status_service.label(driver.status).lower()}"
            ),
        )


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


async def _permission_for(
    db: AsyncSession, carrier_id: int | None, record_id: int | None, body: bytes
) -> str | None:
    """The permission a status request asks for; None when it names no record
    of the carrier or no target, which the route answers (404, 422)."""
    if carrier_id is None or record_id is None:
        return None
    try:
        target = StatusChangeTarget(json.loads(body or b"null")["status"])
    except (ValueError, KeyError, TypeError):
        return None
    driver = (
        await db.exec(
            select(Driver).where(Driver.id == record_id, Driver.client_id == carrier_id)
        )
    ).first()
    if driver is None:
        return None
    return await required_permission(db, driver, target)


def require_status_change_permission(record_param: str) -> Callable:
    """A route dependency: 403 unless the caller may make the change asked.

    ``record_param`` is the path parameter naming the record (``driver_id``
    or ``candidate_id``).
    """

    async def resolve(
        db: AsyncSession, path_params: dict[str, Any], body: bytes
    ) -> str | None:
        return await _permission_for(
            db,
            _as_int(path_params.get("client_id")),
            _as_int(path_params.get(record_param)),
            body,
        )

    async def _check(
        current_user: CurrentUser, db: AsyncSessionDep, request: Request
    ) -> None:
        key = await resolve(db, request.path_params, await request.body())
        if key is None:
            return
        carrier_id = int(request.path_params["client_id"])
        if not await has_carrier_permission(db, current_user, carrier_id, key):
            logger.warning(
                "rbac.carrier_permission_denied",
                user_id=current_user.id,
                carrier_id=carrier_id,
                permission=key,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="Permission denied"
            )

    # Read by the agent policy middleware, which has the body and a session
    # but no route to run (``src/middleware/agent_policy.py``).
    _check.resolve_permission_key = resolve  # type: ignore[attr-defined]
    return _check


def _parse_mc_number(raw: str | None) -> int | None:
    """Extract the integer MC number Datatruck requires from a stored string.

    Carrier MC numbers are stored as free-form strings (e.g. "MC-123456");
    Datatruck wants a bare integer. Returns ``None`` when no digits are present.
    """
    if not raw:
        return None
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    return int(digits) if digits else None


async def active_datatruck_integration(
    db: AsyncSession, client_id: int
) -> CarrierIntegration | None:
    """Return the carrier's active Datatruck integration, if any."""
    result = await db.exec(
        select(CarrierIntegration).where(
            CarrierIntegration.client_id == client_id,
            CarrierIntegration.provider == TelematicsProvider.datatruck,
            CarrierIntegration.status == IntegrationStatus.active,
        )
    )
    return result.one_or_none()


async def datatruck_hire_target(
    db: AsyncSession, client: Carrier
) -> tuple[CarrierIntegration | None, int | None]:
    """The Datatruck integration a hire also creates the driver in, and the
    carrier's MC number for it. 400 when the integration is on and the MC
    number is missing — checked before any write, so it blocks the hire."""
    integration = await active_datatruck_integration(db, client.id)
    if integration is None:
        return None, None
    mc_number = _parse_mc_number(client.mc_number)
    if mc_number is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Carrier MC number is required to create a driver in "
                "DataTruck. Set the carrier's MC number first."
            ),
        )
    return integration, mc_number


async def push_hire_to_datatruck(
    db: AsyncSession,
    *,
    integration: CarrierIntegration | None,
    mc_number: int | None,
    driver: Driver,
) -> DatatruckHireResult | None:
    """Best-effort: create the hired driver in Datatruck. Never fails the hire."""
    if integration is None or mc_number is None:
        return None
    push = await datatruck_sync_service.push_driver_to_datatruck(
        db,
        integration=integration,
        driver=driver,
        mc_number=mc_number,
        datatruck_svc=get_datatruck_service(),
        encryption_svc=get_encryption_service(),
    )
    return DatatruckHireResult(**push)


async def notify_stage_changed(
    db: AsyncSession,
    *,
    client_id: int,
    driver: Driver,
    previous: DriverStatus | None,
    new: DriverStatus,
) -> None:
    """The ``candidate_stage_changed`` notice. Best-effort."""
    try:
        from fleetmule_core.services.notification_service import (
            notify_candidate_stage_changed,
        )

        await notify_candidate_stage_changed(
            client_id=client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name or ''}".strip(),
            old_stage=previous.value.replace("_", " ").title()
            if previous
            else "Unknown",
            new_stage=new.value.replace("_", " ").title(),
            db=db,
        )
    except Exception:
        logger.exception("stage_changed_notification_failed", candidate_id=driver.id)


def _dispatch_rescans(client_id: int, driver_id: int, *, compliance: bool) -> None:
    """Background work a status change can make stale. Best-effort: a Redis
    outage must not fail a change that is already committed, and the daily
    sweeps are the backstop."""
    try:
        from src.workers.tasks.agent_work_sweep import sync_carrier_agent_work
        from src.workers.tasks.driver_post_save import run_compliance_scan

        if compliance:
            run_compliance_scan.delay(client_id)
        sync_carrier_agent_work.delay(client_id, driver_id=driver_id)
    except Exception:
        logger.warning(
            "driver_status_post_change_dispatch_failed",
            driver_id=driver_id,
            client_id=client_id,
            exc_info=True,
        )


async def change(
    db: AsyncSession,
    *,
    actor: User,
    client: Carrier,
    driver: Driver,
    request: DriverStatusChangeRequest,
) -> DriverStatusChangeRead:
    """Make the change, run what follows it, and commit.

    A hire asked to also create the driver in Datatruck is refused before any
    write when the carrier's MC number is missing; any other Datatruck
    failure is reported in the response and does not undo the hire.
    """
    integration: CarrierIntegration | None = None
    mc_number: int | None = None
    if request.create_in_datatruck and request.status == StatusChangeTarget.active:
        integration, mc_number = await datatruck_hire_target(db, client)

    try:
        made = await driver_status_service.change_status(
            db, actor=actor, driver=driver, request=request
        )
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    # A move within hiring, a hire, or a hired driver arriving in the
    # pipeline (ENG-1092): the people who work it hear about each.
    if (
        made.previous in driver_status_service.HIRING_STATUSES
        and made.status != DriverStatus.archived
    ) or driver_status_service.moves_to_hiring(made.previous, made.status):
        await notify_stage_changed(
            db,
            client_id=client.id,
            driver=driver,
            previous=made.previous,
            new=made.status,
        )
    if made.status == DriverStatus.terminated:
        # Non-fatal, as on ``/terminate``: the driver is terminated by here.
        try:
            await create_termination_followup_tasks(
                db, driver=driver, actor_id=actor.id
            )
        except Exception:
            logger.warning(
                "termination_followup_tasks_failed",
                driver_id=driver.id,
                client_id=client.id,
                exc_info=True,
            )

    await db.commit()
    await db.refresh(driver)
    _dispatch_rescans(
        client.id,
        driver.id,
        compliance=bool(
            {made.previous, made.status} & driver_status_service.HIRED_STATUSES
        ),
    )

    datatruck = None
    if made.hired:
        datatruck = await push_hire_to_datatruck(
            db, integration=integration, mc_number=mc_number, driver=driver
        )

    read = DriverRead.model_validate(driver)
    await fill_archive_fields_on(db, read)
    return DriverStatusChangeRead(
        driver=read,
        previous_status=made.previous,
        status=made.status,
        possible_duplicate_ids=made.possible_duplicate_ids,
        datatruck=datatruck,
    )
