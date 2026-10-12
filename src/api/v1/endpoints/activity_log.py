from typing import Any

from fastapi import APIRouter, Depends, Query
from fleetmule_core.models.user import User
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.activity_log import ActivityLogPage, ActivityLogRead

router = APIRouter()


async def _service_account_ids(db: AsyncSession, user_ids: set[int]) -> frozenset[int]:
    """Which of *user_ids* are service accounts — today only Molly.

    Her unattended runs act as her own user, so what they change is audited
    under her id rather than through ``audit_service.record_agent``. One query
    for the page, and none on a fleetmule-core that predates the column, where
    no service account exists.
    """
    column = getattr(User, "is_service", None)
    if column is None or not user_ids:
        return frozenset()
    rows = await db.exec(
        select(User.id).where(col(User.id).in_(user_ids), column.is_(True))
    )
    return frozenset(rows.all())


@router.get(
    "/",
    response_model=ActivityLogPage,
    dependencies=[Depends(require_carrier_permission("activity_log.view"))],
    summary="List carrier activity log",
    operation_id="list_activity_log",
    openapi_extra=agent_brief(
        "Audit trail of who changed what in this carrier (action, target, actor, time), newest first, paged. Marks entries by Molly. Her own work: list_agent_activity.",
    ),
)
async def list_activity_log(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    action: str | None = Query(
        None, description="Filter by action (e.g. 'driver.created')"
    ),
    target_type: str | None = Query(
        None, description="Filter by target type (e.g. 'driver')"
    ),
    actor_user_id: int | None = Query(None, description="Filter by actor user ID"),
    page: int = Query(1, ge=1, description="Page number"),
    size: int = Query(50, ge=1, le=100, description="Items per page"),
) -> Any:
    from fleetmule_core.services import audit_service  # noqa: PLC0415

    items, total = await audit_service.list_for_carrier(
        db,
        client_id=client.id,
        action_filter=action,
        target_type_filter=target_type,
        actor_user_id_filter=actor_user_id,
        limit=size,
        offset=(page - 1) * size,
    )
    context = {
        "service_account_ids": await _service_account_ids(
            db, {item.actor_user_id for item in items if item.actor_user_id}
        )
    }
    return ActivityLogPage(
        items=[ActivityLogRead.model_validate(item, context=context) for item in items],
        total=total,
        page=page,
        size=size,
        pages=(total + size - 1) // size if total > 0 else 0,
    )
