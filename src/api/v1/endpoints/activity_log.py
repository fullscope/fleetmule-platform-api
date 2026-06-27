from typing import Any

from fastapi import APIRouter, Depends, Query

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.activity_log import ActivityLogPage, ActivityLogRead

router = APIRouter()


@router.get(
    "/",
    response_model=ActivityLogPage,
    dependencies=[Depends(require_carrier_permission("activity_log.view"))],
    summary="List carrier activity log",
    operation_id="list_activity_log",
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
    return ActivityLogPage(
        items=[ActivityLogRead.model_validate(item) for item in items],
        total=total,
        page=page,
        size=size,
        pages=(total + size - 1) // size if total > 0 else 0,
    )
