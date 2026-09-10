"""Cross-tenant guard around the shared ``task_assigned`` notification.

``fleetmule_core.services.notification_service.notify_task_assigned`` sends
whatever it is given — in-app, email and Telegram — to the ``assignee_id`` it
is passed, with no carrier-membership check of its own. It lives in the
``fleetmule-core`` package (a separate, independently-released repo), so it
cannot be patched from here; every call site in this repo goes through
:func:`notify_task_assigned_if_member` instead, which re-checks membership
immediately before dispatch.

This is defence in depth, not the primary control: every write path that
sets a task/subtask ``assignee_id`` in this repo (``create_task``,
``update_task`` reassignment, subtask create/update, and the AI-created-task
path) already rejects or drops a non-member assignee before it is persisted
(see ``src/api/v1/endpoints/tasks.py`` and
``src/services/unifiedchat_service/conversation/analysis_service.py``). This
wrapper exists for what those checks cannot see: an assignee who was a member
at assignment time and has since left the carrier, or any future write path
that forgets to validate.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.notification import UserNotification
from fleetmule_core.services import notification_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.autopilot.membership import is_carrier_member

logger = structlog.get_logger(__name__)


async def notify_task_assigned_if_member(
    db: AsyncSession,
    *,
    client_id: int,
    task_id: int,
    task_title: str,
    assignee_id: int,
    assigner_name: str,
    dedup_key: str | None = None,
) -> UserNotification | None:
    """Deliver the ``task_assigned`` notification, or skip it — never raise.

    Skipped when *assignee_id* has no ``user_carrier_roles`` membership on
    *client_id*: the notification's title/message carries this carrier's
    task data, and delivering it to an outsider would leak that data across
    tenants through every channel the event fans out to (in-app, email,
    Telegram). A skip is logged as a warning so it is visible without ever
    aborting the caller's own write.
    """
    if not await is_carrier_member(db, carrier_id=client_id, user_id=assignee_id):
        logger.warning(
            "task_assigned_notify_skipped_non_member",
            client_id=client_id,
            task_id=task_id,
            assignee_id=assignee_id,
        )
        return None

    return await notification_service.notify_task_assigned(
        client_id=client_id,
        task_id=task_id,
        task_title=task_title,
        assignee_id=assignee_id,
        assigner_name=assigner_name,
        db=db,
        dedup_key=dedup_key,
    )
