"""A ``NeedsHuman`` outcome becomes an owned task (CS-20).

The outcome types themselves (``Done`` / ``NeedsHuman`` / ``Proposed``), their
consistency checks and the prompt that teaches them live in
``fleetmule_agents.unattended``: running the model is the agents package's, and
an unattended run is one ``Molly.run_unattended`` call. What stays here is the
host's half of ``NeedsHuman``: the question is delivered like any report *and*
opened as work for a person, through ``agent_task_service.create_or_touch``
(keyed per automation and entity, assigned by suggested role with the carrier
owners as fallback).
"""

from __future__ import annotations

import structlog
from fleetmule_agents import NeedsHuman
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger()

# ── NeedsHuman → owned task ──────────────────────────────────────────────────

_TASK_MODULE = "general"


def question_dedup_key(
    automation_id: int, entity_type: str | None, entity_id: int | None
) -> str:
    """One open question per automation and entity.

    Keyed on the automation rather than the run so a cron that asks the same
    thing every morning touches the open task instead of stacking a new one.
    """
    entity = f"{entity_type}:{entity_id}" if entity_type and entity_id else "none"
    return f"molly_ask:{automation_id}:{entity}"[:255]


async def resolve_assignee_ids(
    db: AsyncSession, client_id: int, role: str | None
) -> list[int]:
    """Active, non-service holders of the built-in *role* at the carrier.

    Falls back to the carrier owners when the role is unnamed or nobody holds
    it, so a question is never left for nobody when somebody can be found.
    Interim: the audit's shared assignee resolver replaces this.
    """
    from fleetmule_core.models.carrier_role import CarrierRole  # noqa: PLC0415
    from fleetmule_core.models.user import User  # noqa: PLC0415
    from fleetmule_core.models.user_carrier_role import (  # noqa: PLC0415
        UserCarrierRole,
    )
    from fleetmule_core.rbac.carrier_role_service import (  # noqa: PLC0415
        carrier_owner_ids,
    )

    from src.utils.service_accounts import not_service_account  # noqa: PLC0415

    if role:
        rows = (
            await db.exec(
                select(UserCarrierRole.user_id)
                .join(
                    CarrierRole,
                    col(CarrierRole.id) == col(UserCarrierRole.carrier_role_id),
                )
                .join(User, col(User.id) == col(UserCarrierRole.user_id))
                .where(
                    col(UserCarrierRole.carrier_id) == client_id,
                    col(CarrierRole.name) == role,
                    col(CarrierRole.carrier_id).is_(None),
                    col(User.is_active).is_(True),
                    not_service_account(),
                )
                .order_by(col(UserCarrierRole.id))
            )
        ).all()
        found = list(dict.fromkeys(rows))
        if found:
            return found
    return await carrier_owner_ids(db, client_id)


async def open_question_task(
    db: AsyncSession,
    *,
    outcome: NeedsHuman,
    client_id: int,
    automation_id: int,
    run_id: int,
    source: str,
) -> int | None:
    """Turn a ``NeedsHuman`` into an owned task; its id, or ``None``.

    Never raises: the question is still delivered through the run's own output,
    and failing the run over bookkeeping would discard work that was paid for.
    Skipped where the carrier has not enabled agent-created tasks. When nobody
    can be found to own it the task is created unassigned with the suggested
    role in the description — a follow-up for the shared assignee resolver.
    """
    from fleetmule_core.models.carrier import Carrier  # noqa: PLC0415
    from fleetmule_core.services import agent_task_service  # noqa: PLC0415
    from fleetmule_core.services.assistant_settings import (  # noqa: PLC0415
        is_agent_tasks_enabled,
    )

    try:
        async with db.begin_nested():
            carrier = await db.get(Carrier, client_id)
            if carrier is None or not is_agent_tasks_enabled(carrier.settings):
                logger.info(
                    "headless_needs_human_task_skipped",
                    carrier_id=client_id,
                    run_id=run_id,
                    reason="agent_tasks_disabled",
                )
                return None

            role = outcome.suggested_assignee_role
            assignees = await resolve_assignee_ids(db, client_id, role)
            has_entity = bool(outcome.entity_type and outcome.entity_id)
            description = f"{outcome.question}\n\nWhy: {outcome.why}"
            if role and not assignees:
                description += f"\n\nSuggested assignee role: {role}."
            if not assignees:
                logger.warning(
                    "headless_needs_human_unassigned",
                    carrier_id=client_id,
                    run_id=run_id,
                    suggested_role=role,
                )
            task, created = await agent_task_service.create_or_touch(
                db,
                client_id=client_id,
                dedup_key=question_dedup_key(
                    automation_id, outcome.entity_type, outcome.entity_id
                ),
                title=f"Molly needs an answer: {outcome.question}",
                description=description,
                module=_TASK_MODULE,
                linked_entity_type=(outcome.entity_type[:50] if has_entity else None),
                linked_entity_id=outcome.entity_id if has_entity else None,
                assignee_ids=assignees,
                due_date=None,
                source_row=f"scheduled_task_run:{run_id}:{source}",
            )
    except Exception:
        logger.warning(
            "headless_needs_human_task_failed",
            carrier_id=client_id,
            run_id=run_id,
            exc_info=True,
        )
        return None

    logger.info(
        "headless_needs_human_task",
        carrier_id=client_id,
        run_id=run_id,
        task_id=task.id,
        created=created,
        assignees=len(assignees),
    )
    return task.id


__all__ = ["open_question_task", "question_dedup_key", "resolve_assignee_ids"]
