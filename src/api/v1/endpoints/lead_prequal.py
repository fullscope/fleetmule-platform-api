"""The carrier's pre-qualification questions — recruiter-facing CRUD.

Backs the "Pre-qualification Questions" card in Settings → Hiring Pipeline. A
carrier switches the feature on, chooses whether everyone or only drivers
arriving from an ad are asked, and keeps up to five yes/no questions, each
with the answer it is looking for. An answer that differs flags the candidate
and is named in the new-lead notification; it never stops anybody applying.

Gated on ``applications.manage_questions``, the permission the carrier's other
application questions use: the wording of what applicants are asked is
recruiting's to own.

None of these routes is tagged ``agent:*`` — see the comment on the
``include_router`` call in ``src/api/v1/api.py``.
"""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.lead_prequal_question import LeadPrequalQuestion
from fleetmule_core.services import lead_prequal_service as prequal_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.lead_prequal import (
    LeadPrequalQuestionCreate,
    LeadPrequalQuestionRead,
    LeadPrequalQuestionUpdate,
    LeadPrequalSet,
    LeadPrequalSetUpdate,
)

router = APIRouter(
    dependencies=[Depends(require_carrier_permission("applications.manage_questions"))]
)
logger = structlog.get_logger()


async def _load_question(
    db: AsyncSessionDep, client_id: int, question_id: int
) -> LeadPrequalQuestion:
    """Fetch one question, 404ing if it belongs to another carrier.

    Tenant scoping is in the WHERE clause, so a guessed id from another carrier
    is indistinguishable from a deleted one.
    """
    result = await db.exec(
        select(LeadPrequalQuestion).where(
            LeadPrequalQuestion.id == question_id,
            LeadPrequalQuestion.client_id == client_id,
        )
    )
    question = result.first()
    if question is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Question not found"
        )
    return question


def _to_set(client, questions) -> LeadPrequalSet:
    return LeadPrequalSet(
        enabled=prequal_service.is_enabled(client),
        audience=prequal_service.audience_of(client),
        questions=[
            LeadPrequalQuestionRead.model_validate(q, from_attributes=True)
            for q in questions
        ],
    )


@router.get("", response_model=LeadPrequalSet, operation_id="get_lead_prequal")
async def get_lead_prequal(db: AsyncSessionDep, client: ClientDep) -> Any:
    """The carrier's pre-qualification questions, their switch and audience.

    Seeds editable examples on the carrier's first read. Seeding does not
    switch the feature on.
    """
    questions = await prequal_service.ensure_seeded(db, client)
    return _to_set(client, questions)


@router.patch(
    "", response_model=LeadPrequalSet, operation_id="update_lead_prequal_settings"
)
async def update_lead_prequal_settings(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: LeadPrequalSetUpdate,
) -> Any:
    """Switch the questions on or off, and/or choose who is asked."""
    await prequal_service.update_settings(
        db, client, enabled=body.enabled, audience=body.audience
    )
    questions = await prequal_service.list_questions(db, client.id)
    logger.info(
        "lead_prequal.settings_updated",
        client_id=client.id,
        enabled=body.enabled,
        audience=body.audience,
        user_id=current_user.id,
    )
    return _to_set(client, questions)


@router.post(
    "",
    response_model=LeadPrequalQuestionRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="create_lead_prequal_question",
)
async def create_lead_prequal_question(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: LeadPrequalQuestionCreate,
) -> Any:
    """Append a question to the end of the carrier's list."""
    try:
        question = await prequal_service.create_question(
            db,
            carrier=client,
            prompt=body.prompt,
            expected_answer=body.expected_answer,
        )
    except prequal_service.PrequalLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    logger.info(
        "lead_prequal.created",
        client_id=client.id,
        question_id=question.id,
        user_id=current_user.id,
    )
    return question


@router.patch(
    "/{question_id}",
    response_model=LeadPrequalQuestionRead,
    operation_id="update_lead_prequal_question",
)
async def update_lead_prequal_question(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    question_id: int,
    body: LeadPrequalQuestionUpdate,
) -> Any:
    """Edit one question's wording, expected answer, or active flag."""
    question = await _load_question(db, client.id, question_id)
    updated = await prequal_service.update_question(
        db,
        question,
        prompt=body.prompt,
        expected_answer=body.expected_answer,
        active=body.active,
    )
    logger.info(
        "lead_prequal.updated",
        client_id=client.id,
        question_id=question_id,
        user_id=current_user.id,
    )
    return updated


@router.delete(
    "/{question_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="delete_lead_prequal_question",
)
async def delete_lead_prequal_question(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    question_id: int,
) -> None:
    """Delete a question. Candidates already asked it keep what they answered."""
    question = await _load_question(db, client.id, question_id)
    await prequal_service.delete_question(db, question)
    logger.info(
        "lead_prequal.deleted",
        client_id=client.id,
        question_id=question_id,
        user_id=current_user.id,
    )
