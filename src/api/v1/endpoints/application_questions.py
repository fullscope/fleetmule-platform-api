"""The carrier's extra application questions — recruiter-facing CRUD.

Backs the "Application Questions" card in Settings → Hiring Pipeline. A carrier
can switch the feature on, then author up to ten questions that the driver
answers as the last step of their application.

All of it is gated on ``applications.manage_questions`` — held by
``carrier_owner`` and ``carrier_admin`` by inheritance, and by ``recruiter``
explicitly, since owning the wording of what candidates are asked is
recruiting's job rather than an administrative one.

The read side of the answers lives on the candidate detail endpoint, not here:
a recruiter reads answers per candidate, never per question.

None of these routes is tagged ``agent:*``, so none is reachable as a Tier-2
agent tool — see the comment on the ``include_router`` call in
``src/api/v1/api.py`` for why.
"""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.carrier_application_question import (
    CarrierApplicationQuestion,
)
from fleetmule_core.services import application_question_service as questions_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.application_question import (
    ApplicationQuestionCreate,
    ApplicationQuestionRead,
    ApplicationQuestionReorder,
    ApplicationQuestionSet,
    ApplicationQuestionSetUpdate,
    ApplicationQuestionUpdate,
)

router = APIRouter(
    dependencies=[Depends(require_carrier_permission("applications.manage_questions"))]
)
logger = structlog.get_logger()


async def _load_question(
    db: AsyncSessionDep, client_id: int, question_id: int
) -> CarrierApplicationQuestion:
    """Fetch one question, 404ing if it belongs to another carrier.

    Tenant scoping is in the WHERE clause rather than an assertion after the
    fetch, so a guessed id from another carrier is indistinguishable from a
    deleted one.
    """
    result = await db.exec(
        select(CarrierApplicationQuestion).where(
            CarrierApplicationQuestion.id == question_id,
            CarrierApplicationQuestion.client_id == client_id,
        )
    )
    question = result.first()
    if question is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Question not found"
        )
    return question


def _to_set(client, questions) -> ApplicationQuestionSet:
    return ApplicationQuestionSet(
        enabled=questions_service.is_enabled(client),
        questions=[
            ApplicationQuestionRead.model_validate(q, from_attributes=True)
            for q in questions
        ],
    )


@router.get(
    "",
    response_model=ApplicationQuestionSet,
    operation_id="get_application_questions",
)
async def get_application_questions(
    db: AsyncSessionDep,
    client: ClientDep,
) -> Any:
    """The carrier's question set plus its on/off switch.

    Seeds a starter set on first read, so a recruiter opening the card meets
    three editable examples rather than an empty state that gives no clue what
    a good question looks like. Seeding does NOT switch the feature on — the
    application only grows a step when someone deliberately enables it.
    """
    questions = await questions_service.ensure_seeded(db, client.id)
    return _to_set(client, questions)


@router.patch(
    "",
    response_model=ApplicationQuestionSet,
    operation_id="update_application_questions_settings",
)
async def update_application_questions_settings(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: ApplicationQuestionSetUpdate,
) -> Any:
    """Switch the extra questions on or off for this carrier."""
    await questions_service.set_enabled(db, client, body.enabled)
    questions = await questions_service.list_questions(db, client.id)
    logger.info(
        "application_questions.toggled",
        client_id=client.id,
        enabled=body.enabled,
        user_id=current_user.id,
    )
    return _to_set(client, questions)


@router.post(
    "",
    response_model=ApplicationQuestionRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="create_application_question",
)
async def create_application_question(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: ApplicationQuestionCreate,
) -> Any:
    """Append a question to the end of the carrier's list."""
    try:
        question = await questions_service.create_question(
            db,
            client_id=client.id,
            prompt=body.prompt,
            question_type=body.question_type,
            options=body.options,
        )
    except questions_service.QuestionLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except questions_service.InvalidQuestionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    logger.info(
        "application_questions.created",
        client_id=client.id,
        question_id=question.id,
        user_id=current_user.id,
    )
    return question


@router.patch(
    "/{question_id}",
    response_model=ApplicationQuestionRead,
    operation_id="update_application_question",
)
async def update_application_question(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    question_id: int,
    body: ApplicationQuestionUpdate,
) -> Any:
    """Edit one question's wording, type, options, or active flag."""
    question = await _load_question(db, client.id, question_id)
    try:
        updated = await questions_service.update_question(
            db,
            question,
            prompt=body.prompt,
            question_type=body.question_type,
            options=body.options,
            active=body.active,
        )
    except questions_service.InvalidQuestionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    logger.info(
        "application_questions.updated",
        client_id=client.id,
        question_id=question_id,
        user_id=current_user.id,
    )
    return updated


@router.post(
    "/reorder",
    response_model=list[ApplicationQuestionRead],
    operation_id="reorder_application_questions",
)
async def reorder_application_questions(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: ApplicationQuestionReorder,
) -> Any:
    """Apply a drag-and-drop reorder of the carrier's questions.

    Ids belonging to another carrier are ignored rather than rejected: the
    service reorders only rows it loaded for ``client.id``, so a foreign id is
    a no-op on both carriers.
    """
    questions = await questions_service.reorder_questions(
        db, client.id, body.ordered_ids
    )
    logger.info(
        "application_questions.reordered",
        client_id=client.id,
        count=len(questions),
        user_id=current_user.id,
    )
    return questions


@router.delete(
    "/{question_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="delete_application_question",
)
async def delete_application_question(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    question_id: int,
) -> None:
    """Delete a question, and with it every answer drivers gave to it.

    Deleting is destructive by design: a question a carrier no longer asks
    should not keep haunting candidate profiles with answers to something the
    recruiter reading them can no longer see the wording of. Deactivating
    (``active=false``) is the non-destructive option.
    """
    question = await _load_question(db, client.id, question_id)
    await questions_service.delete_question(db, question)
    logger.info(
        "application_questions.deleted",
        client_id=client.id,
        question_id=question_id,
        user_id=current_user.id,
    )
