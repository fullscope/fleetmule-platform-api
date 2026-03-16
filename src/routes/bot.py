# TODO: remove — temporary bot integration
from datetime import datetime
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import or_, select

from src.db.models.client import Client
from src.db.models.driver import Driver, LifecycleStage
from src.db.session import get_db
from src.settings import get_settings

logger = structlog.get_logger()

# TODO: remove — temporary bot integration
AsyncSessionDep = Annotated[AsyncSession, Depends(get_db)]


# TODO: remove — temporary bot integration
async def verify_bot_api_key(
    x_bot_api_key: Annotated[str | None, Header(alias="X-Bot-Api-Key")] = None,
) -> None:
    """Verify the bot API key supplied in the X-Bot-Api-Key header."""
    expected = get_settings().BOT_API_KEY
    if not x_bot_api_key or not expected or x_bot_api_key != expected:
        logger.warning("bot_api_key_invalid")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bot API key",
        )


# TODO: remove — temporary bot integration
router = APIRouter(dependencies=[Depends(verify_bot_api_key)])


# TODO: remove — temporary bot integration
class BotDriverSummary(BaseModel):
    """Summary of a driver for bot responses."""

    id: int
    name: str
    phone: str | None
    email: str | None
    client_name: str | None
    status: str | None
    lifecycle_stage: str | None
    application_status: str | None
    application_progress: int | None
    application_link_sent: bool
    application_link_last_sent_at: datetime | None
    application_link_sent_count: int | None
    application_link_last_sent_via: str | None
    application_consent_status: str | None
    mvr_status: str | None
    checkr_background_status: str | None
    clearinghouse_status: str | None
    drug_test_status: str | None
    orientation_status: str | None
    road_test_status: str | None
    contract_status: str | None
    hired_date: datetime | None
    is_archived: bool
    created_at: datetime | None


# TODO: remove — temporary bot integration
class BotSearchResponse(BaseModel):
    """Response for bot driver search."""

    drivers: list[BotDriverSummary]
    total: int


# TODO: remove — temporary bot integration
class BotPipelineResponse(BaseModel):
    """Pipeline overview counts by lifecycle stage."""

    pipeline: dict[str, int]
    total_candidates: int
    total_drivers: int


# TODO: remove — temporary bot integration
class BotPipelineStageResponse(BaseModel):
    """Drivers in a specific pipeline stage."""

    stage: str
    drivers: list[BotDriverSummary]
    total: int


# TODO: remove — temporary bot integration
def _driver_to_summary(driver: Driver, client_name: str | None) -> BotDriverSummary:
    """Convert a Driver ORM object to a BotDriverSummary."""
    return BotDriverSummary(
        id=driver.id,
        name=f"{driver.first_name} {driver.last_name}",
        phone=driver.phone,
        email=driver.email,
        client_name=client_name,
        status=driver.status.value if driver.status is not None else None,
        lifecycle_stage=(
            driver.lifecycle_stage.value if driver.lifecycle_stage is not None else None
        ),
        application_status=(
            driver.application_status.value
            if driver.application_status is not None
            else None
        ),
        application_progress=driver.application_progress,
        application_link_sent=driver.application_link_last_sent_at is not None,
        application_link_last_sent_at=driver.application_link_last_sent_at,
        application_link_sent_count=driver.application_link_sent_count,
        application_link_last_sent_via=driver.application_link_last_sent_via,
        application_consent_status=(
            driver.application_consent_status.value
            if driver.application_consent_status is not None
            else None
        ),
        mvr_status=driver.mvr_status,
        checkr_background_status=driver.checkr_background_status,
        clearinghouse_status=driver.clearinghouse_status,
        drug_test_status=(
            driver.drug_test_status.value
            if driver.drug_test_status is not None
            else None
        ),
        orientation_status=(
            driver.orientation_status.value
            if driver.orientation_status is not None
            else None
        ),
        road_test_status=(
            driver.road_test_status.value
            if driver.road_test_status is not None
            else None
        ),
        contract_status=(
            driver.contract_status.value if driver.contract_status is not None else None
        ),
        hired_date=driver.hired_date,
        is_archived=driver.archived_at is not None,
        created_at=driver.created_at,
    )


@router.get("/health")
async def bot_health_check():
    """Health check for the bot integration router."""
    return {"status": "ok"}


# TODO: remove — temporary bot integration
@router.get("/drivers/search", response_model=BotSearchResponse)
async def bot_search_drivers(
    db: AsyncSessionDep,
    q: str,
    client_id: int,
) -> BotSearchResponse:
    """
    Search drivers by name, email, or phone for a given client.
    Returns up to 10 results including archived drivers.
    """
    pattern = f"%{q}%"
    stmt = (
        select(Driver, Client.name)
        .join(Client, Client.id == Driver.client_id)
        .where(Driver.client_id == client_id)
        .where(
            or_(
                Driver.first_name.ilike(pattern),
                Driver.last_name.ilike(pattern),
                Driver.email.ilike(pattern),
                Driver.phone.ilike(pattern),
            )
        )
        .limit(10)
    )

    result = await db.execute(stmt)
    rows = result.all()

    summaries = [
        _driver_to_summary(driver, client_name) for driver, client_name in rows
    ]
    return BotSearchResponse(drivers=summaries, total=len(summaries))


# TODO: remove — temporary bot integration
@router.get("/drivers/pipeline")
async def bot_driver_pipeline(
    db: AsyncSessionDep,
    client_id: int,
    stage: str | None = None,
) -> BotPipelineResponse | BotPipelineStageResponse:
    """
    Return pipeline overview counts or drivers for a specific stage.

    If no stage is provided, returns counts per lifecycle_stage for non-archived drivers.
    If a stage is provided, returns up to 20 non-archived drivers at that stage.
    """
    if stage is None:
        # Return counts per stage
        count_stmt = (
            select(Driver.lifecycle_stage, func.count(Driver.id))
            .where(Driver.client_id == client_id)
            .where(Driver.archived_at.is_(None))
            .group_by(Driver.lifecycle_stage)
        )
        count_result = await db.execute(count_stmt)
        rows = count_result.all()

        pipeline: dict[str, int] = {}
        for lifecycle_stage, count in rows:
            stage_key = (
                lifecycle_stage.value if lifecycle_stage is not None else "unknown"
            )
            pipeline[stage_key] = count

        candidate_stages = {
            LifecycleStage.lead.value,
            LifecycleStage.screening.value,
            LifecycleStage.background_check.value,
            LifecycleStage.offer.value,
            LifecycleStage.onboarding.value,
        }
        total_candidates = sum(
            count
            for stage_key, count in pipeline.items()
            if stage_key in candidate_stages
        )
        total_drivers = sum(pipeline.values())

        return BotPipelineResponse(
            pipeline=pipeline,
            total_candidates=total_candidates,
            total_drivers=total_drivers,
        )

    # Return drivers at a specific stage
    stage_stmt = (
        select(Driver, Client.name)
        .join(Client, Client.id == Driver.client_id)
        .where(Driver.client_id == client_id)
        .where(Driver.archived_at.is_(None))
        .where(Driver.lifecycle_stage == stage)
        .limit(20)
    )

    stage_result = await db.execute(stage_stmt)
    stage_rows = stage_result.all()

    summaries = [
        _driver_to_summary(driver, client_name) for driver, client_name in stage_rows
    ]
    return BotPipelineStageResponse(
        stage=stage,
        drivers=summaries,
        total=len(summaries),
    )


@router.get("/groups/check")
async def check_group_allowed(
    db: AsyncSessionDep,
    telegram_group_id: str,
) -> dict:
    """Check if a Telegram group is whitelisted for any client.
    Used by the bot to verify group authorization on join."""
    from src.db.models.bot_allowed_group import BotAllowedGroup

    stmt = select(BotAllowedGroup).where(
        BotAllowedGroup.telegram_group_id == telegram_group_id,
        BotAllowedGroup.is_active == True,  # noqa: E712
    )
    result = await db.execute(stmt)
    group = result.scalars().first()

    if group:
        return {"allowed": True, "client_id": group.client_id}
    return {"allowed": False, "client_id": None}


@router.get("/dm/check")
async def check_dm_allowed(
    db: AsyncSessionDep,
    telegram_user_id: str,
) -> dict:
    """Check if a Telegram user is allowed to DM the bot.

    Passes if:
    1. The telegram_user_id matches an active admin/super_admin user (bypass — no whitelist needed), or
    2. The telegram_user_id is explicitly whitelisted in bot_allowed_dms for any client.
    """
    from src.db.models.bot_allowed_dm import BotAllowedDM
    from src.db.models.user import User, UserRole

    # 1. Admin / super_admin bypass
    admin_result = await db.execute(
        select(User).where(
            User.telegram_chat_id == telegram_user_id,
            or_(User.role == UserRole.admin, User.role == UserRole.super_admin),
            User.is_active == True,  # noqa: E712
        )
    )
    if admin_result.scalars().first():
        return {"allowed": True, "client_id": None}

    # 2. Explicit whitelist
    dm_result = await db.execute(
        select(BotAllowedDM).where(
            BotAllowedDM.telegram_user_id == telegram_user_id,
            BotAllowedDM.is_active == True,  # noqa: E712
        )
    )
    dm = dm_result.scalars().first()
    if dm:
        return {"allowed": True, "client_id": dm.client_id}

    return {"allowed": False, "client_id": None}
