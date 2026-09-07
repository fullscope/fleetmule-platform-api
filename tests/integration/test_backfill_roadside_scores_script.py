"""Integration tests for scripts/backfill_roadside_scores.py.

The script exists to clear a *fabricated* roadside score — the flat 85 the old
no-data branch wrote. 85 is also a perfectly reachable computed score, so the
selection cannot be "score == 85": doing that would overwrite scores drivers
earned from real inspections. These tests pin the distinction, because getting
it wrong corrupts data and nothing downstream would flag it.

``_find_fabricated`` is called directly with the suite's session, matching
tests/integration/test_pev_cleanup_script.py.
"""

from datetime import UTC, date, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.fmcsa import FmcsaInspection
from fleetmule_core.models.user import User, UserRole
from sqlalchemy.ext.asyncio import AsyncSession

from scripts.backfill_roadside_scores import _WINDOW_DAYS, _find_fabricated
from src.core.security import get_password_hash

_usdot = 8300


def _next_usdot() -> str:
    global _usdot
    _usdot += 1
    return str(_usdot)


async def _make_carrier(db: AsyncSession) -> Client:
    user = User(
        email=f"road{_next_usdot()}@example.com",
        first_name="Road",
        last_name="Side",
        hashed_password=get_password_hash("password123"),
        role=UserRole.admin,
        is_active=True,
    )
    await user.save(db)
    carrier = Client(
        name="Roadside Co",
        usdot_number=_next_usdot(),
        owner_id=user.id,
    )
    await carrier.save(db)
    return carrier


async def _make_driver(
    db: AsyncSession,
    client_id: int,
    *,
    score: int | None,
    archived: bool = False,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Road",
        last_name="Driver",
        lifecycle_stage=LifecycleStage.screening,
        safety_score_roadside_inspection=score,
        archived_at=datetime.now(UTC) if archived else None,
    )
    await driver.save(db)
    return driver


async def _make_inspection(
    db: AsyncSession, carrier: Client, driver: Driver, *, days_ago: int
) -> None:
    insp = FmcsaInspection(
        client_id=carrier.id,
        carrier_usdot=carrier.usdot_number,
        report_number=f"RPT-{driver.id}-{days_ago}",
        inspection_date=date.today() - timedelta(days=days_ago),
        driver_id=driver.id,
    )
    await insp.save(db)


class TestFindFabricatedRoadsideScores:
    @pytest.mark.asyncio
    async def test_flags_85_with_no_inspections(self, db: AsyncSession):
        carrier = await _make_carrier(db)
        driver = await _make_driver(db, carrier.id, score=85)

        assert driver.id in await _find_fabricated(db, carrier.id)

    @pytest.mark.asyncio
    async def test_does_not_flag_85_earned_from_a_real_inspection(
        self, db: AsyncSession
    ):
        """The trap: an 85 computed from real inspections is a correct score."""
        carrier = await _make_carrier(db)
        driver = await _make_driver(db, carrier.id, score=85)
        await _make_inspection(db, carrier, driver, days_ago=30)

        assert driver.id not in await _find_fabricated(db, carrier.id)

    @pytest.mark.asyncio
    async def test_flags_85_whose_only_inspection_predates_the_window(
        self, db: AsyncSession
    ):
        """Outside the scoring window is the same as no data to the scorer, so
        an 85 sitting on top of it is still fabricated."""
        carrier = await _make_carrier(db)
        driver = await _make_driver(db, carrier.id, score=85)
        await _make_inspection(db, carrier, driver, days_ago=_WINDOW_DAYS + 40)

        assert driver.id in await _find_fabricated(db, carrier.id)

    @pytest.mark.asyncio
    async def test_does_not_flag_archived_drivers(self, db: AsyncSession):
        carrier = await _make_carrier(db)
        driver = await _make_driver(db, carrier.id, score=85, archived=True)

        assert driver.id not in await _find_fabricated(db, carrier.id)

    @pytest.mark.asyncio
    async def test_does_not_flag_other_scores_or_null(self, db: AsyncSession):
        carrier = await _make_carrier(db)
        other = await _make_driver(db, carrier.id, score=70)
        empty = await _make_driver(db, carrier.id, score=None)

        found = await _find_fabricated(db, carrier.id)
        assert other.id not in found
        assert empty.id not in found

    @pytest.mark.asyncio
    async def test_client_id_scopes_the_search(self, db: AsyncSession):
        a = await _make_carrier(db)
        b = await _make_carrier(db)
        in_a = await _make_driver(db, a.id, score=85)
        in_b = await _make_driver(db, b.id, score=85)

        found_a = await _find_fabricated(db, a.id)
        assert in_a.id in found_a
        assert in_b.id not in found_a
        assert in_b.id in await _find_fabricated(db, None)
