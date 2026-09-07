"""Integration tests for scripts/backfill_roadside_scores.py.

The script exists to clear a *fabricated* roadside score — the flat 85 the old
no-data branch wrote. 85 is also a perfectly reachable computed score, so the
selection cannot be "score == 85": doing that would overwrite scores drivers
earned from real inspections. These tests pin the distinction, because getting
it wrong corrupts data and nothing downstream would flag it.

``_find_fabricated`` is called directly with the suite's session, matching
tests/integration/test_pev_cleanup_script.py. It delegates the "is this score
real?" question to ``compute_roadside_inspection_score``, so these cases are
written in terms of inspection data rather than of a window length the script
no longer knows about.

Two other silent failures are pinned below. The write pass must pass each
driver's own carrier weights — omitting them does not raise, it writes a
composite the nightly would never write — and it must render a failure an
operator can act on, which a bare ``TimeoutError`` does not do by default.
``_recompute`` opens its own sessions, so those cases drive it with a fake
session rather than the suite's.
"""

from datetime import UTC, date, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.fmcsa import FmcsaInspection
from fleetmule_core.models.user import User, UserRole
from sqlalchemy.ext.asyncio import AsyncSession

from scripts.backfill_roadside_scores import _describe, _find_fabricated
from src.core.security import get_password_hash


def _ids(rows: list[tuple[int, int | None]]) -> list[int]:
    """_find_fabricated returns (driver_id, client_id); these cases assert ids."""
    return [driver_id for driver_id, _ in rows]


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

        assert driver.id in _ids(await _find_fabricated(db, carrier.id))

    @pytest.mark.asyncio
    async def test_does_not_flag_85_earned_from_a_real_inspection(
        self, db: AsyncSession
    ):
        """The trap: an 85 computed from real inspections is a correct score."""
        carrier = await _make_carrier(db)
        driver = await _make_driver(db, carrier.id, score=85)
        await _make_inspection(db, carrier, driver, days_ago=30)

        assert driver.id not in _ids(await _find_fabricated(db, carrier.id))

    @pytest.mark.asyncio
    async def test_flags_85_whose_only_inspection_is_far_outside_any_window(
        self, db: AsyncSession
    ):
        """An inspection old enough that the scorer ignores it is the same as no
        data, so an 85 sitting on top of it is still fabricated. Three years is
        chosen to be unambiguously outside the window rather than to encode it —
        the script no longer carries a copy of that number and neither does this
        test."""
        carrier = await _make_carrier(db)
        driver = await _make_driver(db, carrier.id, score=85)
        await _make_inspection(db, carrier, driver, days_ago=3 * 365)

        assert driver.id in _ids(await _find_fabricated(db, carrier.id))

    @pytest.mark.asyncio
    async def test_does_not_flag_archived_drivers(self, db: AsyncSession):
        carrier = await _make_carrier(db)
        driver = await _make_driver(db, carrier.id, score=85, archived=True)

        assert driver.id not in _ids(await _find_fabricated(db, carrier.id))

    @pytest.mark.asyncio
    async def test_does_not_flag_other_scores_or_null(self, db: AsyncSession):
        carrier = await _make_carrier(db)
        other = await _make_driver(db, carrier.id, score=70)
        empty = await _make_driver(db, carrier.id, score=None)

        found = _ids(await _find_fabricated(db, carrier.id))
        assert other.id not in found
        assert empty.id not in found

    @pytest.mark.asyncio
    async def test_client_id_scopes_the_search(self, db: AsyncSession):
        a = await _make_carrier(db)
        b = await _make_carrier(db)
        in_a = await _make_driver(db, a.id, score=85)
        in_b = await _make_driver(db, b.id, score=85)

        found_a = _ids(await _find_fabricated(db, a.id))
        assert in_a.id in found_a
        assert in_b.id not in found_a
        assert in_b.id in _ids(await _find_fabricated(db, None))


class TestExceptionRendering:
    """An operator reads this output to find out what broke."""

    def test_an_exception_with_a_message_keeps_it(self):
        assert _describe(ValueError("connection reset")) == (
            "ValueError: connection reset"
        )

    def test_a_bare_timeout_does_not_render_a_dangling_colon(self):
        """A statement or connection timeout is one of the likelier failures
        here, and str() on it is empty — the naive f-string prints
        "TimeoutError: " and names nothing."""
        assert _describe(TimeoutError()) == "TimeoutError"

    def test_a_whitespace_only_message_is_treated_as_absent(self):
        assert _describe(RuntimeError("   ")) == "RuntimeError"


class TestRecomputeUsesPerCarrierWeights:
    """The composite is weighted per carrier, and the recompute must say so.

    ``update_driver_all_scores`` accepts ``weights=None`` happily and falls back
    to the platform defaults, so omitting them does not fail — it writes an
    ``overall_driver_score`` the nightly would never write, for exactly the
    carriers that bothered to configure weights. Nothing downstream flags that,
    which is why it is pinned here.
    """

    @pytest.mark.asyncio
    async def test_each_driver_is_recomputed_with_its_own_carrier_weights(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import contextlib

        from scripts import backfill_roadside_scores as script

        @contextlib.asynccontextmanager
        async def _fake_db():
            class _Session:
                """Only what _recompute touches: a savepoint and a commit."""

                @contextlib.asynccontextmanager
                async def begin_nested(self):
                    yield None

                async def commit(self):
                    return None

            yield _Session()

        carrier_weights = {
            7: {"samsara": 0.10, "mvr": 0.10, "psp": 0.10, "roadside": 0.70},
            9: None,
        }
        seen: list[tuple[int, dict | None]] = []

        async def _fake_load(db, client_id):
            return carrier_weights[client_id]

        async def _fake_update(db, driver_id, *, weights=None):
            seen.append((driver_id, weights))

        monkeypatch.setattr(script, "get_async_db", _fake_db)
        monkeypatch.setattr(script, "_load_carrier_weights", _fake_load)
        monkeypatch.setattr(script, "update_driver_all_scores", _fake_update)

        corrected, failed = await script._recompute([(101, 7), (102, 9), (103, 7)])

        assert (corrected, failed) == (3, 0)
        assert seen == [
            (101, carrier_weights[7]),
            (102, None),
            (103, carrier_weights[7]),
        ]

    @pytest.mark.asyncio
    async def test_carrier_weights_are_loaded_once_per_carrier(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A fleet is one carrier repeated; re-reading its settings per driver
        turns a per-group lookup into a per-row one."""
        import contextlib

        from scripts import backfill_roadside_scores as script

        @contextlib.asynccontextmanager
        async def _fake_db():
            class _Session:
                """Only what _recompute touches: a savepoint and a commit."""

                @contextlib.asynccontextmanager
                async def begin_nested(self):
                    yield None

                async def commit(self):
                    return None

            yield _Session()

        loads: list[int | None] = []

        async def _fake_load(db, client_id):
            loads.append(client_id)
            return None

        async def _fake_update(db, driver_id, *, weights=None):
            return None

        monkeypatch.setattr(script, "get_async_db", _fake_db)
        monkeypatch.setattr(script, "_load_carrier_weights", _fake_load)
        monkeypatch.setattr(script, "update_driver_all_scores", _fake_update)

        await script._recompute([(1, 7), (2, 7), (3, 7), (4, 8)])

        assert loads == [7, 8]
