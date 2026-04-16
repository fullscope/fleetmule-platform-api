"""Integration tests for scripts/cleanup_orphan_pev.py.

Tests call find_orphan_pev_rows() directly so they don't need subprocess.
The function is pure async and uses the same in-memory SQLite session as the
rest of the test suite.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.driver_application import (
    DriverApplication,
    EmploymentHistory,
)
from fleetmule_core.models.pev import PevRequest, PevRequestStatus
from fleetmule_core.models.user import User, UserRole
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from scripts.cleanup_orphan_pev import OrphanPevResult, find_orphan_pev_rows
from src.core.security import get_password_hash

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_usdot_counter = 7000


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


async def _make_user(db: AsyncSession, *, email: str = "cleanup@example.com") -> User:
    user = User(
        email=email,
        first_name="Cleanup",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=UserRole.admin,
        is_active=True,
    )
    await user.save(db)
    return user


async def _make_carrier(db: AsyncSession, user: User, *, usdot: str) -> Client:
    carrier = Client(
        name="Cleanup Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    return carrier


async def _make_driver(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Cleanup",
        last_name="Driver",
        lifecycle_stage=LifecycleStage.screening,
    )
    await driver.save(db)
    app = DriverApplication(
        driver_id=driver.id,
        first_name="Cleanup",
        last_name="Driver",
    )
    await app.save(db)
    return driver


async def _make_employment_history(
    db: AsyncSession,
    application_id: int,
    *,
    employer_name: str = "Test Co",
    employer_email: str | None = "hr@test.example.com",
) -> EmploymentHistory:
    entry = EmploymentHistory(
        driver_application_id=application_id,
        employer_name=employer_name,
        employer_email=employer_email,
        employer_phone="555-000-1111",
        employer_address="1 Test St",
        employer_city="Austin",
        employer_state="TX",
        position_held="Driver",
    )
    await entry.save(db)
    return entry


async def _make_pev(
    db: AsyncSession,
    driver_id: int,
    client_id: int,
    employment_history_id: int | None,
    *,
    employer_name: str | None = "Test Co",
    status: PevRequestStatus = PevRequestStatus.pending,
) -> PevRequest:
    pev = PevRequest(
        driver_id=driver_id,
        client_id=client_id,
        employment_history_id=employment_history_id,
        employer_name=employer_name,
        employer_email="hr@test.example.com",
        status=status,
    )
    await pev.save(db)
    return pev


# ---------------------------------------------------------------------------
# TestFindOrphanPevRowsNullFk
# ---------------------------------------------------------------------------


class TestFindOrphanPevRowsNullFk:
    """Bucket 1: rows with NULL employment_history_id."""

    @pytest.mark.asyncio
    async def test_finds_null_fk_pending_rows(self, db: AsyncSession):
        """find_orphan_pev_rows returns pending rows with NULL FK in bucket 1."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver = await _make_driver(db, carrier.id)

        orphan = await _make_pev(
            db, driver.id, carrier.id, None, status=PevRequestStatus.pending
        )

        result = await find_orphan_pev_rows(db, client_id=carrier.id)

        assert any(r.id == orphan.id for r in result.null_fk_pending)
        assert orphan.id not in {r.id for r in result.stale_fk}

    @pytest.mark.asyncio
    async def test_null_fk_excludes_non_pending_by_default(self, db: AsyncSession):
        """Sent rows with NULL FK are NOT returned unless --include-non-pending."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver = await _make_driver(db, carrier.id)

        sent_orphan = await _make_pev(
            db, driver.id, carrier.id, None, status=PevRequestStatus.sent
        )

        result = await find_orphan_pev_rows(db, client_id=carrier.id)

        assert sent_orphan.id not in {r.id for r in result.null_fk_pending}

    @pytest.mark.asyncio
    async def test_null_fk_includes_non_pending_when_flag_set(self, db: AsyncSession):
        """Sent rows with NULL FK appear in bucket 1 when include_non_pending=True."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver = await _make_driver(db, carrier.id)

        sent_orphan = await _make_pev(
            db, driver.id, carrier.id, None, status=PevRequestStatus.sent
        )

        result = await find_orphan_pev_rows(
            db, client_id=carrier.id, include_non_pending=True
        )

        assert any(r.id == sent_orphan.id for r in result.null_fk_pending)


# ---------------------------------------------------------------------------
# TestFindOrphanPevRowsEmptyEmployerName
# ---------------------------------------------------------------------------


class TestFindOrphanPevRowsEmptyEmployerName:
    """Bucket 2: rows with NULL or empty employer_name."""

    @pytest.mark.asyncio
    async def test_finds_null_employer_name_pending_rows(self, db: AsyncSession):
        """Pending rows with NULL employer_name appear in bucket 2."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver = await _make_driver(db, carrier.id)

        # Get the driver's application id for employment history
        from sqlmodel import select as sa_select

        app_result = await db.execute(
            sa_select(DriverApplication).where(DriverApplication.driver_id == driver.id)
        )
        app = app_result.scalars().first()
        entry = await _make_employment_history(db, app.id)

        no_name_pev = await _make_pev(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name=None,
            status=PevRequestStatus.pending,
        )

        result = await find_orphan_pev_rows(db, client_id=carrier.id)

        assert any(r.id == no_name_pev.id for r in result.empty_employer_name_pending)

    @pytest.mark.asyncio
    async def test_finds_empty_string_employer_name_pending_rows(
        self, db: AsyncSession
    ):
        """Pending rows with empty-string employer_name appear in bucket 2."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver = await _make_driver(db, carrier.id)

        from sqlmodel import select as sa_select

        app_result = await db.execute(
            sa_select(DriverApplication).where(DriverApplication.driver_id == driver.id)
        )
        app = app_result.scalars().first()
        entry = await _make_employment_history(db, app.id)

        empty_name_pev = await _make_pev(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="",
            status=PevRequestStatus.pending,
        )

        result = await find_orphan_pev_rows(db, client_id=carrier.id)

        assert any(
            r.id == empty_name_pev.id for r in result.empty_employer_name_pending
        )


# ---------------------------------------------------------------------------
# TestFindOrphanPevRowsStaleFk
# ---------------------------------------------------------------------------


class TestFindOrphanPevRowsStaleFk:
    """Bucket 3: rows whose employment_history_id points to a deleted row."""

    @pytest.mark.asyncio
    async def test_finds_stale_fk_rows(self, db: AsyncSession):
        """Rows referencing a deleted EmploymentHistory entry appear in bucket 3."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver = await _make_driver(db, carrier.id)

        from sqlmodel import select as sa_select

        app_result = await db.execute(
            sa_select(DriverApplication).where(DriverApplication.driver_id == driver.id)
        )
        app = app_result.scalars().first()
        entry = await _make_employment_history(db, app.id)
        entry_id = entry.id

        pev = await _make_pev(
            db,
            driver.id,
            carrier.id,
            entry_id,
            status=PevRequestStatus.sent,
        )

        # Simulate a stale FK: manually null out the entry from the DB but keep
        # the pev_request row pointing to the now-missing ID.
        # We do this by deleting the EmploymentHistory row directly and then
        # manually re-setting the FK on the PEV row (bypassing SET NULL).
        await db.delete(entry)
        await db.flush()
        # Force the FK to point to the deleted ID (simulates bad data or migration edge)
        pev.employment_history_id = entry_id
        await pev.save(db)

        result = await find_orphan_pev_rows(db, client_id=carrier.id)

        assert any(r.id == pev.id for r in result.stale_fk)

    @pytest.mark.asyncio
    async def test_healthy_rows_not_in_stale_bucket(self, db: AsyncSession):
        """Rows with a valid employment_history_id do NOT appear in bucket 3."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver = await _make_driver(db, carrier.id)

        from sqlmodel import select as sa_select

        app_result = await db.execute(
            sa_select(DriverApplication).where(DriverApplication.driver_id == driver.id)
        )
        app = app_result.scalars().first()
        entry = await _make_employment_history(db, app.id)

        healthy_pev = await _make_pev(
            db,
            driver.id,
            carrier.id,
            entry.id,
            status=PevRequestStatus.pending,
        )

        result = await find_orphan_pev_rows(db, client_id=carrier.id)

        assert healthy_pev.id not in {r.id for r in result.stale_fk}


# ---------------------------------------------------------------------------
# TestFindOrphanPevRowsFiltering
# ---------------------------------------------------------------------------


class TestFindOrphanPevRowsFiltering:
    """Tests for client_id / driver_id / pev_id scoping filters."""

    @pytest.mark.asyncio
    async def test_client_id_filter_isolates_results(self, db: AsyncSession):
        """Results from carrier A do not appear when filtering by carrier B."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier_a = await _make_carrier(db, user, usdot=_next_usdot())
        carrier_b = await _make_carrier(db, user, usdot=_next_usdot())
        driver_a = await _make_driver(db, carrier_a.id)
        driver_b = await _make_driver(db, carrier_b.id)

        # Orphan in carrier A
        orphan_a = await _make_pev(
            db, driver_a.id, carrier_a.id, None, status=PevRequestStatus.pending
        )

        # Healthy row in carrier B
        from sqlmodel import select as sa_select

        app_result = await db.execute(
            sa_select(DriverApplication).where(
                DriverApplication.driver_id == driver_b.id
            )
        )
        app_b = app_result.scalars().first()
        entry_b = await _make_employment_history(db, app_b.id)
        await _make_pev(
            db, driver_b.id, carrier_b.id, entry_b.id, status=PevRequestStatus.pending
        )

        result = await find_orphan_pev_rows(db, client_id=carrier_b.id)

        # Orphan from carrier A must not appear
        all_ids = {r.id for r in result.all_rows}
        assert orphan_a.id not in all_ids

    @pytest.mark.asyncio
    async def test_driver_id_filter_isolates_results(self, db: AsyncSession):
        """Filtering by driver_id returns only that driver's orphans."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver_1 = await _make_driver(db, carrier.id)
        driver_2 = await _make_driver(db, carrier.id)

        orphan_1 = await _make_pev(
            db, driver_1.id, carrier.id, None, status=PevRequestStatus.pending
        )
        orphan_2 = await _make_pev(
            db, driver_2.id, carrier.id, None, status=PevRequestStatus.pending
        )

        result = await find_orphan_pev_rows(db, driver_id=driver_1.id)

        ids = {r.id for r in result.all_rows}
        assert orphan_1.id in ids
        assert orphan_2.id not in ids

    @pytest.mark.asyncio
    async def test_pev_id_filter_returns_single_row(self, db: AsyncSession):
        """Filtering by pev_id returns at most that one row."""
        user = await _make_user(db, email=f"u{_next_usdot()}@x.com")
        carrier = await _make_carrier(db, user, usdot=_next_usdot())
        driver = await _make_driver(db, carrier.id)

        orphan_a = await _make_pev(
            db, driver.id, carrier.id, None, status=PevRequestStatus.pending
        )
        orphan_b = await _make_pev(
            db, driver.id, carrier.id, None, status=PevRequestStatus.pending
        )

        result = await find_orphan_pev_rows(db, pev_id=orphan_a.id)

        ids = {r.id for r in result.all_rows}
        assert orphan_a.id in ids
        assert orphan_b.id not in ids


# ---------------------------------------------------------------------------
# TestOrphanPevResultAllRows
# ---------------------------------------------------------------------------


class TestOrphanPevResultAllRows:
    """Tests for OrphanPevResult.all_rows deduplication."""

    def test_all_rows_deduplicates_across_buckets(self):
        """A row appearing in multiple buckets is returned only once in all_rows."""

        # Create a minimal PevRequest-like object with just an id attribute
        class FakePev:
            def __init__(self, id):
                self.id = id
                self.status = PevRequestStatus.pending
                self.employer_name = None
                self.employment_history_id = None
                self.driver_id = 1
                self.client_id = 1

        row = FakePev(id=42)

        result = OrphanPevResult(
            null_fk_pending=[row],
            empty_employer_name_pending=[row],  # same object in both buckets
            stale_fk=[],
        )

        assert len(result.all_rows) == 1
        assert result.all_rows[0].id == 42

    def test_all_rows_empty_when_no_orphans(self):
        """all_rows is empty when all three buckets are empty."""
        result = OrphanPevResult()
        assert result.all_rows == []
