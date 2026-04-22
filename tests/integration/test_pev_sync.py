"""Integration tests for PEV employer-name/email sync behaviour and DELETE endpoint.

Covers:
  1. Rename propagates — updating employer_name/email on a pending PevRequest via
     PUT /candidates/{id}/application/employment/{entry_id} syncs the PevRequest.
  2. Sent rows are frozen — PevRequests that are in 'sent' status are not mutated
     when the employment entry is updated.
  3. Legacy backfill — PevRequests created before the rename feature (no row yet)
     are created by sync_pev_request_for_entry.
  4. Lazy-sync repairs drifted pending rows — the GET /pev/ list endpoint
     (_sync_pev_with_employment) fixes drifted employer_name/email on pending rows.
  5. Lazy-sync leaves sent rows alone — the list endpoint does not touch rows
     whose status is 'sent', 'completed', or 'voided'.

Implementation note: tests that exercise code paths triggered by HTTP requests
to the list endpoint need to flush the session and expunge the DriverApplication
(and its employment_history entries) from the session identity map before making
the HTTP call.  Without this, SQLAlchemy's identity map returns the stale
in-memory DriverApplication object (whose employment_history list was populated
at construction time as empty), so selectinload inside _sync_pev_with_employment
skips the secondary DB query and the employment_history appears empty.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.driver_application import (
    DriverApplication,
    EmploymentHistory,
)
from fleetmule_core.models.pev import PevAttempt, PevRequest, PevRequestStatus
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# Shared helpers (self-contained so this file has no import dep on test_pev.py)
# ---------------------------------------------------------------------------

_usdot_counter = 9000


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


async def _make_carrier(db: AsyncSession, user: User, *, usdot: str) -> Client:
    carrier = Client(
        name="Sync Test Carrier",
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


async def _make_driver_with_application(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "John",
    last_name: str = "Driver",
) -> tuple[Driver, DriverApplication]:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        lifecycle_stage=LifecycleStage.screening,
    )
    await driver.save(db)
    app = DriverApplication(
        driver_id=driver.id,
        first_name=first_name,
        last_name=last_name,
    )
    await app.save(db)
    return driver, app


async def _make_employment_history(
    db: AsyncSession,
    application_id: int,
    *,
    employer_name: str = "Old Trucking Co",
    employer_email: str | None = "hr@oldtrucking.example.com",
) -> EmploymentHistory:
    entry = EmploymentHistory(
        driver_application_id=application_id,
        employer_name=employer_name,
        employer_email=employer_email,
        employer_phone="555-111-2222",
        employer_address="100 Main St",
        employer_city="Dallas",
        employer_state="TX",
        position_held="Driver",
    )
    await entry.save(db)
    return entry


async def _make_pev_request(
    db: AsyncSession,
    driver_id: int,
    client_id: int,
    employment_history_id: int,
    *,
    employer_name: str = "Old Trucking Co",
    employer_email: str | None = "hr@oldtrucking.example.com",
    status: PevRequestStatus = PevRequestStatus.pending,
) -> PevRequest:
    pev = PevRequest(
        driver_id=driver_id,
        client_id=client_id,
        employment_history_id=employment_history_id,
        employer_name=employer_name,
        employer_email=employer_email,
        status=status,
    )
    await pev.save(db)
    return pev


async def _flush_and_expunge_app(db: AsyncSession, app: DriverApplication) -> None:
    """Flush pending changes and remove the DriverApplication from the session
    identity map.

    This is needed for tests that share the same DB session between the test
    setup code and the HTTP handler.  SQLAlchemy caches the DriverApplication
    in its identity map with an empty ``employment_history`` list (the state at
    construction time).  When the HTTP handler later runs selectinload on the
    same session, SQLAlchemy finds the object in the identity map and considers
    the relationship "already loaded" — skipping the secondary query.  Expunging
    the app forces a fresh DB load, so the selectinload sees the entries we
    created in the test.
    """
    await db.flush()
    # Expunge employment_history entries that might be in the identity map
    result = await db.execute(
        select(EmploymentHistory).where(
            EmploymentHistory.driver_application_id == app.id
        )
    )
    for entry in result.scalars().all():
        db.expunge(entry)
    db.expunge(app)


# ---------------------------------------------------------------------------
# TestPevSyncOnEmployerRename
# ---------------------------------------------------------------------------


class TestPevSyncOnEmployerRename:
    """Scenario 1 & 2: update_application_entry propagates renames to pending PevRequests
    but leaves non-pending rows untouched."""

    @pytest.mark.asyncio
    async def test_rename_propagates_to_pending_pev_request(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT on an employment entry syncs employer_name/email to the pending PevRequest."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Original Co",
            employer_email="original@example.com",
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Original Co",
            employer_email="original@example.com",
            status=PevRequestStatus.pending,
        )

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "employer_name": "Renamed Co",
                "employer_email": "renamed@example.com",
                "employer_city": "Dallas",
                "employer_state": "TX",
            },
        )

        assert resp.status_code == 200

        # Reload from DB to check updated values
        await db.flush()
        db.expunge(pev)
        refreshed_pev = await PevRequest.find(db, pev.id)
        assert refreshed_pev is not None
        assert refreshed_pev.employer_name == "Renamed Co"
        assert refreshed_pev.employer_email == "renamed@example.com"
        assert refreshed_pev.status == PevRequestStatus.pending

    @pytest.mark.asyncio
    async def test_sent_rows_are_frozen_on_employment_update(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT on an employment entry does NOT mutate a PevRequest that is in 'sent' status."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Sent Co",
            employer_email="sent@example.com",
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Sent Co",
            employer_email="sent@example.com",
            status=PevRequestStatus.sent,
        )

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "employer_name": "New Name Co",
                "employer_email": "newname@example.com",
                "employer_city": "Dallas",
                "employer_state": "TX",
            },
        )

        assert resp.status_code == 200

        # The sent PevRequest must remain unchanged
        await db.flush()
        db.expunge(pev)
        refreshed_pev = await PevRequest.find(db, pev.id)
        assert refreshed_pev is not None
        assert refreshed_pev.employer_name == "Sent Co"
        assert refreshed_pev.employer_email == "sent@example.com"
        assert refreshed_pev.status == PevRequestStatus.sent

    @pytest.mark.asyncio
    async def test_completed_rows_are_frozen_on_employment_update(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT on an employment entry does NOT mutate a completed PevRequest."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Completed Co",
            employer_email="completed@example.com",
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Completed Co",
            employer_email="completed@example.com",
            status=PevRequestStatus.completed,
        )

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "employer_name": "Changed Co",
                "employer_email": "changed@example.com",
                "employer_city": "Dallas",
                "employer_state": "TX",
            },
        )

        assert resp.status_code == 200

        await db.flush()
        db.expunge(pev)
        refreshed_pev = await PevRequest.find(db, pev.id)
        assert refreshed_pev is not None
        assert refreshed_pev.employer_name == "Completed Co"
        assert refreshed_pev.employer_email == "completed@example.com"
        assert refreshed_pev.status == PevRequestStatus.completed


# ---------------------------------------------------------------------------
# TestPevSyncLegacyBackfill
# ---------------------------------------------------------------------------


class TestPevSyncLegacyBackfill:
    """Scenario 3: sync_pev_request_for_entry creates a new row when none exists."""

    @pytest.mark.asyncio
    async def test_backfill_creates_pev_request_when_none_exists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT on an employment entry with no PevRequest causes one to be created."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Legacy Co",
            employer_email=None,  # No email — prevents auto-send that would change status
        )
        # Deliberately do NOT create a PevRequest — simulates legacy data

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "employer_name": "Legacy Co Updated",
                "employer_city": "Dallas",
                "employer_state": "TX",
            },
        )

        assert resp.status_code == 200

        # A new PevRequest should have been created for this entry
        await db.flush()
        result = await db.execute(
            select(PevRequest).where(
                PevRequest.employment_history_id == entry.id,
                PevRequest.driver_id == driver.id,
            )
        )
        created_pev = result.scalars().first()
        assert created_pev is not None
        # Status stays pending (no email to auto-send to)
        assert created_pev.status == PevRequestStatus.pending
        # The new row gets values from the entry as updated by the endpoint
        assert created_pev.employer_name == "Legacy Co Updated"


# ---------------------------------------------------------------------------
# TestPevLazySyncRepair
# ---------------------------------------------------------------------------


class TestPevLazySyncRepair:
    """Scenario 4 & 5: _sync_pev_with_employment (lazy-sync on GET /pev/) repairs
    drifted pending rows but leaves non-pending rows untouched.

    These tests flush the session and expunge the DriverApplication and its
    employment_history entries from the session identity map before the HTTP
    call, so that selectinload inside _sync_pev_with_employment issues fresh
    DB queries and sees the up-to-date rows.
    """

    @pytest.mark.asyncio
    async def test_lazy_sync_repairs_drifted_pending_row(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /pev/ repairs a pending PevRequest whose employer fields have drifted."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)

        # EmploymentHistory has the authoritative (new) values
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Current Name Co",
            employer_email="current@example.com",
        )

        # PevRequest has the stale (old) values — simulates drift
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Stale Name Co",
            employer_email="stale@example.com",
            status=PevRequestStatus.pending,
        )

        # Expunge the DriverApplication and its entries so the HTTP handler's
        # selectinload re-fetches from DB (otherwise the empty in-memory list
        # is returned as "already loaded").
        await _flush_and_expunge_app(db, app)
        db.expunge(pev)

        # Calling the list endpoint triggers _sync_pev_with_employment
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1

        # The returned data should reflect the repaired values
        assert data[0]["employer_name"] == "Current Name Co"
        assert data[0]["employer_email"] == "current@example.com"

        # Verify the DB row was also updated
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev.id))
        refreshed_pev = result.scalars().first()
        assert refreshed_pev is not None
        assert refreshed_pev.employer_name == "Current Name Co"
        assert refreshed_pev.employer_email == "current@example.com"

    @pytest.mark.asyncio
    async def test_lazy_sync_leaves_sent_rows_alone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /pev/ does NOT repair employer fields on a 'sent' PevRequest."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)

        # EmploymentHistory has updated values
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="New Name Co",
            employer_email="new@example.com",
        )

        # PevRequest is 'sent' and has old denormalized values
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Old Name Co",
            employer_email="old@example.com",
            status=PevRequestStatus.sent,
        )

        await _flush_and_expunge_app(db, app)
        db.expunge(pev)

        # Trigger the lazy sync via the list endpoint
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The PevRequest must remain unchanged
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev.id))
        refreshed_pev = result.scalars().first()
        assert refreshed_pev is not None
        assert refreshed_pev.employer_name == "Old Name Co"
        assert refreshed_pev.employer_email == "old@example.com"
        assert refreshed_pev.status == PevRequestStatus.sent

    @pytest.mark.asyncio
    async def test_lazy_sync_leaves_voided_rows_alone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /pev/ does NOT repair employer fields on a 'voided' PevRequest."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)

        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Updated Voided Co",
            employer_email="updated-voided@example.com",
        )

        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Original Voided Co",
            employer_email="original-voided@example.com",
            status=PevRequestStatus.voided,
        )

        await _flush_and_expunge_app(db, app)
        db.expunge(pev)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev.id))
        refreshed_pev = result.scalars().first()
        assert refreshed_pev is not None
        assert refreshed_pev.employer_name == "Original Voided Co"
        assert refreshed_pev.employer_email == "original-voided@example.com"
        assert refreshed_pev.status == PevRequestStatus.voided

    @pytest.mark.asyncio
    async def test_lazy_sync_creates_missing_pev_for_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /pev/ creates a PevRequest for an employment entry that has no row yet."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)

        # Employment entry with no corresponding PevRequest
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Missing Pev Co",
            employer_email=None,  # No email so no auto-send after creation
        )

        # Confirm no PevRequest exists yet
        result = await db.execute(
            select(PevRequest).where(PevRequest.employment_history_id == entry.id)
        )
        assert result.scalars().first() is None

        # Expunge so the HTTP handler's selectinload fetches the entry from DB
        await _flush_and_expunge_app(db, app)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        # The lazy sync should have created a new PevRequest
        assert len(data) == 1
        assert data[0]["employer_name"] == "Missing Pev Co"
        assert data[0]["status"] == "pending"


# ---------------------------------------------------------------------------
# TestPevDeleteOnEntryRemoval
# ---------------------------------------------------------------------------


class TestPevDeleteOnEntryRemoval:
    """Scenario: deleting an employment entry removes pending PevRequests but
    leaves sent/completed/voided rows intact (they become orphans via SET NULL)."""

    @pytest.mark.asyncio
    async def test_delete_employment_entry_removes_pending_pev(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE /application/employment/{id} deletes a linked pending PevRequest."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="To Be Deleted Co",
            employer_email="tbd@example.com",
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="To Be Deleted Co",
            employer_email="tbd@example.com",
            status=PevRequestStatus.pending,
        )
        pev_id = pev.id

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The pending PevRequest must be gone
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.scalars().first() is None

    @pytest.mark.asyncio
    async def test_delete_employment_entry_leaves_sent_pev_intact(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE /application/employment/{id} does NOT delete a PevRequest in 'sent' status."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Sent Pev Co",
            employer_email="sent@example.com",
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Sent Pev Co",
            employer_email="sent@example.com",
            status=PevRequestStatus.sent,
        )
        pev_id = pev.id

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The sent PevRequest must still exist and retain its status.
        # (The ondelete="SET NULL" FK cascade that sets employment_history_id to NULL
        # is enforced at the DB level; SQLite in tests does not run FK cascades by
        # default, so we only assert the row survives and the status is unchanged.)
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev_id))
        refreshed = result.scalars().first()
        assert refreshed is not None
        assert refreshed.status == PevRequestStatus.sent

    @pytest.mark.asyncio
    async def test_delete_employment_entry_leaves_completed_pev_intact(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE /application/employment/{id} does NOT delete a completed PevRequest."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Completed Pev Co",
            employer_email="completed@example.com",
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Completed Pev Co",
            employer_email="completed@example.com",
            status=PevRequestStatus.completed,
        )
        pev_id = pev.id

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The completed PevRequest must still exist and retain its status.
        # (The ondelete="SET NULL" FK cascade is enforced at the DB level;
        # SQLite in tests does not run FK cascades by default.)
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev_id))
        refreshed = result.scalars().first()
        assert refreshed is not None
        assert refreshed.status == PevRequestStatus.completed

    @pytest.mark.asyncio
    async def test_delete_entry_with_no_pev_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE /application/employment/{id} succeeds when there is no linked PevRequest."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="No Pev Co",
            employer_email=None,
        )
        entry_id = entry.id
        # Deliberately no PevRequest created

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The employment entry itself must be gone
        await db.flush()
        result = await db.execute(
            select(EmploymentHistory).where(EmploymentHistory.id == entry_id)
        )
        assert result.scalars().first() is None


# ---------------------------------------------------------------------------
# TestPevOrphanPrune
# ---------------------------------------------------------------------------


class TestPevOrphanPrune:
    """Scenario: _sync_pev_with_employment prunes orphaned pending PevRequests
    (employment_history_id IS NULL, status=pending) while leaving non-pending
    orphans untouched."""

    @pytest.mark.asyncio
    async def test_lazy_sync_prunes_orphaned_pending_pev(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /pev/ removes an orphaned pending PevRequest (NULL employment_history_id)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)

        # Create a PevRequest with no employment_history_id (simulates pre-existing bad data)
        orphan = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=None,
            employer_name="Ghost Co",
            employer_email="ghost@example.com",
            status=PevRequestStatus.pending,
        )
        await orphan.save(db)
        orphan_id = orphan.id

        await _flush_and_expunge_app(db, app)
        db.expunge(orphan)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The orphaned pending PevRequest must have been pruned
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == orphan_id))
        assert result.scalars().first() is None

    @pytest.mark.asyncio
    async def test_lazy_sync_does_not_prune_orphaned_sent_pev(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /pev/ leaves an orphaned 'sent' PevRequest (NULL employment_history_id) alone."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)

        # Create a sent PevRequest with no employment_history_id
        orphan = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=None,
            employer_name="Sent Ghost Co",
            employer_email="sentghost@example.com",
            status=PevRequestStatus.sent,
        )
        await orphan.save(db)
        orphan_id = orphan.id

        await _flush_and_expunge_app(db, app)
        db.expunge(orphan)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The sent orphan must still exist
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == orphan_id))
        refreshed = result.scalars().first()
        assert refreshed is not None
        assert refreshed.status == PevRequestStatus.sent


# ---------------------------------------------------------------------------
# TestPevDeleteEndpoint
# ---------------------------------------------------------------------------


class TestPevDeleteEndpoint:
    """DELETE /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}

    Covers all four statuses, 404 cases, tenant isolation, attempt cascade,
    and permission enforcement.
    """

    @pytest.mark.asyncio
    async def test_delete_pending_pev_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE on a pending PEV request returns 204 and removes the row."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db, driver.id, carrier.id, entry.id, status=PevRequestStatus.pending
        )
        pev_id = pev.id

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 204
        assert resp.content == b""

        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.scalars().first() is None

    @pytest.mark.asyncio
    async def test_delete_sent_pev_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE on a sent PEV request returns 204 and removes the row."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db, driver.id, carrier.id, entry.id, status=PevRequestStatus.sent
        )
        pev_id = pev.id

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 204

        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.scalars().first() is None

    @pytest.mark.asyncio
    async def test_delete_completed_pev_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE on a completed PEV request returns 204 and removes the row."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db, driver.id, carrier.id, entry.id, status=PevRequestStatus.completed
        )
        pev_id = pev.id

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 204

        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.scalars().first() is None

    @pytest.mark.asyncio
    async def test_delete_voided_pev_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE on a voided PEV request returns 204 and removes the row."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db, driver.id, carrier.id, entry.id, status=PevRequestStatus.voided
        )
        pev_id = pev.id

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 204

        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.scalars().first() is None

    @pytest.mark.asyncio
    async def test_delete_pev_nonexistent_id_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE with a pev_id that does not exist returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_pev_wrong_driver_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE with correct pev_id but wrong driver_id returns 404 (tenant isolation)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver_a, app_a = await _make_driver_with_application(db, carrier.id)
        driver_b, _app_b = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app_a.id)
        pev = await _make_pev_request(db, driver_a.id, carrier.id, entry.id)

        # Try to delete driver_a's PEV using driver_b's path
        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver_b.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

        # The PEV row must still exist
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev.id))
        assert result.scalars().first() is not None

    @pytest.mark.asyncio
    async def test_delete_pev_cascades_attempts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE removes linked PevAttempt rows via ORM cascade (delete-orphan)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db, driver.id, carrier.id, entry.id, status=PevRequestStatus.sent
        )
        attempt = PevAttempt(
            pev_request_id=pev.id,
            email_sent_to="hr@example.com",
            triggered_by_user_id=admin_user.id,
            success=True,
        )
        await attempt.save(db)
        attempt_id = attempt.id
        pev_id = pev.id

        # Expunge pev and attempt so the HTTP handler loads them fresh (allowing
        # the ORM selectin relationship to load attempts before cascade delete).
        db.expunge(pev)
        db.expunge(attempt)

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 204

        await db.flush()
        # PEV request gone
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.scalars().first() is None
        # Attempt gone (ORM cascade delete-orphan)
        attempt_result = await db.execute(
            select(PevAttempt).where(PevAttempt.id == attempt_id)
        )
        assert attempt_result.scalars().first() is None

    @pytest.mark.asyncio
    async def test_delete_pev_without_hiring_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        """DELETE without HIRING_MANAGE permission returns 403."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        # Give test_user membership so they pass the client scope check
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        # test_user is a 'manager' — no HIRING_MANAGE permission in RBAC seed
        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403

        # Row must still exist
        await db.flush()
        result = await db.execute(select(PevRequest).where(PevRequest.id == pev.id))
        assert result.scalars().first() is not None
