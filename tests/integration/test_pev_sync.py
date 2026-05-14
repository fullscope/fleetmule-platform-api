"""Integration tests for PEV decoupled sync behaviour and DELETE endpoint.

After the PEV-decoupling enhancement, PEV records are independent of the
Driver Application once created.  Covers:
  1. Decoupled updates — updating employer_name/email on an employment entry
     does NOT propagate to the linked PevRequest (any status).
  2. Lazy-sync create-only — the GET /pev/ list endpoint creates missing
     PevRequests for new employment entries but does NOT repair drifted rows
     or prune orphaned rows.
  3. Employment entry deletion unlinks — deleting an employment entry sets
     PevRequest.employment_history_id = NULL instead of deleting the PEV.
  4. DELETE /pev/{id} endpoint still works independently.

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
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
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
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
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
    result = await db.exec(
        select(EmploymentHistory).where(
            EmploymentHistory.driver_application_id == app.id
        )
    )
    for entry in result.all():
        db.expunge(entry)
    db.expunge(app)


# ---------------------------------------------------------------------------
# TestPevSyncOnEmployerRename
# ---------------------------------------------------------------------------


class TestPevDecoupledUpdates:
    """Scenario 1: update_application_entry does NOT propagate changes to PevRequests.
    PEVs are decoupled from the Driver Application after creation."""

    @pytest.mark.asyncio
    async def test_rename_does_not_propagate_to_pending_pev_request(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT on an employment entry does NOT sync employer_name/email to the pending PevRequest."""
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

        # PEV must remain unchanged — no sync propagation
        await db.flush()
        db.expunge(pev)
        refreshed_pev = await PevRequest.find(db, pev.id)
        assert refreshed_pev is not None
        assert refreshed_pev.employer_name == "Original Co"
        assert refreshed_pev.employer_email == "original@example.com"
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
# TestPevLazySyncCreateOnly
# ---------------------------------------------------------------------------


class TestPevLazySyncCreateOnly:
    """Scenario 2: _sync_pev_with_employment (lazy-sync on GET /pev/) creates
    missing PevRequests for new employment entries but does NOT repair drifted
    rows or prune orphaned rows.

    These tests flush the session and expunge the DriverApplication and its
    employment_history entries from the session identity map before the HTTP
    call, so that selectinload inside _sync_pev_with_employment issues fresh
    DB queries and sees the up-to-date rows.
    """

    @pytest.mark.asyncio
    async def test_lazy_sync_does_not_repair_drifted_pending_row(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /pev/ does NOT repair a pending PevRequest whose employer fields have drifted."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)

        # EmploymentHistory has updated values
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Current Name Co",
            employer_email="current@example.com",
        )

        # PevRequest has stale values — lazy-sync should NOT repair them
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Stale Name Co",
            employer_email="stale@example.com",
            status=PevRequestStatus.pending,
        )

        await _flush_and_expunge_app(db, app)
        db.expunge(pev)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1

        # PEV must keep its own (stale) values — no repair
        assert data[0]["employer_name"] == "Stale Name Co"
        assert data[0]["employer_email"] == "stale@example.com"

        # Verify the DB row was NOT updated
        await db.flush()
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev.id))
        refreshed_pev = result.first()
        assert refreshed_pev is not None
        assert refreshed_pev.employer_name == "Stale Name Co"
        assert refreshed_pev.employer_email == "stale@example.com"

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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev.id))
        refreshed_pev = result.first()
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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev.id))
        refreshed_pev = result.first()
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
        result = await db.exec(
            select(PevRequest).where(PevRequest.employment_history_id == entry.id)
        )
        assert result.first() is None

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


class TestPevUnlinkOnEntryRemoval:
    """Scenario: deleting an employment entry unlinks (sets employment_history_id=NULL)
    on all PevRequests regardless of status, preserving them as standalone PEVs."""

    @pytest.mark.asyncio
    async def test_delete_employment_entry_unlinks_pending_pev(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE /application/employment/{id} unlinks a pending PevRequest (sets FK to NULL)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="To Be Unlinked Co",
            employer_email="unlink@example.com",
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="To Be Unlinked Co",
            employer_email="unlink@example.com",
            status=PevRequestStatus.pending,
        )
        pev_id = pev.id

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The pending PevRequest must still exist but with employment_history_id = NULL
        await db.flush()
        db.expunge(pev)
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev_id))
        refreshed = result.first()
        assert refreshed is not None
        assert refreshed.employment_history_id is None
        assert refreshed.status == PevRequestStatus.pending

    @pytest.mark.asyncio
    async def test_delete_employment_entry_leaves_sent_pev_intact(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE /application/employment/{id} unlinks a sent PevRequest (sets FK to NULL)."""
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

        # The sent PevRequest must still exist with employment_history_id unlinked.
        await db.flush()
        db.expunge(pev)
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev_id))
        refreshed = result.first()
        assert refreshed is not None
        assert refreshed.employment_history_id is None
        assert refreshed.status == PevRequestStatus.sent

    @pytest.mark.asyncio
    async def test_delete_employment_entry_leaves_completed_pev_intact(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE /application/employment/{id} unlinks a completed PevRequest (sets FK to NULL)."""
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

        # The completed PevRequest must still exist with employment_history_id unlinked.
        await db.flush()
        db.expunge(pev)
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev_id))
        refreshed = result.first()
        assert refreshed is not None
        assert refreshed.employment_history_id is None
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
        result = await db.exec(
            select(EmploymentHistory).where(EmploymentHistory.id == entry_id)
        )
        assert result.first() is None


# ---------------------------------------------------------------------------
# TestPevOrphanPrune
# ---------------------------------------------------------------------------


class TestPevStandalonePevKept:
    """Scenario: _sync_pev_with_employment does NOT prune standalone PevRequests
    (employment_history_id IS NULL). These are now legitimate independently-created PEVs."""

    @pytest.mark.asyncio
    async def test_lazy_sync_keeps_standalone_pending_pev(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /pev/ does NOT prune a standalone pending PevRequest (NULL employment_history_id)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)

        # Create a standalone PevRequest — legitimate independently-created PEV
        standalone = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=None,
            employer_name="Standalone Co",
            employer_email="standalone@example.com",
            status=PevRequestStatus.pending,
        )
        await standalone.save(db)
        standalone_id = standalone.id

        await _flush_and_expunge_app(db, app)
        db.expunge(standalone)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

        # The standalone pending PevRequest must still exist
        await db.flush()
        result = await db.exec(select(PevRequest).where(PevRequest.id == standalone_id))
        kept = result.first()
        assert kept is not None
        assert kept.employer_name == "Standalone Co"
        assert kept.status == PevRequestStatus.pending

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
        result = await db.exec(select(PevRequest).where(PevRequest.id == orphan_id))
        refreshed = result.first()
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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.first() is None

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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.first() is None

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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.first() is None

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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.first() is None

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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev.id))
        assert result.first() is not None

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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev_id))
        assert result.first() is None
        # Attempt gone (ORM cascade delete-orphan)
        attempt_result = await db.exec(
            select(PevAttempt).where(PevAttempt.id == attempt_id)
        )
        assert attempt_result.first() is None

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
        result = await db.exec(select(PevRequest).where(PevRequest.id == pev.id))
        assert result.first() is not None
