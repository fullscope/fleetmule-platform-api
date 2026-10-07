"""An in-flight permit request is visible to every surface, not just its caller.

Before ``permit_runs`` existed, the only record of a dispatched permit request
was the Celery task id handed back to whoever asked. The web client kept that
id in its own browser storage, which is how the permit page knew to show
*Processing* — so a permit ordered from chat left the page still offering
*Get Permit*, and clicking it enrolled the vehicle with the state a second
time and charged the carrier's card again.

Every test here fails against that design: the listing endpoint did not exist,
and the second dispatch went through.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import (
    PermitRun,
    PermitRunSource,
    PermitRunStatus,
    PermitType,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession


async def _carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(
        name="Run Visibility Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _user_with_no_role_on(db: AsyncSession, email: str) -> tuple[User, str]:
    """An active account with no carrier role anywhere yet, and its token."""
    from src.core.security import create_access_token, get_password_hash

    user = User(
        email=email,
        first_name="No",
        last_name="Access",
        hashed_password=get_password_hash("pw"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user, create_access_token(token_version=0, subject=str(user.id))


async def _vehicle(db: AsyncSession, carrier: Client, unit: str = "1058") -> Vehicle:
    """A unit complete enough to pass every portal's required-field check."""
    vehicle = Vehicle(
        client_id=carrier.id,
        vin="TEST1234567890123",
        unit_number=unit,
        year=2020,
        make="Freightliner",
        model="Cascadia",
        license_plate="V486031",
        license_plate_state="OH",
    )
    await vehicle.save(db)
    return vehicle


def _fake_celery(monkeypatch, task_id: str = "task-1") -> list[dict]:
    """Record dispatches instead of sending them. Returns the record list."""
    sent: list[dict] = []

    def fake_send_task(name, args=None, **kwargs):
        # kwargs are recorded, not dropped: `expires` is what stops a message
        # outliving the row that authorises it, and a double that swallows it
        # would let that go untested while still looking green.
        sent.append({"name": name, "args": args, **kwargs})

        class FakeTask:
            id = task_id

        return FakeTask()

    import src.workers.celery_app as celery_mod

    monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)
    return sent


class TestRunIsPersistedAndVisible:
    async def test_dispatch_persists_a_run_the_listing_endpoint_returns(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The regression: a dispatched request must be discoverable from the
        server, because that is the only thing a second browser — or the
        permit page after a reload — can read."""
        carrier = await _carrier(db, admin_user, "9950001")
        vehicle = await _vehicle(db, carrier)
        _fake_celery(monkeypatch, "task-kyu-1")

        dispatch = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert dispatch.status_code == 202
        assert dispatch.json()["status"] == "dispatched"
        run_id = dispatch.json()["run_id"]

        listing = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/runs"
            f"?vehicle_id={vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert listing.status_code == 200
        runs = listing.json()
        assert [r["id"] for r in runs] == [run_id]
        assert runs[0]["permit_type"] == "kentucky"
        assert runs[0]["status"] == "queued"
        assert runs[0]["celery_task_id"] == "task-kyu-1"
        assert runs[0]["vehicle_id"] == vehicle.id

    async def test_three_portals_at_once_each_get_their_own_run(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The shape of the ticket: one unit, three states, ordered together."""
        carrier = await _carrier(db, admin_user, "9950002")
        vehicle = await _vehicle(db, carrier)
        _fake_celery(monkeypatch)

        for permit_type in ("kentucky", "new_mexico", "new_york"):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
                f"?permit_type={permit_type}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"vehicle_id": vehicle.id},
            )
            assert response.status_code == 202, permit_type
            assert response.json()["status"] == "dispatched", permit_type

        listing = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/runs"
            f"?vehicle_id={vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert {r["permit_type"] for r in listing.json()} == {
            "kentucky",
            "new_mexico",
            "new_york",
        }

    async def test_run_placed_by_the_agent_is_visible_to_the_web_surface(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The actual reported bug: ordered in chat, invisible on the page."""
        carrier = await _carrier(db, admin_user, "9950003")
        vehicle = await _vehicle(db, carrier)
        _fake_celery(monkeypatch)

        agent_run = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_york,
            status=PermitRunStatus.running,
            source=PermitRunSource.agent,
            celery_task_id="task-from-chat",
            requested_by=admin_user.id,
        )
        await agent_run.save(db)

        listing = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/runs"
            f"?vehicle_id={vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert listing.status_code == 200
        assert [(r["source"], r["status"]) for r in listing.json()] == [
            ("agent", "running")
        ]

    async def test_listing_is_scoped_to_the_carrier(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Another carrier's in-flight permit must not leak into this list."""
        mine = await _carrier(db, admin_user, "9950004")
        theirs = await _carrier(db, admin_user, "9950005")
        their_vehicle = await _vehicle(db, theirs, unit="2001")

        await PermitRun(
            client_id=theirs.id,
            vehicle_id=their_vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        ).save(db)

        listing = await client.get(
            f"/api/v1/carriers/{mine.id}/permits/portal/runs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert listing.status_code == 200
        assert listing.json() == []


class TestSourceAttribution:
    """Which surface asked is recorded, so a run can be reconciled against
    what an assistant told a user. Covered in two halves — the header-to-source
    mapping, and that the endpoint stores whatever that mapping returned —
    rather than by re-testing the bot authentication stack, which has its own
    suite in ``test_bot_rest_auth.py``.
    """

    @pytest.mark.parametrize(
        ("header", "expected"),
        [
            (None, PermitRunSource.web),
            ("", PermitRunSource.web),
            ("a-validated-bot-key", PermitRunSource.agent),
        ],
    )
    async def test_the_bot_header_marks_a_request_as_the_agent(self, header, expected):
        from src.api.deps import get_request_source

        assert await get_request_source(x_bot_api_key=header) == expected

    async def test_the_endpoint_stores_the_source_it_was_given(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        from src.api.deps import get_request_source
        from src.main import app

        carrier = await _carrier(db, admin_user, "9950015")
        vehicle = await _vehicle(db, carrier)
        _fake_celery(monkeypatch)

        app.dependency_overrides[get_request_source] = lambda: PermitRunSource.agent
        try:
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
                "?permit_type=kentucky",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"vehicle_id": vehicle.id},
            )
        finally:
            app.dependency_overrides.pop(get_request_source, None)

        assert response.status_code == 202
        run = await db.get(PermitRun, response.json()["run_id"])
        assert run.source == PermitRunSource.agent
        assert run.requested_by == admin_user.id


class TestTheProjectionStaysNarrow:
    async def test_the_listing_returns_only_the_projected_fields(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """This response is appended to a model's context and re-read on every
        later turn, so widening it has a running cost. The row carries a
        failure payload with screenshots and portal HTML that nothing renders;
        swapping the response model for the table would ship all of it.
        """
        carrier = await _carrier(db, admin_user, "9950014")
        vehicle = await _vehicle(db, carrier)
        await PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
            failure_summary={"evidence": {"portal_html": "x" * 10_000}},
        ).save(db)

        listing = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/runs"
            f"?vehicle_id={vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert set(listing.json()[0]) == {
            "id",
            "client_id",
            "vehicle_id",
            "permit_type",
            "status",
            "source",
            "is_retry",
            "celery_task_id",
            "requested_by",
            "started_at",
            "created_at",
        }


class TestDuplicateRequestsAreRefused:
    async def test_second_request_returns_the_first_run_and_dispatches_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Clicking *Get Permit* on a permit already being ordered must not
        enrol the vehicle twice — each enrolment is a real charge."""
        carrier = await _carrier(db, admin_user, "9950006")
        vehicle = await _vehicle(db, carrier)
        sent = _fake_celery(monkeypatch, "task-first")

        first = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        second = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )

        assert first.json()["status"] == "dispatched"
        assert second.status_code == 202
        assert second.json()["status"] == "already_running"
        assert second.json()["run_id"] == first.json()["run_id"]
        assert second.json()["task_id"] == "task-first"
        assert len(sent) == 1, "the second request must not reach the worker"

        rows = (
            (
                await db.execute(
                    select(PermitRun).where(PermitRun.vehicle_id == vehicle.id)
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 1

    async def test_a_different_portal_for_the_same_vehicle_still_dispatches(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The guard must not fail the ordinary case it sits next to."""
        carrier = await _carrier(db, admin_user, "9950007")
        vehicle = await _vehicle(db, carrier)
        sent = _fake_celery(monkeypatch)

        await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        second = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )

        assert second.json()["status"] == "dispatched"
        assert len(sent) == 2

    async def test_a_finished_run_does_not_block_the_next_request(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Re-fetching a permit after one completed is normal and must work."""
        carrier = await _carrier(db, admin_user, "9950008")
        vehicle = await _vehicle(db, carrier)
        sent = _fake_celery(monkeypatch)

        await PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.succeeded,
            source=PermitRunSource.web,
            finished_at=datetime.now(UTC),
        ).save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.json()["status"] == "dispatched"
        assert len(sent) == 1

    async def test_already_running_before_the_task_id_lands_is_still_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The window the guard exists for: the run is claimed but the Celery
        id has not been written yet, so there is no task to point at. The
        second request must still be refused rather than dispatching."""
        carrier = await _carrier(db, admin_user, "9950012")
        vehicle = await _vehicle(db, carrier)
        sent = _fake_celery(monkeypatch)

        await PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.queued,
            source=PermitRunSource.agent,
            celery_task_id=None,
        ).save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "already_running"
        # Absent, not empty: a caller handed ``task_id: ""`` polls with it,
        # and a model does so regardless of what the description says.
        assert "task_id" not in body
        assert body["run_id"] is not None
        assert sent == []


class TestDispatchFailure:
    async def test_a_broker_failure_closes_the_run_it_claimed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The run is claimed before the message is sent. If the send fails,
        nothing will ever work on that run — leaving it open would hold the
        vehicle's portal behind the duplicate guard for the staleness window,
        for a request that never started."""
        carrier = await _carrier(db, admin_user, "9950013")
        vehicle = await _vehicle(db, carrier)

        def exploding_send_task(name, args=None, **kwargs):
            raise OSError("broker unreachable")

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", exploding_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 503

        run = (
            (
                await db.execute(
                    select(PermitRun).where(PermitRun.vehicle_id == vehicle.id)
                )
            )
            .scalars()
            .one()
        )
        assert run.status == PermitRunStatus.failed
        assert run.finished_at is not None

        listing = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/runs"
            f"?vehicle_id={vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert listing.json() == []

    async def test_a_broker_failure_still_returns_503_when_the_cleanup_also_fails(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Whatever took the broker down may have taken the database with it.
        The cleanup failing must not turn a clean 503 into a 500; the stale
        sweep closes the run instead."""
        carrier = await _carrier(db, admin_user, "9950016")
        vehicle = await _vehicle(db, carrier)

        def exploding_send_task(name, args=None, **kwargs):
            raise OSError("broker unreachable")

        async def exploding_close(*args, **kwargs):
            raise OSError("database unreachable too")

        import src.api.v1.endpoints.permit_portal as endpoint_mod
        import src.services.permit_run_service as run_service
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", exploding_send_task)
        monkeypatch.setattr(run_service, "fail_permit_run_by_id", exploding_close)
        assert endpoint_mod  # the endpoint imports the service inside the body

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 503

    async def test_a_failed_task_id_write_does_not_report_failure(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The task is already running. Reporting failure would be a lie the
        user acts on, and the retry it prompts would be refused by the very
        run the write failed to annotate."""
        carrier = await _carrier(db, admin_user, "9950017")
        vehicle = await _vehicle(db, carrier)
        sent = _fake_celery(monkeypatch, "task-dispatched-anyway")

        async def exploding_attach(*args, **kwargs):
            raise OSError("write failed")

        import src.services.permit_run_service as run_service

        monkeypatch.setattr(run_service, "attach_task_id", exploding_attach)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )

        assert len(sent) == 1, "the work really was dispatched"
        assert response.status_code == 202
        assert response.json()["status"] == "dispatched"
        assert response.json()["task_id"] == "task-dispatched-anyway"


class TestAbandonedRuns:
    async def test_a_run_past_the_staleness_cutoff_is_not_shown(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A worker killed mid-run writes no terminal status. If the listing
        believed the column alone, the page would spin forever."""
        carrier = await _carrier(db, admin_user, "9950009")
        vehicle = await _vehicle(db, carrier)

        abandoned = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        )
        await abandoned.save(db)
        abandoned.created_at = (
            datetime.now(UTC) - PermitRun.STALE_AFTER - timedelta(minutes=1)
        )
        await abandoned.save(db)

        listing = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/runs"
            f"?vehicle_id={vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert listing.json() == []

    async def test_an_abandoned_run_does_not_block_a_new_request_forever(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The failure mode a naive uniqueness guard would introduce: one dead
        worker locking that vehicle's portal out of permits permanently."""
        carrier = await _carrier(db, admin_user, "9950010")
        vehicle = await _vehicle(db, carrier)
        sent = _fake_celery(monkeypatch)

        abandoned = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        )
        await abandoned.save(db)
        abandoned.created_at = (
            datetime.now(UTC) - PermitRun.STALE_AFTER - timedelta(minutes=1)
        )
        await abandoned.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.json()["status"] == "dispatched"
        assert len(sent) == 1

        await db.refresh(abandoned)
        assert abandoned.status == PermitRunStatus.failed
        assert abandoned.finished_at is not None


class TestListingPermission:
    async def test_unauthenticated_request_is_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, admin_user, "9950011")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/runs"
        )
        assert response.status_code == 401

    async def test_a_stranger_to_this_carrier_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        """Authenticated is not authorised. This listing names vehicles and the
        permits being ordered for them, and it is on the agent surface, so the
        gate is the only thing between one carrier's fleet activity and
        another carrier's assistant.
        """
        carrier = await _carrier(db, admin_user, "9950020")
        outsider, token = await _user_with_no_role_on(db, "outsider@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/runs",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 403
        assert outsider.id != admin_user.id

    async def test_a_member_of_another_carrier_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        """RBAC v2 has no admin bypass for carrier data, and a full role on one
        carrier says nothing about another."""
        theirs = await _carrier(db, admin_user, "9950021")
        _, token = await _user_with_no_role_on(db, "elsewhere@example.com")
        # Give them everything — on a different carrier.
        other = await _carrier(db, admin_user, "9950022")
        neighbour = (
            await db.exec(select(User).where(User.email == "elsewhere@example.com"))
        ).first()
        await UserClientMembership(
            user_id=neighbour.id, client_id=other.id, access_scope="full"
        ).save(db)
        await auto_assign_carrier_owner(db, user=neighbour, carrier=other)

        response = await client.get(
            f"/api/v1/carriers/{theirs.id}/permits/portal/runs",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 403

        # …and the same request against their own carrier goes through, so the
        # test is about tenancy rather than about a token that works nowhere.
        allowed = await client.get(
            f"/api/v1/carriers/{other.id}/permits/portal/runs",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert allowed.status_code == 200


class TestTheBrokerForgetsWhenTheRowDoes:
    async def test_a_dispatched_message_expires_with_its_run(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The row stops believing in a queued run after QUEUED_STALE_AFTER. If
        the message does not stop at the same moment, one that outlives its row
        still executes — against a run the user was told is dead and may have
        replaced. That is the second enrolment and the second charge.
        """
        from src.services.permit_run_service import QUEUED_STALE_AFTER

        carrier = await _carrier(db, admin_user, "9950030")
        vehicle = await _vehicle(db, carrier)
        sent = _fake_celery(monkeypatch)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.json()["status"] == "dispatched"
        assert len(sent) == 1
        assert sent[0]["expires"] == QUEUED_STALE_AFTER.total_seconds()


class TestRunBelongingToAnotherCarrier:
    async def test_a_run_owned_by_another_carrier_is_refused_not_echoed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """``find_active_run`` matches on vehicle + portal alone, which is right
        while a vehicle belongs to one carrier for the life of a run. If that
        stops holding, the alternative to refusing is handing this carrier
        another's run id and task id.
        """
        carrier = await _carrier(db, admin_user, "9950031")
        other = await _carrier(db, admin_user, "9950032")
        vehicle = await _vehicle(db, carrier)
        sent = _fake_celery(monkeypatch)

        await PermitRun(
            client_id=other.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
            started_at=datetime.now(UTC),
            celery_task_id="theirs-1",
        ).save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 409
        assert "theirs-1" not in response.text
        assert sent == []
