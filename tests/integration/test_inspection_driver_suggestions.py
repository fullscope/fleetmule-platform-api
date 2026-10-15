"""Suggested drivers for FMCSA inspections.

GET  /api/v1/carriers/{client_id}/compliance/inspections/driver-suggestions
POST /api/v1/carriers/{client_id}/compliance/inspections/driver-suggestions/approve
POST /api/v1/carriers/{client_id}/compliance/inspections/driver-suggestions/reject

The linker (fleetmule-core) links the truck by VIN and suggests the driver
assigned to it on the inspection date; nothing links that driver until a
person approves. The inspection reads carry the pending suggestions in
``InspectionRead.driver_suggestions``.
"""

from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.driver import (
    AssignmentRole,
    Driver,
    DriverStatus,
    Vehicle,
    VehicleAssignment,
    VehicleStatus,
)
from fleetmule_core.models.fmcsa import FmcsaInspection
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services import fleet_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints import compliance as compliance_endpoints
from src.core.security import create_access_token
from src.schemas.compliance import InspectionDriverSuggestionDecision
from tests.conftest import (
    give_carrier_access,
    requires_inspection_driver_suggestions_core,
)

_BASE = "/api/v1/carriers/{cid}/compliance/inspections"
_DISPATCH = "src.utils.broker_dispatch.dispatch_off_request"


def _url(carrier: Client, action: str | None = None) -> str:
    url = _BASE.format(cid=carrier.id) + "/driver-suggestions"
    return f"{url}/{action}" if action else url


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db: AsyncSession, usdot: str = "4500001") -> Client:
    carrier = Client(name="Echo Freight", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _suggested(
    db: AsyncSession,
    carrier: Client,
    *names: str,
    report: str = "UT0622",
    vin: str = "1FUJGLDR5CLBP8834",
) -> tuple[FmcsaInspection, list[Driver]]:
    """An inspection of a truck with *names* seated on it, after the linker ran."""
    truck = Vehicle(
        client_id=carrier.id,
        unit_number=f"U-{report}",
        vin=vin,
        status=VehicleStatus.active,
    )
    await truck.save(db)
    drivers = []
    for i, name in enumerate(names):
        driver = Driver(
            client_id=carrier.id,
            first_name=name,
            last_name="Hamilton",
            status=DriverStatus.active,
        )
        await driver.save(db)
        await VehicleAssignment(
            client_id=carrier.id,
            vehicle_id=truck.id,
            driver_id=driver.id,
            role=AssignmentRole.primary if i == 0 else AssignmentRole.co_driver,
            start_date=datetime(2026, 6, 1, tzinfo=UTC),
        ).save(db)
        drivers.append(driver)
    insp = FmcsaInspection(
        client_id=carrier.id,
        carrier_usdot=carrier.usdot_number,
        report_number=report,
        inspection_date=date(2026, 6, 22),
        vin=vin,
    )
    await insp.save(db)
    await fleet_service.link_inspections_for_client(
        db, client_id=carrier.id, inspection_ids=[insp.id]
    )
    await db.commit()
    return insp, drivers


async def _member(db: AsyncSession, carrier: Client, role_name: str) -> User:
    """A user holding the seeded *role_name* on *carrier*, and nothing else."""
    user = User(
        email=f"{role_name}-inspsugg@example.test",
        first_name=role_name,
        last_name="Member",
        is_active=True,
    )
    await user.save(db)
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None)
            )
        )
    ).one()
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
    ).save(db)
    return user


@requires_inspection_driver_suggestions_core
class TestReadingSuggestions:
    @pytest.mark.asyncio
    async def test_the_inspection_list_and_detail_carry_the_suggestion(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        insp, (terius,) = await _suggested(db, carrier, "Terius")
        headers = {"Authorization": f"Bearer {admin_token}"}

        listed = await client.get(_BASE.format(cid=carrier.id), headers=headers)
        detail = await client.get(
            _BASE.format(cid=carrier.id) + f"/{insp.id}", headers=headers
        )

        assert listed.status_code == 200
        (row,) = listed.json()
        assert row["driver_id"] is None
        assert row["vehicle_unit_number"] == "U-UT0622"
        (suggestion,) = row["driver_suggestions"]
        assert suggestion["driver_id"] == terius.id
        assert suggestion["driver_name"] == "Terius Hamilton"
        assert suggestion["source"] == "vehicle_assignment"
        assert suggestion["vehicle_unit_number"] == "U-UT0622"
        assert suggestion["assignment_role"] == "primary"
        assert detail.json()["driver_suggestions"] == row["driver_suggestions"]

    @pytest.mark.asyncio
    async def test_the_review_list_names_every_pending_suggestion(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        insp, drivers = await _suggested(db, carrier, "Terius", "Dalton")

        response = await client.get(
            _url(carrier), headers={"Authorization": f"Bearer {admin_token}"}
        )

        assert response.status_code == 200
        body = response.json()
        assert [s["driver_id"] for s in body] == [d.id for d in drivers]
        assert {s["inspection_id"] for s in body} == {insp.id}

    @pytest.mark.asyncio
    async def test_a_viewer_may_read_them(self, client: AsyncClient, db: AsyncSession):
        carrier = await _carrier(db)
        viewer = await _member(db, carrier, "viewer")
        await _suggested(db, carrier, "Terius")

        response = await client.get(_url(carrier), headers=_auth(viewer))

        assert response.status_code == 200
        assert len(response.json()) == 1


@requires_inspection_driver_suggestions_core
class TestDecidingSuggestions:
    @pytest.mark.asyncio
    async def test_approving_links_the_driver_and_recomputes_the_score(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        insp, (terius, dalton) = await _suggested(db, carrier, "Terius", "Dalton")
        headers = {"Authorization": f"Bearer {admin_token}"}
        (chosen, other) = (await client.get(_url(carrier), headers=headers)).json()

        with patch(_DISPATCH) as dispatch:
            response = await client.post(
                _url(carrier, "approve"),
                json={"suggestion_ids": [chosen["id"]]},
                headers=headers,
            )

        assert response.status_code == 200
        assert response.json() == {
            "suggestion_ids": [chosen["id"]],
            "status": "approved",
        }
        await db.refresh(insp)
        assert insp.driver_id == terius.id
        assert insp.link_method == "approved_suggestion"
        assert insp.linked_by_user_id == admin_user.id
        dispatch.assert_called_once()
        assert dispatch.call_args.args[2] == terius.id
        # The other driver is set aside, and nothing is left to review.
        assert (await client.get(_url(carrier), headers=headers)).json() == []
        rejecting_the_rest = await client.post(
            _url(carrier, "reject"),
            json={"suggestion_ids": [other["id"]]},
            headers=headers,
        )
        assert rejecting_the_rest.status_code == 409

    @pytest.mark.asyncio
    async def test_rejecting_leaves_the_inspection_unlinked(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        insp, _ = await _suggested(db, carrier, "Terius")
        headers = {"Authorization": f"Bearer {admin_token}"}
        (suggestion,) = (await client.get(_url(carrier), headers=headers)).json()

        with patch(_DISPATCH) as dispatch:
            response = await client.post(
                _url(carrier, "reject"),
                json={"suggestion_ids": [suggestion["id"]]},
                headers=headers,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "rejected"
        dispatch.assert_not_called()
        await db.refresh(insp)
        assert insp.driver_id is None
        listed = await client.get(_BASE.format(cid=carrier.id), headers=headers)
        assert listed.json()[0]["driver_suggestions"] == []

    @pytest.mark.asyncio
    async def test_another_carriers_suggestion_is_404_and_nothing_changes(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        other = await _carrier(db, usdot="4500002")
        await give_carrier_access(db, admin_user, other)
        mine, _ = await _suggested(db, carrier, "Terius")
        theirs, _ = await _suggested(
            db, other, "Dalton", report="IA0627", vin="3AKJHHDR7JSJW4421"
        )
        headers = {"Authorization": f"Bearer {admin_token}"}
        ids = [
            (await client.get(_url(c), headers=headers)).json()[0]["id"]
            for c in (carrier, other)
        ]

        response = await client.post(
            _url(carrier, "approve"), json={"suggestion_ids": ids}, headers=headers
        )

        assert response.status_code == 404
        await db.refresh(mine)
        await db.refresh(theirs)
        assert mine.driver_id is None
        assert theirs.driver_id is None

    @pytest.mark.asyncio
    async def test_two_drivers_for_one_inspection_is_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        await _suggested(db, carrier, "Terius", "Dalton")
        headers = {"Authorization": f"Bearer {admin_token}"}
        ids = [
            s["id"] for s in (await client.get(_url(carrier), headers=headers)).json()
        ]

        response = await client.post(
            _url(carrier, "approve"), json={"suggestion_ids": ids}, headers=headers
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["approve", "reject"])
    async def test_a_viewer_is_refused(
        self, client: AsyncClient, db: AsyncSession, action: str
    ):
        carrier = await _carrier(db)
        viewer = await _member(db, carrier, "viewer")
        insp, _ = await _suggested(db, carrier, "Terius")
        (view,) = await fleet_service.list_pending_driver_suggestions(
            db, client_id=carrier.id
        )

        response = await client.post(
            _url(carrier, action),
            json={"suggestion_ids": [view.id]},
            headers=_auth(viewer),
        )

        assert response.status_code == 403
        await db.refresh(insp)
        assert insp.driver_id is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ids", [[], list(range(1, 2002))])
    async def test_no_ids_or_too_many_is_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        ids: list[int],
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            _url(carrier, "approve"),
            json={"suggestion_ids": ids},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422


class TestBeforeThePinCarriesIt:
    @pytest.mark.asyncio
    async def test_the_routes_answer_503_and_the_list_carries_none(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        insp = FmcsaInspection(
            client_id=carrier.id,
            carrier_usdot=carrier.usdot_number,
            report_number="PIN-1",
            inspection_date=date(2026, 6, 22),
        )
        await insp.save(db)
        headers = {"Authorization": f"Bearer {admin_token}"}

        with patch.object(
            compliance_endpoints, "INSPECTION_DRIVER_SUGGESTIONS_IN_CORE", False
        ):
            assert (await client.get(_url(carrier), headers=headers)).status_code == 503
            for action in ("approve", "reject"):
                response = await client.post(
                    _url(carrier, action),
                    json={"suggestion_ids": [1]},
                    headers=headers,
                )
                assert response.status_code == 503
            listed = await client.get(_BASE.format(cid=carrier.id), headers=headers)

        assert listed.status_code == 200
        assert listed.json()[0]["driver_suggestions"] == []


@requires_inspection_driver_suggestions_core
class TestTheApprovalSurvivesTheRequest:
    """``get_db`` never commits, and the shared ``db`` fixture reads flushed
    rows as saved, so this runs the route on its own session closed without
    commit — exactly as ``get_db`` closes it — and reads back from a fresh one.
    """

    @pytest.fixture
    async def engine(self, tmp_path):
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'sugg.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        yield engine
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_approving_is_committed(self, engine):
        async with AsyncSession(engine, expire_on_commit=False) as db:
            carrier = await _carrier(db)
            user = User(
                email="approver@example.test",
                first_name="Approve",
                last_name="User",
                is_active=True,
            )
            await user.save(db)
            insp, (terius,) = await _suggested(db, carrier, "Terius")
            (view,) = await fleet_service.list_pending_driver_suggestions(
                db, client_id=carrier.id
            )
            carrier_id, user_id, insp_id = carrier.id, user.id, insp.id
            driver_id, suggestion_id = terius.id, view.id

        async with AsyncSession(engine, expire_on_commit=False) as db:
            with patch(_DISPATCH):
                await compliance_endpoints.approve_inspection_driver_suggestions(
                    body=InspectionDriverSuggestionDecision(
                        suggestion_ids=[suggestion_id]
                    ),
                    db=db,
                    current_user=await db.get(User, user_id),
                    client=await db.get(Client, carrier_id),
                )

        async with AsyncSession(engine) as db:
            saved = await db.get(FmcsaInspection, insp_id)
            assert saved.driver_id == driver_id
            assert saved.linked_by_user_id == user_id
