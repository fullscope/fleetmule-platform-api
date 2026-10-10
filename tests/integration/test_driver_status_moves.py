"""The driver page's status buttons (ENG-1092): POST .../drivers/{id}/
move-to-hiring, /activate and /deactivate.

Each is a fixed case of the status change (``test_driver_status_change``),
on a route of its own. These pin what each starts from, what it asks for,
who may, and that the move is on the record's timeline.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi.routing import APIRoute
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Activity, UserClientMembership
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import driver_archive, driver_status_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token
from src.schemas.driver_status import HiringStage

pytestmark = pytest.mark.asyncio

_HIRED_ON = datetime(2024, 3, 4, tzinfo=UTC)
_NOTIFY = "fleetmule_core.services.notification_service.notify_candidate_stage_changed"


@pytest.fixture(autouse=True)
def _no_dispatch():
    """The Celery rescans a change queues; asserted where it matters."""
    with patch("src.services.status_change._dispatch_rescans") as dispatch:
        yield dispatch


async def _carrier(db: AsyncSession, owner: User, usdot: str) -> Client:
    carrier = await Client(
        name=f"Carrier {usdot}", usdot_number=usdot, driver_count=0, vehicle_count=0
    ).save(db)
    await UserClientMembership(
        user_id=owner.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    return carrier


async def _person(
    db: AsyncSession, carrier: Client, status: DriverStatus, **fields
) -> Driver:
    return await Driver(
        client_id=carrier.id,
        first_name="Rosa",
        last_name="Diaz",
        email=f"rosa.{uuid4().hex[:8]}@example.com",
        status=status,
        **fields,
    ).save(db)


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _member_token(
    db: AsyncSession, carrier: Client, owner: User, role: str
) -> str:
    """A carrier member holding just ``role``, and a token for them."""
    user = await User(
        email=f"{role}.{carrier.usdot_number}@example.com",
        first_name="Member",
        last_name="User",
        role=SystemRoleEnum.user,
        is_active=True,
    ).save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=owner
    )
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=1))


def _url(carrier: Client, person: Driver, move: str) -> str:
    return f"/api/v1/carriers/{carrier.id}/drivers/{person.id}/{move}"


async def _timeline(db: AsyncSession, person: Driver) -> list[CandidateActivity]:
    return list(
        (
            await db.exec(
                select(CandidateActivity)
                .where(CandidateActivity.driver_id == person.id)
                .order_by(CandidateActivity.id)
            )
        ).all()
    )


class TestMoveToHiring:
    @pytest.mark.parametrize(
        "current",
        [DriverStatus.active, DriverStatus.inactive, DriverStatus.terminated],
    )
    async def test_a_hired_driver_goes_back_to_the_stage_asked(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        _no_dispatch,
        current,
    ):
        carrier = await _carrier(db, admin_user, f"MH{uuid4().hex[:8]}")
        driver = await _person(db, carrier, current, date_of_hire=_HIRED_ON)

        with patch(_NOTIFY, new_callable=AsyncMock) as notify:
            response = await client.post(
                _url(carrier, driver, "move-to-hiring"),
                json={"stage": "onboarding", "notes": "New contract, re-onboarding"},
                headers=_auth(admin_token),
            )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["previous_status"] == current.value
        assert body["status"] == "onboarding"
        assert body["driver"]["status"] == "onboarding"
        # What the hire recorded stays on the record.
        assert body["driver"]["date_of_hire"].startswith("2024-03-04")

        (entry,) = await _timeline(db, driver)
        assert entry.type == driver_status_service.STATUS_CHANGED
        assert entry.actor_id == str(admin_user.id)
        assert entry.metadata_ == {
            "from": current.value,
            "to": "onboarding",
            "notes": "New contract, re-onboarding",
            "source": "user",
        }
        feed = (
            await db.exec(select(Activity).where(Activity.entity_id == driver.id))
        ).one()
        assert feed.type == "driver_moved_to_hiring"
        assert feed.entity_type == "candidate"
        # The people who work the pipeline hear that a record arrived in it.
        notify.assert_awaited_once()
        assert notify.await_args.kwargs["old_stage"] == current.value.title()
        assert notify.await_args.kwargs["new_stage"] == "Onboarding"
        _no_dispatch.assert_called_once_with(carrier.id, driver.id, compliance=True)

    @pytest.mark.parametrize(
        "current", [DriverStatus.lead, DriverStatus.offer, DriverStatus.archived]
    )
    async def test_only_a_hired_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        current,
    ):
        carrier = await _carrier(db, admin_user, f"MH{uuid4().hex[:8]}")
        person = await _person(db, carrier, current)

        response = await client.post(
            _url(carrier, person, "move-to-hiring"),
            json={"stage": "screening"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 400
        assert "Only a hired driver" in response.json()["detail"]
        await db.refresh(person)
        assert person.status == current
        assert await _timeline(db, person) == []

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"stage": "active"},
            {"stage": "archived"},
            {"stage": "lead", "date_of_hire": "2026-10-01"},
        ],
    )
    async def test_it_takes_a_hiring_stage_and_notes_only(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token, body
    ):
        carrier = await _carrier(db, admin_user, f"MH{uuid4().hex[:8]}")
        driver = await _person(db, carrier, DriverStatus.active)

        response = await client.post(
            _url(carrier, driver, "move-to-hiring"),
            json=body,
            headers=_auth(admin_token),
        )

        assert response.status_code == 422
        await db.refresh(driver)
        assert driver.status == DriverStatus.active

    async def test_a_restore_into_hiring_is_not_announced_as_a_move(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        """An archived candidate coming back lands in a hiring stage too, and
        is not a driver arriving in the pipeline."""
        carrier = await _carrier(db, admin_user, "MH200001")
        candidate = await _person(db, carrier, DriverStatus.offer)
        await driver_archive.archive(db, driver=candidate, actor=None, reason="Old")
        await db.commit()

        with patch(_NOTIFY, new_callable=AsyncMock) as notify:
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/drivers/{candidate.id}/status",
                json={"status": "restore"},
                headers=_auth(admin_token),
            )

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "offer"
        notify.assert_not_awaited()

    async def test_the_stages_offered_are_the_hiring_statuses(self):
        assert {DriverStatus(stage.value) for stage in HiringStage} == set(
            driver_status_service.HIRING_STATUSES
        )


class TestActivate:
    async def test_an_inactive_driver_is_active_again_on_the_same_hire_date(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "AC100001")
        driver = await _person(
            db, carrier, DriverStatus.inactive, date_of_hire=_HIRED_ON
        )

        # No body: there is nothing an activation has to say.
        response = await client.post(
            _url(carrier, driver, "activate"), headers=_auth(admin_token)
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["previous_status"], body["status"]) == ("inactive", "active")
        assert body["driver"]["date_of_hire"].startswith("2024-03-04")
        (entry,) = await _timeline(db, driver)
        assert entry.metadata_ == {
            "from": "inactive",
            "to": "active",
            "notes": None,
            "source": "user",
        }

    async def test_the_notes_are_kept(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "AC100002")
        driver = await _person(db, carrier, DriverStatus.inactive)

        response = await client.post(
            _url(carrier, driver, "activate"),
            json={"notes": "  Back from leave  "},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        (entry,) = await _timeline(db, driver)
        assert entry.metadata_["notes"] == "Back from leave"
        # Nobody was hired today: no hire date is made up for one without.
        assert response.json()["driver"]["date_of_hire"] is None

    @pytest.mark.parametrize(
        "current",
        [
            DriverStatus.active,
            DriverStatus.terminated,
            DriverStatus.onboarding,
            DriverStatus.archived,
        ],
    )
    async def test_only_from_inactive(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        current,
    ):
        carrier = await _carrier(db, admin_user, f"AC{uuid4().hex[:8]}")
        person = await _person(db, carrier, current)

        response = await client.post(
            _url(carrier, person, "activate"), headers=_auth(admin_token)
        )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "Only an inactive driver" in detail
        assert detail.endswith(f"this record is {current.value}")
        await db.refresh(person)
        assert person.status == current

    async def test_a_hire_date_is_not_taken_here(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "AC100003")
        driver = await _person(db, carrier, DriverStatus.inactive)

        response = await client.post(
            _url(carrier, driver, "activate"),
            json={"date_of_hire": "2026-10-01"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 422


class TestDeactivate:
    async def test_an_active_driver_is_inactive_with_the_reason(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        _no_dispatch,
    ):
        carrier = await _carrier(db, admin_user, "DE100001")
        driver = await _person(db, carrier, DriverStatus.active)

        response = await client.post(
            _url(carrier, driver, "deactivate"),
            json={"notes": "On medical leave"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["previous_status"], body["status"]) == ("active", "inactive")
        (entry,) = await _timeline(db, driver)
        assert entry.type == driver_status_service.STATUS_CHANGED
        assert entry.metadata_["notes"] == "On medical leave"
        feed = (
            await db.exec(select(Activity).where(Activity.entity_id == driver.id))
        ).one()
        assert feed.type == "driver_inactivated"
        _no_dispatch.assert_called_once_with(carrier.id, driver.id, compliance=True)

    @pytest.mark.parametrize("body", [None, {}, {"notes": None}, {"notes": "   "}])
    async def test_the_reason_is_required(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token, body
    ):
        carrier = await _carrier(db, admin_user, f"DE{uuid4().hex[:8]}")
        driver = await _person(db, carrier, DriverStatus.active)

        response = await client.post(
            _url(carrier, driver, "deactivate"), json=body, headers=_auth(admin_token)
        )

        assert response.status_code == 422
        await db.refresh(driver)
        assert driver.status == DriverStatus.active

    @pytest.mark.parametrize(
        "current",
        [DriverStatus.inactive, DriverStatus.terminated, DriverStatus.lead],
    )
    async def test_only_from_active(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        current,
    ):
        carrier = await _carrier(db, admin_user, f"DE{uuid4().hex[:8]}")
        person = await _person(db, carrier, current)

        response = await client.post(
            _url(carrier, person, "deactivate"),
            json={"notes": "x"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 400
        assert "Only an active driver" in response.json()["detail"]
        await db.refresh(person)
        assert person.status == current


class TestTheWholeLifecycle:
    async def test_hire_stop_restart_back_to_hiring_and_hire_again(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        """The ticket end to end: a first hire fills the hire date, the edit
        cannot change the status, each button makes its move, the hire date
        on file survives them, and every move is on the record's timeline as
        the driver page reads it."""
        carrier = await _carrier(db, admin_user, "LC100001")
        person = await _person(db, carrier, DriverStatus.onboarding)
        drivers = f"/api/v1/carriers/{carrier.id}/drivers/{person.id}"
        headers = _auth(admin_token)

        async def post(move: str, body: dict | None = None) -> dict:
            response = await client.post(
                f"{drivers}/{move}", json=body, headers=headers
            )
            assert response.status_code == 200, response.text
            return response.json()

        # A first hire with no date sent: the hire date is filled with today.
        before = datetime.now(UTC).date()
        with patch(_NOTIFY, new_callable=AsyncMock):
            hired = await post("status", {"status": "active"})
        after = datetime.now(UTC).date()
        assert hired["previous_status"] == "onboarding"
        assert hired["driver"]["date_of_hire"][:10] in {str(before), str(after)}

        # The edit changes the record, never the status.
        refused = await client.patch(
            drivers, json={"status": "inactive"}, headers=headers
        )
        assert refused.status_code == 422
        edited = await client.patch(
            drivers,
            json={"date_of_hire": "2024-03-04T00:00:00Z", "phone": "5550104"},
            headers=headers,
        )
        assert edited.status_code == 200, edited.text
        assert edited.json()["status"] == "active"

        # Each button makes its move, and none of them touches the hire date.
        stopped = await post("deactivate", {"notes": "On medical leave"})
        restarted = await post("activate")
        with patch(_NOTIFY, new_callable=AsyncMock):
            back = await post("move-to-hiring", {"stage": "offer", "notes": "New deal"})
            hired_again = await post("status", {"status": "active"})
        for step in (stopped, restarted, back, hired_again):
            assert step["driver"]["date_of_hire"].startswith("2024-03-04")
        assert hired_again["driver"]["status"] == "active"

        # All of it is on the timeline the driver page shows, newest first.
        detail = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{person.id}", headers=headers
        )
        assert detail.status_code == 200, detail.text
        moves = [
            (a["metadata_"]["from"], a["metadata_"]["to"], a["metadata_"]["notes"])
            for a in detail.json()["activities"]
            if a["type"] == driver_status_service.STATUS_CHANGED
        ]
        assert sorted(moves) == sorted(
            [
                ("onboarding", "active", None),
                ("active", "inactive", "On medical leave"),
                ("inactive", "active", None),
                ("active", "offer", "New deal"),
                ("offer", "active", None),
            ]
        )
        assert {a["actor_id"] for a in detail.json()["activities"]} == {
            str(admin_user.id)
        }


# (status the driver has, move, body) — each takes drivers.edit.
_MOVES = [
    (DriverStatus.active, "move-to-hiring", {"stage": "lead"}),
    (DriverStatus.inactive, "activate", None),
    (DriverStatus.active, "deactivate", {"notes": "x"}),
]


class TestWhoMay:
    @pytest.mark.parametrize(("current", "move", "body"), _MOVES)
    @pytest.mark.parametrize(
        ("role", "expected"),
        [
            ("driver_ops", 200),
            # A recruiter works the pipeline; taking a driver off the roster
            # and into it is the roster's call.
            ("recruiter", 403),
            ("fleet_manager", 403),
            ("viewer", 403),
        ],
    )
    async def test_the_moves_take_drivers_edit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        current,
        move,
        body,
        role,
        expected,
    ):
        carrier = await _carrier(db, admin_user, f"WM{uuid4().hex[:8]}")
        token = await _member_token(db, carrier, admin_user, role)
        driver = await _person(db, carrier, current)

        response = await client.post(
            _url(carrier, driver, move), json=body, headers=_auth(token)
        )

        assert response.status_code == expected, response.text
        await db.refresh(driver)
        if expected == 403:
            assert driver.status == current

    @pytest.mark.parametrize(("current", "move", "body"), _MOVES)
    async def test_another_carriers_driver_is_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        current,
        move,
        body,
    ):
        mine = await _carrier(db, admin_user, f"WM{uuid4().hex[:8]}")
        theirs = await _carrier(db, admin_user, f"WM{uuid4().hex[:8]}")
        driver = await _person(db, theirs, current)

        response = await client.post(
            _url(mine, driver, move), json=body, headers=_auth(admin_token)
        )

        assert response.status_code == 404
        await db.refresh(driver)
        assert driver.status == current


class TestNotAgentTools:
    async def test_the_moves_are_not_offered_to_a_model(self):
        """``change_driver_status`` is the one status tool; these are the web's."""
        from src.main import app

        moves = {
            route.operation_id: route
            for route in app.routes
            if isinstance(route, APIRoute)
            and route.operation_id
            in {"move_driver_to_hiring", "activate_driver", "deactivate_driver"}
        }

        assert len(moves) == 3
        for route in moves.values():
            assert not [tag for tag in route.tags if str(tag).startswith("agent:")]
