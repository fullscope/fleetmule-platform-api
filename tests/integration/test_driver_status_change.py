"""POST .../drivers/{id}/status and .../candidates/{id}/status (ENG-968).

The one way a driver's status changes. What each transition does is
``driver_status_service``'s business and tested in fleetmule-core; these pin
the HTTP contract — who may make which change, what the request must carry,
what comes back — and that the ordinary update refuses a status.
"""

from datetime import date, timedelta
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi.routing import APIRoute
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.task import Task
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import driver_archive
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token
from src.middleware import agent_policy

pytestmark = pytest.mark.asyncio

_HIRING = DriverStatus.screening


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


async def _person(db: AsyncSession, carrier: Client, status: DriverStatus) -> Driver:
    return await Driver(
        client_id=carrier.id,
        first_name="Rosa",
        last_name="Diaz",
        email=f"rosa.{status.value}@example.com",
        status=status,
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


def _url(carrier: Client, person: Driver, family: str = "drivers") -> str:
    return f"/api/v1/carriers/{carrier.id}/{family}/{person.id}/status"


async def _archive(db: AsyncSession, person: Driver) -> None:
    await driver_archive.archive(db, driver=person, actor=None, reason="Old")
    await db.commit()


class TestTransitions:
    async def test_a_hire_sets_the_hire_date_and_says_so(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST100001")
        candidate = await _person(db, carrier, DriverStatus.onboarding)

        with patch(
            "fleetmule_core.services.notification_service.notify_candidate_stage_changed",
            new_callable=AsyncMock,
        ) as notify:
            response = await client.post(
                _url(carrier, candidate),
                json={"status": "active", "date_of_hire": "2026-10-05"},
                headers=_auth(admin_token),
            )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["previous_status"] == "onboarding"
        assert body["status"] == "active"
        assert body["driver"]["status"] == "active"
        assert body["driver"]["date_of_hire"].startswith("2026-10-05")
        assert body["datatruck"] is None
        notify.assert_awaited_once()

    async def test_a_termination_needs_notes_and_a_date(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST100002")
        driver = await _person(db, carrier, DriverStatus.active)

        missing = await client.post(
            _url(carrier, driver),
            json={"status": "terminated", "termination_date": "2026-10-01"},
            headers=_auth(admin_token),
        )
        response = await client.post(
            _url(carrier, driver),
            json={
                "status": "terminated",
                "termination_date": "2026-10-01",
                "notes": "No-call no-show, three days",
            },
            headers=_auth(admin_token),
        )

        assert missing.status_code == 422
        assert "requires notes" in missing.text
        assert response.status_code == 200, response.text
        assert response.json()["driver"]["termination_date"] == "2026-10-01"
        tasks = (await db.exec(select(Task).where(Task.client_id == carrier.id))).all()
        # The AP and insurance-removal follow-ups ``/terminate`` opened too.
        assert len(tasks) == 2

    async def test_a_move_off_the_map_is_a_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST100003")
        candidate = await _person(db, carrier, DriverStatus.lead)

        response = await client.post(
            _url(carrier, candidate),
            json={"status": "inactive", "notes": "x"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 400
        assert "hired (active) first" in response.json()["detail"]
        await db.refresh(candidate)
        assert candidate.status == DriverStatus.lead

    async def test_archive_needs_a_reason_and_restore_brings_it_back(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST100004")
        candidate = await _person(db, carrier, DriverStatus.offer)

        no_reason = await client.post(
            _url(carrier, candidate, "candidates"),
            json={"status": "archived"},
            headers=_auth(admin_token),
        )
        archived = await client.post(
            _url(carrier, candidate, "candidates"),
            json={"status": "archived", "reason": "Took another offer"},
            headers=_auth(admin_token),
        )
        restored = await client.post(
            _url(carrier, candidate, "candidates"),
            json={"status": "restore", "notes": "Came back to us"},
            headers=_auth(admin_token),
        )

        assert no_reason.status_code == 422
        assert archived.status_code == 200, archived.text
        assert archived.json()["driver"]["archived_reason"] == "Took another offer"
        assert restored.status_code == 200, restored.text
        assert restored.json()["status"] == "offer"
        assert restored.json()["previous_status"] == "archived"

    async def test_a_change_queues_the_rescans(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        _no_dispatch,
    ):
        carrier = await _carrier(db, admin_user, "ST100005")
        driver = await _person(db, carrier, DriverStatus.active)

        await client.post(
            _url(carrier, driver),
            json={"status": "inactive", "notes": "Medical leave"},
            headers=_auth(admin_token),
        )

        _no_dispatch.assert_called_once_with(carrier.id, driver.id, compliance=True)


# Who may make which change: (status the record has, request, role, expected).
_RBAC_CASES = [
    # In hiring: hiring.manage — a recruiter, not driver_ops.
    (_HIRING, {"status": "offer"}, "recruiter", 200),
    (_HIRING, {"status": "offer"}, "driver_ops", 403),
    (_HIRING, {"status": "active"}, "recruiter", 200),
    (_HIRING, {"status": "active"}, "driver_ops", 403),
    (_HIRING, {"status": "archived", "reason": "x"}, "recruiter", 200),
    (_HIRING, {"status": "archived", "reason": "x"}, "driver_ops", 403),
    # A hired driver's moves: drivers.edit — driver_ops, not a recruiter.
    (DriverStatus.active, {"status": "inactive", "notes": "x"}, "driver_ops", 200),
    (DriverStatus.active, {"status": "inactive", "notes": "x"}, "recruiter", 403),
    (
        DriverStatus.active,
        {"status": "terminated", "notes": "x", "termination_date": "2026-10-01"},
        "driver_ops",
        200,
    ),
    (
        DriverStatus.active,
        {"status": "terminated", "notes": "x", "termination_date": "2026-10-01"},
        "recruiter",
        403,
    ),
    (DriverStatus.inactive, {"status": "active"}, "driver_ops", 200),
    (DriverStatus.inactive, {"status": "active"}, "recruiter", 403),
    # Back into hiring is still a hired driver's move (ENG-1092).
    (DriverStatus.active, {"status": "onboarding"}, "driver_ops", 200),
    (DriverStatus.active, {"status": "onboarding"}, "recruiter", 403),
    # Archiving a hired driver: drivers.delete.
    (DriverStatus.active, {"status": "archived", "reason": "x"}, "driver_ops", 200),
    (DriverStatus.active, {"status": "archived", "reason": "x"}, "recruiter", 403),
    # Nobody read-only changes anything.
    (_HIRING, {"status": "offer"}, "viewer", 403),
    (DriverStatus.active, {"status": "inactive", "notes": "x"}, "viewer", 403),
    (DriverStatus.active, {"status": "inactive", "notes": "x"}, "fleet_manager", 403),
]


class TestWhoMay:
    @pytest.mark.parametrize(
        ("current", "request_body", "role", "expected"), _RBAC_CASES
    )
    async def test_by_record_and_target(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        current,
        request_body,
        role,
        expected,
    ):
        carrier = await _carrier(db, admin_user, f"RB{uuid4().hex[:8]}")
        token = await _member_token(db, carrier, admin_user, role)
        person = await _person(db, carrier, current)

        response = await client.post(
            _url(carrier, person), json=request_body, headers=_auth(token)
        )

        assert response.status_code == expected, response.text
        await db.refresh(person)
        if expected == 403:
            assert person.status == current

    @pytest.mark.parametrize(
        ("archived_from", "role", "expected"),
        [
            (_HIRING, "recruiter", 200),
            (_HIRING, "driver_ops", 403),
            (DriverStatus.inactive, "driver_ops", 200),
            (DriverStatus.inactive, "recruiter", 403),
        ],
    )
    async def test_a_restore_takes_what_archiving_took(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        archived_from,
        role,
        expected,
    ):
        carrier = await _carrier(db, admin_user, f"RS{uuid4().hex[:8]}")
        token = await _member_token(db, carrier, admin_user, role)
        person = await _person(db, carrier, archived_from)
        await _archive(db, person)

        response = await client.post(
            _url(carrier, person, "candidates"),
            json={"status": "restore"},
            headers=_auth(token),
        )

        assert response.status_code == expected, response.text

    async def test_the_policy_gate_asks_the_same_question(
        self, db: AsyncSession, admin_user: User
    ):
        from src.main import app

        route = next(
            r
            for r in app.routes
            if isinstance(r, APIRoute) and r.operation_id == "change_driver_status"
        )
        carrier = await _carrier(db, admin_user, "ST200001")
        driver = await _person(db, carrier, DriverStatus.active)
        params = {"client_id": str(carrier.id), "driver_id": str(driver.id)}

        async def key(body: bytes) -> str | None:
            return await agent_policy._permission_key(route, db, params, body)

        assert await key(b'{"status": "archived", "reason": "x"}') == "drivers.delete"
        assert await key(b'{"status": "inactive", "notes": "x"}') == "drivers.edit"
        assert await key(b"not json") is None


class TestUpdatesRefuseAStatus:
    async def test_a_patch_that_changes_the_status_is_a_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST300001")
        driver = await _person(db, carrier, DriverStatus.active)
        candidate = await _person(db, carrier, DriverStatus.lead)

        driver_patch = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            json={"status": "terminated"},
            headers=_auth(admin_token),
        )
        candidate_patch = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}",
            json={"status": "screening", "notes": "x"},
            headers=_auth(admin_token),
        )

        assert driver_patch.status_code == 422
        assert f"/drivers/{driver.id}/status" in driver_patch.json()["detail"]
        assert candidate_patch.status_code == 422
        await db.refresh(driver)
        await db.refresh(candidate)
        assert driver.status == DriverStatus.active
        assert candidate.status == DriverStatus.lead
        assert candidate.notes is None

    async def test_a_patch_repeating_the_status_still_saves(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST300002")
        driver = await _person(db, carrier, DriverStatus.active)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            json={"status": "active", "phone": "5551234567"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        assert response.json()["phone"] == "5551234567"


class TestDeprecatedRoutes:
    async def test_the_archive_routes_take_a_reason(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST400001")
        driver = await _person(db, carrier, DriverStatus.inactive)
        candidate = await _person(db, carrier, DriverStatus.lead)

        driver_response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/archive",
            json={"reason": "Moved out of state"},
            headers=_auth(admin_token),
        )
        candidate_response = await client.request(
            "DELETE",
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}",
            json={"reason": "Not qualified"},
            headers=_auth(admin_token),
        )
        bare = await client.delete(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers=_auth(admin_token),
        )

        assert driver_response.status_code == 204
        assert candidate_response.status_code == 204
        assert bare.status_code == 204
        details = await driver_archive.archive_details(db, [driver.id, candidate.id])
        assert details[driver.id].reason == "Moved out of state"
        assert details[candidate.id].reason == "Not qualified"

    async def test_advance_writes_a_status_change(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST400002")
        candidate = await _person(db, carrier, DriverStatus.lead)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/advance",
            json={"stage": "screening"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        entry = (
            await db.exec(
                select(CandidateActivity).where(
                    CandidateActivity.driver_id == candidate.id
                )
            )
        ).one()
        assert entry.type == "status_changed"
        assert (entry.metadata_["from"], entry.metadata_["to"]) == (
            "lead",
            "screening",
        )

    async def test_terminate_still_takes_no_reason(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "ST400003")
        driver = await _person(db, carrier, DriverStatus.active)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            json={"termination_date": str(date(2026, 10, 2))},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        assert response.json()["termination_date"] == "2026-10-02"
