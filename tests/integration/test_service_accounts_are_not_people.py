"""Molly's service account is kept out of every surface built for people.

She holds a real carrier role, so a query over ``user_carrier_roles`` finds her
unless told not to, and a route that takes a user id reaches her although no
picker offers her. Lists and counts filter her out; the routes and helpers that
act on a supplied id refuse her. Each test here is one of the second kind, and
drives the real route or function with a real service account.

The exempt side sits beside each refusal — the same call for a person still
works — or a guard that refused everyone would pass.

Everything that builds a service account needs ``users.is_service``, so those
classes skip until the pinned ``fleetmule-core`` carries it. The invite-order
test needs no new column and runs at any pin, which is why the marker is on
classes rather than the module.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.utils.recruiter import resolve_recruiter_assignment
from tests.conftest import give_carrier_access, requires_agent_policy_core


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="People Surface Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _person(db: AsyncSession, carrier: Client, *, email: str) -> User:
    person = User(
        email=email,
        first_name="Rae",
        last_name="Cruit",
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await person.save(db)
    await give_carrier_access(db, person, carrier)
    return person


async def _molly_on(db: AsyncSession, carrier: Client) -> User:
    from fleetmule_core.services.agent_identity_service import (  # noqa: PLC0415
        ensure_molly_membership,
    )

    return await ensure_molly_membership(db, carrier.id)


async def _role_names(db: AsyncSession, user: User, carrier: Client) -> set[str]:
    result = await db.exec(
        select(CarrierRole.name)
        .join(UserCarrierRole, UserCarrierRole.carrier_role_id == CarrierRole.id)
        .where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == carrier.id,
        )
    )
    return set(result.all())


class TestInviteRefusesBeforeCreatingAnybody:
    """Refusals that depend only on the request come before the route creates
    the invitee and queues the invite email.

    Nothing leaked while they sat below that — the error rolls the session back
    and FastAPI drops the background task — but the route generated a password
    and flushed a user for a request it always refused, and one later change to
    where the commit happens turns that into a real account.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("role", "usdot"),
        [("carrier_owner", "PPL100001"), ("molly_agent", "PPL100002")],
    )
    async def test_a_refused_role_creates_no_invitee_first(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        role: str,
        usdot: str,
    ):
        carrier = await _carrier(db, usdot=usdot)
        await give_carrier_access(db, admin_user, carrier)

        with patch("src.api.v1.endpoints.carriers.generate_password") as generate:
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/members/invite",
                headers=_auth(admin_token),
                json={"email": "newcomer@example.com", "carrier_role_name": role},
            )

        assert response.status_code == 400
        generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_allowed_role_still_creates_the_invitee(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The exempt side: moving the refusals up must not refuse this."""
        carrier = await _carrier(db, usdot="PPL100003")
        await give_carrier_access(db, admin_user, carrier)

        with patch(
            "src.api.v1.endpoints.carriers.generate_password",
            return_value="Temp-Pass-123",
        ) as generate:
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/members/invite",
                headers=_auth(admin_token),
                json={"email": "welcome@example.com", "carrier_role_name": "viewer"},
            )

        assert response.status_code in (200, 201), response.text
        generate.assert_called_once()


@requires_agent_policy_core
class TestMemberRoleRoutesRefuseTheServiceAccount:
    """Assign and revoke take a user id, so hiding her from the member list is
    not the guard. Her roles follow her agent settings and nothing else."""

    @pytest.mark.asyncio
    async def test_she_is_given_no_role_and_a_person_still_is(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="PPL200001")
        await give_carrier_access(db, admin_user, carrier)
        molly = await _molly_on(db, carrier)
        person = await _person(db, carrier, email="assign-person@example.com")

        refused = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{molly.id}/roles",
            headers=_auth(admin_token),
            json={"carrier_role_name": "carrier_admin"},
        )
        allowed = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{person.id}/roles",
            headers=_auth(admin_token),
            json={"carrier_role_name": "carrier_admin"},
        )

        assert refused.status_code == 400
        assert "service account" in refused.json()["detail"]
        assert await _role_names(db, molly, carrier) == {"molly_agent"}
        assert allowed.status_code == 200, allowed.text
        assert "carrier_admin" in await _role_names(db, person, carrier)

    @pytest.mark.asyncio
    async def test_her_role_is_not_revoked_and_a_persons_still_is(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="PPL200002")
        await give_carrier_access(db, admin_user, carrier)
        molly = await _molly_on(db, carrier)
        person = await _person(db, carrier, email="revoke-person@example.com")
        granted = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{person.id}/roles",
            headers=_auth(admin_token),
            json={"carrier_role_name": "viewer"},
        )
        assert granted.status_code == 200, granted.text

        refused = await client.delete(
            f"/api/v1/carriers/{carrier.id}/members/{molly.id}/roles/molly_agent",
            headers=_auth(admin_token),
        )
        allowed = await client.delete(
            f"/api/v1/carriers/{carrier.id}/members/{person.id}/roles/viewer",
            headers=_auth(admin_token),
        )

        assert refused.status_code == 400
        assert await _role_names(db, molly, carrier) == {"molly_agent"}
        assert allowed.status_code == 204, allowed.text
        assert "viewer" not in await _role_names(db, person, carrier)


@requires_agent_policy_core
class TestARecruiterIsAPerson:
    @pytest.mark.asyncio
    async def test_she_cannot_be_set_as_a_recruiter_by_id(self, db: AsyncSession):
        """ "Is a member of the carrier" alone admits her — she holds a role."""
        carrier = await _carrier(db, usdot="PPL300001")
        molly = await _molly_on(db, carrier)
        person = await _person(db, carrier, email="recruiter-person@example.com")

        with pytest.raises(HTTPException) as refused:
            await resolve_recruiter_assignment(
                db, carrier.id, {"recruiter_user_id": molly.id}
            )
        assert refused.value.status_code == 400

        data = {"recruiter_user_id": person.id}
        await resolve_recruiter_assignment(db, carrier.id, data)
        assert data["recruiter_assigned"] == "Rae Cruit"
