"""SSN entry on the driver and candidate edit routes (ENG-1048).

A carrier whose drivers signed consents without an application could not
order an AccuSource MVR, which is refused without an SSN, and had nowhere to
enter one.  ``DriverUpdate.ssn`` (fleetmule-core) now takes it onto the
driver's ``DriverApplication``, encrypted, where every MVR order reads it.

What these drive through HTTP that core's own tests cannot: the number never
comes back — not in the update's response, not in the detail read, not in
an error — only ``ssn_on_file``; and ``update_driver``, which asks only for
``drivers.edit``, refuses it without ``hiring.manage``.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

_SSN = "123-45-6789"
_DIGITS = "123456789"


async def _carrier(db: AsyncSession, admin_user: User, usdot: str) -> Client:
    carrier = Client(name=f"SSN Test {usdot}", usdot_number=usdot)
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=admin_user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
    return carrier


async def _driver(
    db: AsyncSession, carrier: Client, status: DriverStatus = DriverStatus.active
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Sam",
        last_name="Rivera",
        phone="(206) 555-0100",
        status=status,
    )
    await driver.save(db)
    return driver


async def _application(db: AsyncSession, driver_id: int) -> DriverApplication | None:
    return (
        await db.exec(
            select(DriverApplication).where(DriverApplication.driver_id == driver_id)
        )
    ).first()


def _never_says_it(text: str) -> None:
    assert _DIGITS not in text.replace("-", "").replace(" ", "")


async def _driver_ops_headers(
    db: AsyncSession, carrier: Client, super_admin_user: User, email: str
) -> dict[str, str]:
    """``drivers.edit`` without ``hiring.manage`` — the same holding as Molly's."""
    operator = User(
        email=email,
        first_name="Ops",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await operator.save(db)
    await assign_carrier_role(
        db,
        user=operator,
        carrier_id=carrier.id,
        role_name="driver_ops",
        actor=super_admin_user,
    )
    return {
        "Authorization": f"Bearer {create_access_token(token_version=0, subject=operator.id)}"
    }


class TestDriverSsnEntry:
    @pytest.mark.asyncio
    async def test_update_driver_stores_it_and_never_returns_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "9104801")
        driver = await _driver(db, carrier)
        assert await _application(db, driver.id) is None

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"ssn": _DIGITS},
        )

        assert response.status_code == 200, response.text
        assert "ssn" not in response.json()
        _never_says_it(response.text)
        app = await _application(db, driver.id)
        assert app is not None
        assert app.ssn_decrypted == _SSN

    @pytest.mark.asyncio
    async def test_the_detail_read_says_on_file_and_nothing_more(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "9104802")
        driver = await _driver(db, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}"

        before = await client.get(url, headers=headers)
        assert before.status_code == 200, before.text
        assert before.json()["ssn_on_file"] is False

        await client.patch(url, headers=headers, json={"ssn": _SSN})

        after = await client.get(url, headers=headers)
        assert after.status_code == 200, after.text
        assert after.json()["ssn_on_file"] is True
        _never_says_it(after.text)

    @pytest.mark.asyncio
    async def test_a_blank_beside_other_edits_keeps_the_one_on_file(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The edit form sends its untouched SSN box along with everything else."""
        carrier = await _carrier(db, admin_user, "9104803")
        driver = await _driver(db, carrier)
        seeded = DriverApplication(driver_id=driver.id)
        seeded.ssn_decrypted = _SSN
        await seeded.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"ssn": "", "phone": "(206) 555-0199"},
        )

        assert response.status_code == 200, response.text
        app = await _application(db, driver.id)
        assert app.ssn_decrypted == _SSN

    @pytest.mark.asyncio
    async def test_a_malformed_number_is_refused_without_repeating_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "9104804")
        driver = await _driver(db, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"ssn": "98765432", "phone": "(206) 555-0199"},
        )

        assert response.status_code == 400, response.text
        assert "9 digits" in response.json()["detail"]
        assert "98765432" not in response.text
        # Refused before anything was written.
        stored = (await db.exec(select(Driver).where(Driver.id == driver.id))).first()
        assert stored.phone == "(206) 555-0100"
        assert await _application(db, driver.id) is None


class TestCandidateSsnEntry:
    @pytest.mark.asyncio
    async def test_update_candidate_stores_it_and_the_detail_says_on_file(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The MVR is ordered from the candidate's page, so the field is there too."""
        carrier = await _carrier(db, admin_user, "9104805")
        candidate = await _driver(db, carrier, status=DriverStatus.lead)
        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"

        response = await client.patch(url, headers=headers, json={"ssn": _SSN})

        assert response.status_code == 200, response.text
        _never_says_it(response.text)
        app = await _application(db, candidate.id)
        assert app is not None
        assert app.ssn_decrypted == _SSN

        detail = await client.get(url, headers=headers)
        assert detail.status_code == 200, detail.text
        assert detail.json()["ssn_on_file"] is True
        _never_says_it(detail.text)


class TestWhoMayEnterAnSsn:
    """``update_driver`` asks for ``drivers.edit``; an SSN needs more.

    ``driver_ops`` and ``molly_agent`` hold ``drivers.edit`` without
    ``hiring.manage``, the permission the application's own route — the other
    way to write an SSN — asks for, and the one every MVR order needs.  The
    address rode that widening on purpose (``TestWhoMayWriteTheAddress``);
    the SSN must not.
    """

    @pytest.mark.asyncio
    async def test_driver_ops_is_refused_and_nothing_is_saved(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        admin_user: User,
    ):
        carrier = await _carrier(db, admin_user, "9104806")
        driver = await _driver(db, carrier)
        headers = await _driver_ops_headers(
            db, carrier, super_admin_user, "ops-ssn@example.com"
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers=headers,
            json={"ssn": _SSN, "phone": "(206) 555-0199"},
        )

        assert response.status_code == 403, response.text
        _never_says_it(response.text)
        stored = (await db.exec(select(Driver).where(Driver.id == driver.id))).first()
        assert stored.phone == "(206) 555-0100"
        assert await _application(db, driver.id) is None

    @pytest.mark.asyncio
    async def test_driver_ops_can_still_save_an_edit_with_the_box_left_blank(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        admin_user: User,
    ):
        """A blank is not an SSN write, so it must not cost the rest of the edit."""
        carrier = await _carrier(db, admin_user, "9104807")
        driver = await _driver(db, carrier)
        headers = await _driver_ops_headers(
            db, carrier, super_admin_user, "ops-blank@example.com"
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers=headers,
            json={"ssn": "", "phone": "(206) 555-0199"},
        )

        assert response.status_code == 200, response.text
        stored = (await db.exec(select(Driver).where(Driver.id == driver.id))).first()
        assert stored.phone == "(206) 555-0199"
