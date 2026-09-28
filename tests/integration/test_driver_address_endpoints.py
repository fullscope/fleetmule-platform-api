"""Address + endorsements round-trip through the driver/candidate routes.

ENG-845: ``create_driver``, ``update_driver``, ``create_candidate`` and
``update_candidate`` are the four agent-tagged write tools Molly has for a
person, and none of them had anywhere to put the address or the endorsements
printed on a CDL.  The fields are declared in fleetmule-core and land on the
driver's ``DriverApplication``; these tests drive them through HTTP, because
the service-level tests in fleetmule-core cannot see the route handing the
payload over, and that hand-off is where a key gets dropped.

Every test here is skipped at a fleetmule-core pin that predates the fields —
see ``_CORE_HAS_ADDRESS_FIELDS``.  Skipping rather than failing is deliberate:
in the window between this PR and the pin bump, ``DriverUpdate`` genuinely
does not declare them and ``extra="ignore"`` drops them, so a red test here
would name the wrong cause.  The condition is keyed on the field having
shipped, so a later rename fails these instead of quietly skipping them.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus, LifecycleStage
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.schemas.driver import DriverUpdate
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

_CORE_HAS_ADDRESS_FIELDS = "street_address" in DriverUpdate.model_fields

pytestmark = pytest.mark.skipif(
    not _CORE_HAS_ADDRESS_FIELDS,
    reason=(
        "pinned fleetmule-core predates the application-backed address fields "
        "on DriverCreate/DriverUpdate (ENG-845)"
    ),
)

_ADDRESS = {
    "street_address": "742 Evergreen Terrace, Apt 4",
    "city": "Seattle",
    "state_province": "WA",
    "zip_postal": "97201",
}


async def _carrier(db: AsyncSession, admin_user: User, usdot: str) -> Client:
    carrier = Client(name=f"Address Test {usdot}", usdot_number=usdot)
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=admin_user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
    return carrier


async def _application(db: AsyncSession, driver_id: int) -> DriverApplication | None:
    return (
        await db.exec(
            select(DriverApplication).where(DriverApplication.driver_id == driver_id)
        )
    ).first()


class TestDriverAddressWriteThrough:
    @pytest.mark.asyncio
    async def test_create_driver_stores_the_address(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "9100001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Sam",
                "last_name": "Rivera",
                "email": "sam.rivera@example.com",
                "endorsements": "M, N",
                **_ADDRESS,
            },
        )

        assert response.status_code == 201, response.text
        app = await _application(db, response.json()["id"])
        assert app is not None
        assert app.street_address == _ADDRESS["street_address"]
        assert app.city == "Seattle"
        assert app.state_province == "WA"
        assert app.zip_postal == "97201"
        assert app.endorsements == "M, N"

    @pytest.mark.asyncio
    async def test_update_driver_stores_the_address(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The reported flow: a driver created from a CDL has no application."""
        carrier = await _carrier(db, admin_user, "9100002")
        driver = Driver(
            client_id=carrier.id,
            first_name="Sam",
            last_name="Rivera",
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)
        assert await _application(db, driver.id) is None

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=dict(_ADDRESS),
        )

        assert response.status_code == 200, response.text
        app = await _application(db, driver.id)
        assert app is not None
        assert app.street_address == _ADDRESS["street_address"]
        assert app.zip_postal == "97201"

    @pytest.mark.asyncio
    async def test_update_candidate_stores_the_endorsements(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "9100003")
        candidate = Driver(
            client_id=carrier.id,
            first_name="Dana",
            last_name="Okafor",
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.lead,
        )
        await candidate.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"endorsements": "M, N"},
        )

        assert response.status_code == 200, response.text
        app = await _application(db, candidate.id)
        assert app is not None
        assert app.endorsements == "M, N"

    @pytest.mark.asyncio
    async def test_create_candidate_stores_the_address(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "9100004")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Jordan",
                "last_name": "Quinn",
                "email": "jordan.quinn@example.com",
                **_ADDRESS,
            },
        )

        assert response.status_code == 201, response.text
        app = await _application(db, response.json()["id"])
        assert app is not None
        assert app.city == "Seattle"

    @pytest.mark.asyncio
    async def test_the_ordinary_driver_columns_still_save_alongside(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The keys are removed from the payload before the Driver row is built.

        Doing that in the wrong place is how a change like this silently stops
        the ordinary fields from saving, and the response body would still
        look right because it is rendered from the same instance.
        """
        carrier = await _carrier(db, admin_user, "9100005")
        driver = Driver(
            client_id=carrier.id,
            first_name="Original",
            last_name="Name",
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"phone": "(206) 555-0100", **_ADDRESS},
        )

        assert response.status_code == 200, response.text
        # Re-select rather than trusting the response body, which is rendered
        # from the same instance the handler mutated.
        stored = (await db.exec(select(Driver).where(Driver.id == driver.id))).first()
        assert stored.phone == "(206) 555-0100"
        app = await _application(db, driver.id)
        assert app.street_address == _ADDRESS["street_address"]

    @pytest.mark.asyncio
    async def test_an_edit_with_no_address_mints_no_application(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The other side of the guard — an ordinary edit must not create a row."""
        carrier = await _carrier(db, admin_user, "9100006")
        driver = Driver(
            client_id=carrier.id,
            first_name="No",
            last_name="Address",
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"phone": "(206) 555-0100"},
        )

        assert response.status_code == 200, response.text
        assert await _application(db, driver.id) is None


class TestWhoMayWriteTheAddress:
    """The write-through widens what ``drivers.edit`` reaches — deliberately.

    The address lands on ``DriverApplication``, and the route that edits that
    record directly (``update_candidate_application``) asks for
    ``hiring.manage``.  ``update_driver`` asks for ``drivers.edit``, and
    ``driver_ops`` and ``molly_agent`` hold that without ``hiring.manage``, so
    those two can now write five application fields they could not write
    before.

    That is the intended answer rather than an oversight: a home address is a
    fact about the driver, of the same kind as the licence number and date of
    birth that ``drivers.edit`` has always covered, and ``driver_ops`` is the
    role that orders MVRs — which is the call that was failing for want of it.
    The rest of the application stays behind ``hiring.manage``, and the second
    test is what says so, since a widening nobody bounded is how the next
    field gets added to the set without anyone deciding.
    """

    @pytest.mark.asyncio
    async def test_driver_ops_can_write_the_address_through_update_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        admin_user: User,
    ):
        carrier = await _carrier(db, admin_user, "9100007")
        operator = User(
            email="ops-address@example.com",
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
        driver = Driver(
            client_id=carrier.id,
            first_name="Sam",
            last_name="Rivera",
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)
        headers = {
            "Authorization": f"Bearer {create_access_token(subject=operator.id)}"
        }

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers=headers,
            json=dict(_ADDRESS),
        )

        assert response.status_code == 200, response.text
        app = await _application(db, driver.id)
        assert app is not None
        assert app.street_address == _ADDRESS["street_address"]

    @pytest.mark.asyncio
    async def test_driver_ops_still_cannot_reach_the_rest_of_the_application(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        admin_user: User,
    ):
        """The bound on the widening above.

        ``update_candidate_application`` is the route that writes the SSN, the
        consents and the history collections. ``driver_ops`` must stay off it.
        """
        carrier = await _carrier(db, admin_user, "9100008")
        operator = User(
            email="ops-app@example.com",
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
        driver = Driver(
            client_id=carrier.id,
            first_name="Sam",
            last_name="Rivera",
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)
        headers = {
            "Authorization": f"Bearer {create_access_token(subject=operator.id)}"
        }

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/application",
            headers=headers,
            json={"street_address": "1 Main St"},
        )

        assert response.status_code == 403, response.text
