"""Integration tests for the owner permit-card pool + per-carrier assignment."""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services.billing import card_service
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import get_password_hash
from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio

BASE = "/api/v1/users/me/permit-cards"


async def _make_member(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="Member",
        last_name="User",
        hashed_password=get_password_hash("member_password_123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


async def _assign_carrier_role(
    db: AsyncSession, user: User, carrier_id: int, role_name: str
) -> None:
    """Directly assign a built-in carrier role (``carrier_id IS NULL`` row)."""
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name,
                CarrierRole.carrier_id.is_(None),
            )
        )
    ).first()
    assert role is not None, f"built-in role {role_name!r} not seeded"
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier_id, carrier_role_id=role.id
    ).save(db)


_RAW = {
    "card_label": "Company Visa",
    "card_holder_name": "Jane Owner",
    "card_number": "4242424242424242",
    "card_expiry": "12/30",
    "card_cvv": "123",
    # The full billing address is mandatory — portals run AVS against it.
    "billing_address": "1 Market St",
    "billing_city": "San Francisco",
    "billing_state": "CA",
    "billing_zip": "94107",
}


async def _make_owned_carrier(db: AsyncSession, user, usdot: str) -> Client:
    carrier = Client(
        name="Permit Carrier",
        usdot_number=usdot,
        owner_id=user.id,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    return carrier


class TestPermitCardCrud:
    async def test_non_owner_forbidden(self, client: AsyncClient, test_token: str):
        res = await client.get(BASE, headers={"Authorization": f"Bearer {test_token}"})
        assert res.status_code == 403

    async def test_create_and_list(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        await _make_owned_carrier(db, test_user, "9991000")
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.post(BASE, headers=headers, json=_RAW)
        assert res.status_code == 201
        card = res.json()
        assert card["card_last_four"] == "4242"
        # Raw PAN/CVV are never returned.
        assert "card_number" not in card and "card_cvv" not in card

        listed = await client.get(BASE, headers=headers)
        assert listed.status_code == 200
        assert card["id"] in [c["id"] for c in listed.json()]

    async def test_update_card(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        await _make_owned_carrier(db, test_user, "9991001")
        headers = {"Authorization": f"Bearer {test_token}"}
        created = (await client.post(BASE, headers=headers, json=_RAW)).json()

        res = await client.patch(
            f"{BASE}/{created['id']}",
            headers=headers,
            json={"card_label": "Renamed"},
        )
        assert res.status_code == 200
        assert res.json()["card_label"] == "Renamed"

    async def test_billing_address_round_trips(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        """The card's own billing address is stored, returned and editable."""
        await _make_owned_carrier(db, test_user, "9991003")
        headers = {"Authorization": f"Bearer {test_token}"}

        created = (
            await client.post(
                BASE,
                headers=headers,
                json={
                    **_RAW,
                    "billing_address": "  123 Main St  ",
                    "billing_city": "Albuquerque",
                    "billing_state": "NM",
                },
            )
        ).json()
        # Surrounding whitespace is trimmed before storage.
        assert created["billing_address"] == "123 Main St"
        assert created["billing_city"] == "Albuquerque"
        assert created["billing_state"] == "NM"

        updated = await client.patch(
            f"{BASE}/{created['id']}",
            headers=headers,
            json={
                "billing_address": "456 Central Ave",
                "billing_city": "Santa Fe",
                "billing_state": "New Mexico",
            },
        )
        assert updated.status_code == 200
        assert updated.json()["billing_address"] == "456 Central Ave"
        assert updated.json()["billing_city"] == "Santa Fe"
        assert updated.json()["billing_state"] == "New Mexico"

    @pytest.mark.parametrize(
        "field", ["billing_address", "billing_city", "billing_state", "billing_zip"]
    )
    async def test_create_requires_each_billing_address_field(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, field: str
    ):
        await _make_owned_carrier(db, test_user, "9992000")
        headers = {"Authorization": f"Bearer {test_token}"}

        missing = {k: v for k, v in _RAW.items() if k != field}
        assert (await client.post(BASE, headers=headers, json=missing)).status_code == (
            422
        )
        # Whitespace-only is rejected the same way as a missing key.
        assert (
            await client.post(BASE, headers=headers, json={**_RAW, field: "   "})
        ).status_code == 422

    @pytest.mark.parametrize(
        "field", ["billing_address", "billing_city", "billing_state", "billing_zip"]
    )
    async def test_update_cannot_clear_a_billing_address_field(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, field: str
    ):
        await _make_owned_carrier(db, test_user, "9993000")
        headers = {"Authorization": f"Bearer {test_token}"}
        created = (await client.post(BASE, headers=headers, json=_RAW)).json()

        for blank in (None, ""):
            res = await client.patch(
                f"{BASE}/{created['id']}", headers=headers, json={field: blank}
            )
            assert res.status_code == 422

        # Omitting it entirely still means "leave unchanged".
        res = await client.patch(
            f"{BASE}/{created['id']}", headers=headers, json={"card_label": "Renamed"}
        )
        assert res.status_code == 200
        assert res.json()[field] == _RAW[field]

    async def test_delete_card(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        await _make_owned_carrier(db, test_user, "9991002")
        headers = {"Authorization": f"Bearer {test_token}"}
        created = (await client.post(BASE, headers=headers, json=_RAW)).json()

        res = await client.delete(f"{BASE}/{created['id']}", headers=headers)
        assert res.status_code == 204

        listed = await client.get(BASE, headers=headers)
        assert created["id"] not in [c["id"] for c in listed.json()]


class TestPermitCardDelegatedAccess:
    """A member holding BOTH carrier_admin + billing_manager may manage the
    owner's permit-card pool; a member with only one of the two is 403'd."""

    async def _owner_and_carrier(self, db: AsyncSession, usdot: str):
        owner = await _make_member(db, f"cardowner{usdot}@example.com")
        carrier = await _make_owned_carrier(db, owner, usdot)
        return owner, carrier

    async def test_admin_plus_billing_manager_manages_owner_pool(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        owner, carrier = await self._owner_and_carrier(db, "9991500")
        await _assign_carrier_role(db, test_user, carrier.id, "carrier_admin")
        await _assign_carrier_role(db, test_user, carrier.id, "billing_manager")
        headers = {"Authorization": f"Bearer {test_token}"}

        # The delegated member adds a card — it lands in the OWNER's pool.
        res = await client.post(BASE, headers=headers, json=_RAW)
        assert res.status_code == 201
        owner_cards = await card_service.list_permit_cards(db, owner.id)
        assert res.json()["id"] in [c.id for c in owner_cards]

    async def test_billing_manager_only_forbidden(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        _, carrier = await self._owner_and_carrier(db, "9991501")
        await _assign_carrier_role(db, test_user, carrier.id, "billing_manager")
        res = await client.get(BASE, headers={"Authorization": f"Bearer {test_token}"})
        assert res.status_code == 403

    async def test_carrier_admin_only_forbidden(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        _, carrier = await self._owner_and_carrier(db, "9991502")
        await _assign_carrier_role(db, test_user, carrier.id, "carrier_admin")
        res = await client.get(BASE, headers={"Authorization": f"Bearer {test_token}"})
        assert res.status_code == 403


class TestPermitCardAssignment:
    async def test_assign_and_list(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        carrier = await _make_owned_carrier(db, test_user, "9991010")
        headers = {"Authorization": f"Bearer {test_token}"}
        card = (await client.post(BASE, headers=headers, json=_RAW)).json()

        res = await client.put(
            f"{BASE}/assignments/{carrier.id}",
            headers=headers,
            json={"card_id": card["id"]},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["carrier_id"] == carrier.id
        assert body["card_id"] == card["id"]

        listed = await client.get(f"{BASE}/assignments", headers=headers)
        assert listed.status_code == 200
        rows = {r["carrier_id"]: r for r in listed.json()}
        assert rows[carrier.id]["card_id"] == card["id"]
        assert rows[carrier.id]["carrier_name"] == carrier.name

    async def test_list_reports_the_card_actually_charged(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        """/assignments must expose the effective card, not just the pick.

        The settings UI used to render a bare "—" for a carrier whose assigned
        card had been removed, which read as "nothing set" while permit runs
        charged the oldest pool card.
        """
        carrier = await _make_owned_carrier(db, test_user, "9991014")
        headers = {"Authorization": f"Bearer {test_token}"}
        oldest = (await client.post(BASE, headers=headers, json=_RAW)).json()
        second = (
            await client.post(
                BASE,
                headers=headers,
                json={
                    **_RAW,
                    "card_label": "Second",
                    "card_number": "4000000000000002",
                },
            )
        ).json()

        # Adding the first card configures the carrier outright — no implicit
        # fallback left to reason about.
        rows = {
            r["carrier_id"]: r
            for r in (await client.get(f"{BASE}/assignments", headers=headers)).json()
        }
        row = rows[carrier.id]
        assert row["card_id"] == oldest["id"]
        assert row["is_fallback"] is False
        assert row["assignment_is_stale"] is False
        assert row["effective_card_id"] == oldest["id"]

        # Explicit pick → effective card is the pick, no fallback.
        await client.put(
            f"{BASE}/assignments/{carrier.id}",
            headers=headers,
            json={"card_id": second["id"]},
        )
        rows = {
            r["carrier_id"]: r
            for r in (await client.get(f"{BASE}/assignments", headers=headers)).json()
        }
        row = rows[carrier.id]
        assert row["card_id"] == second["id"]
        assert row["effective_card_id"] == second["id"]
        assert row["is_fallback"] is False

        # Removing the picked card moves the carrier onto the remaining card
        # rather than leaving a pointer to a dead one.
        assert (
            await client.delete(f"{BASE}/{second['id']}", headers=headers)
        ).status_code == 204
        rows = {
            r["carrier_id"]: r
            for r in (await client.get(f"{BASE}/assignments", headers=headers)).json()
        }
        row = rows[carrier.id]
        assert row["card_id"] == oldest["id"]
        assert row["assignment_is_stale"] is False
        assert row["is_fallback"] is False
        assert row["effective_card_id"] == oldest["id"]

    async def test_assign_unowned_carrier_404(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        # test_user owns carrier A (so they pass require_carrier_owner) but not B.
        await _make_owned_carrier(db, test_user, "9991011")
        other = Client(
            name="Not Mine", usdot_number="9991012", driver_count=0, vehicle_count=0
        )
        await other.save(db)
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.put(
            f"{BASE}/assignments/{other.id}",
            headers=headers,
            json={"card_id": None},
        )
        assert res.status_code == 404

    async def test_assign_foreign_card_422(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        carrier = await _make_owned_carrier(db, test_user, "9991013")
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.put(
            f"{BASE}/assignments/{carrier.id}",
            headers=headers,
            json={"card_id": 999999},
        )
        assert res.status_code == 422


class TestAssignedCardSelection:
    """Core service used by the permit worker to pick a carrier's card."""

    async def test_assigned_card_then_fallback(self, db: AsyncSession, test_user):
        carrier = await _make_owned_carrier(db, test_user, "9991020")
        primary = await card_service.create_card(
            db,
            test_user,
            card_label="Primary",
            card_holder_name="Jane",
            card_number="4242424242424242",
            card_expiry="12/30",
            card_cvv="123",
            billing_address="1 Market St",
            billing_city="San Francisco",
            billing_state="CA",
            billing_zip="94107",
        )
        second = await card_service.create_card(
            db,
            test_user,
            card_label="Second",
            card_holder_name="Jane",
            card_number="4000000000000002",
            card_expiry="11/29",
            card_cvv="456",
            billing_address="2 Market St",
            billing_city="San Francisco",
            billing_state="CA",
            billing_zip="94107",
        )

        # Unassigned → falls back to the owner's first pool card.
        fallback = await card_service.assigned_permit_card_for_carrier(db, carrier.id)
        assert fallback is not None and fallback.id == primary.id

        # Assigned → uses the explicit card.
        await card_service.set_carrier_card(db, carrier.id, second.id)
        assigned = await card_service.assigned_permit_card_for_carrier(db, carrier.id)
        assert assigned is not None and assigned.id == second.id

    async def test_removing_assigned_card_detaches_the_assignment(
        self, db: AsyncSession, test_user
    ):
        """Replacing a carrier's card must not silently revert it to the oldest.

        Cards are soft-deleted, so the ``ON DELETE SET NULL`` FK never fires.
        Left alone the assignment kept pointing at the dead card, the resolver
        rejected it, and the carrier fell back to the owner's *first* pool card
        — charging the operator's oldest card instead of the replacement they
        had just added.
        """
        carrier = await _make_owned_carrier(db, test_user, "9991021")
        oldest = await card_service.create_card(
            db,
            test_user,
            card_label="Oldest",
            card_holder_name="Jane",
            card_number="4242424242424242",
            card_expiry="12/30",
            card_cvv="123",
            billing_address="1 Market St",
            billing_city="San Francisco",
            billing_state="CA",
            billing_zip="94107",
        )
        assigned = await card_service.create_card(
            db,
            test_user,
            card_label="Assigned",
            card_holder_name="Jane",
            card_number="4000000000000002",
            card_expiry="11/29",
            card_cvv="456",
            billing_address="2 Market St",
            billing_city="San Francisco",
            billing_state="CA",
            billing_zip="94107",
        )
        await card_service.set_carrier_card(db, carrier.id, assigned.id)

        # The operator "updates the card": remove the assigned one, add its
        # replacement.
        await card_service.delete_card(db, assigned)

        # The dead pointer is replaced by a live card, never left dangling.
        row = await card_service.get_assignment(db, carrier.id)
        assert row is not None and row.card_id == oldest.id

        replacement = await card_service.create_card(
            db,
            test_user,
            card_label="Replacement",
            card_holder_name="Jane",
            card_number="5555555555554444",
            card_expiry="10/31",
            card_cvv="789",
            billing_address="3 Market St",
            billing_city="San Francisco",
            billing_state="CA",
            billing_zip="94107",
        )

        # Re-picking the replacement sticks.
        await card_service.set_carrier_card(db, carrier.id, replacement.id)
        got = await card_service.assigned_permit_card_for_carrier(db, carrier.id)
        assert got is not None and got.id == replacement.id, (
            f"picked {got.card_label!r}, not the replacement"
        )
        assert got.id != oldest.id

    async def test_deleting_an_unassigned_card_leaves_others_alone(
        self, db: AsyncSession, test_user
    ):
        """Detaching is scoped to the deleted card, not the whole pool."""
        carrier = await _make_owned_carrier(db, test_user, "9991022")
        keeper = await card_service.create_card(
            db,
            test_user,
            card_label="Keeper",
            card_holder_name="Jane",
            card_number="4242424242424242",
            card_expiry="12/30",
            card_cvv="123",
            billing_address="1 Market St",
            billing_city="San Francisco",
            billing_state="CA",
            billing_zip="94107",
        )
        spare = await card_service.create_card(
            db,
            test_user,
            card_label="Spare",
            card_holder_name="Jane",
            card_number="4000000000000002",
            card_expiry="11/29",
            card_cvv="456",
            billing_address="2 Market St",
            billing_city="San Francisco",
            billing_state="CA",
            billing_zip="94107",
        )
        await card_service.set_carrier_card(db, carrier.id, keeper.id)

        await card_service.delete_card(db, spare)

        row = await card_service.get_assignment(db, carrier.id)
        assert row is not None and row.card_id == keeper.id
        got = await card_service.assigned_permit_card_for_carrier(db, carrier.id)
        assert got is not None and got.id == keeper.id


class TestPermitCardAlwaysConfigured:
    """Owner has at least one permit card ⇒ every carrier has one configured.

    The card is materialised on ``carrier_permit_cards`` rather than re-derived
    at run time, so Settings and the permit worker read the same explicit row.
    """

    async def _card(self, db, user, label: str, pan: str):
        return await card_service.create_card(
            db,
            user,
            card_label=label,
            card_holder_name="Jane",
            card_number=pan,
            card_expiry="12/30",
            card_cvv="123",
            billing_address="1 Market St",
            billing_city="San Francisco",
            billing_state="CA",
            billing_zip="94107",
        )

    async def test_first_card_backfills_existing_carriers(
        self, db: AsyncSession, test_user
    ):
        """Adding the first card configures carriers that predate it."""
        a = await _make_owned_carrier(db, test_user, "9994000")
        b = await _make_owned_carrier(db, test_user, "9994001")
        assert await card_service.get_assignment(db, a.id) is None

        first = await self._card(db, test_user, "First", "4242424242424242")

        for carrier in (a, b):
            row = await card_service.get_assignment(db, carrier.id)
            assert row is not None and row.card_id == first.id

    async def test_later_cards_do_not_steal_existing_assignments(
        self, db: AsyncSession, test_user
    ):
        """A second card must not silently repoint carriers already configured."""
        carrier = await _make_owned_carrier(db, test_user, "9994002")
        first = await self._card(db, test_user, "First", "4242424242424242")
        await self._card(db, test_user, "Second", "4000000000000002")

        row = await card_service.get_assignment(db, carrier.id)
        assert row is not None and row.card_id == first.id

    async def test_new_carrier_inherits_the_default_card(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        """A carrier created after the pool exists starts configured.

        Goes through the real POST so it exercises the production path — the
        create endpoint sets ``owner_id`` inline rather than calling
        ``set_initial_owner`` (that helper commits, which would break the
        endpoint's single-transaction guarantee).
        """
        headers = {"Authorization": f"Bearer {test_token}"}
        first = await self._card(db, test_user, "First", "4242424242424242")

        res = await client.post(
            "/api/v1/carriers/",
            headers=headers,
            json={"name": "Fresh Carrier", "usdot_number": "9994003"},
        )
        assert res.status_code in (200, 201), res.text
        carrier_id = res.json()["id"]

        row = await card_service.get_assignment(db, carrier_id)
        assert row is not None and row.card_id == first.id

    async def test_clearing_an_assignment_falls_back_to_the_default(
        self, db: AsyncSession, test_user
    ):
        """ "No specific card" means the default card, not no card."""
        carrier = await _make_owned_carrier(db, test_user, "9994004")
        first = await self._card(db, test_user, "First", "4242424242424242")
        second = await self._card(db, test_user, "Second", "4000000000000002")
        await card_service.set_carrier_card(db, carrier.id, second.id)

        await card_service.set_carrier_card(db, carrier.id, None)
        got = await card_service.ensure_carrier_permit_card(db, carrier.id)

        assert got is not None and got.id == first.id
        row = await card_service.get_assignment(db, carrier.id)
        assert row is not None and row.card_id == first.id

    async def test_deleting_the_last_card_leaves_nothing_to_charge(
        self, db: AsyncSession, test_user
    ):
        """With an empty pool the assignment is cleared, not left dangling."""
        carrier = await _make_owned_carrier(db, test_user, "9994005")
        only = await self._card(db, test_user, "Only", "4242424242424242")
        assert (await card_service.get_assignment(db, carrier.id)).card_id == only.id

        await card_service.delete_card(db, only)

        row = await card_service.get_assignment(db, carrier.id)
        assert row is not None and row.card_id is None
        assert await card_service.assigned_permit_card_for_carrier(db, carrier.id) is (
            None
        )

    async def test_endpoint_reports_every_carrier_as_configured(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        carrier = await _make_owned_carrier(db, test_user, "9994006")
        headers = {"Authorization": f"Bearer {test_token}"}
        card = (await client.post(BASE, headers=headers, json=_RAW)).json()

        rows = {
            r["carrier_id"]: r
            for r in (await client.get(f"{BASE}/assignments", headers=headers)).json()
        }
        row = rows[carrier.id]
        assert row["card_id"] == card["id"]
        assert row["effective_card_id"] == card["id"]
        assert row["is_fallback"] is False
        assert row["assignment_is_stale"] is False


class TestAssignedCardEndpoint:
    """GET /carriers/{id}/permits/assigned-card — carrier-scoped read."""

    async def test_reflects_fallback_then_explicit(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        carrier = await _make_owned_carrier(db, test_user, "9991030")
        headers = {"Authorization": f"Bearer {test_token}"}
        url = f"/api/v1/carriers/{carrier.id}/permits/assigned-card"

        # No cards yet → null summary.
        r0 = await client.get(url, headers=headers)
        assert r0.status_code == 200
        assert r0.json()["card_id"] is None

        # Adding the owner's first card configures this carrier explicitly, so
        # it is reported as a real assignment, not a fallback.
        card = (await client.post(BASE, headers=headers, json=_RAW)).json()
        r1 = await client.get(url, headers=headers)
        b1 = r1.json()
        assert b1["card_id"] == card["id"]
        assert b1["card_last_four"] == "4242"
        assert b1["is_fallback"] is False

        # Explicit assignment → not a fallback.
        await client.put(
            f"{BASE}/assignments/{carrier.id}",
            headers=headers,
            json={"card_id": card["id"]},
        )
        r2 = await client.get(url, headers=headers)
        assert r2.json()["is_fallback"] is False
