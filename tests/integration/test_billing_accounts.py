"""Integration tests for choosing *which* billing account a request acts on.

A member who holds ``carrier_admin`` + ``billing_manager`` under two different
carrier owners manages two separate balances, subscriptions and permit-card
pools.  The API used to resolve one of them implicitly (lowest carrier id), so
the settings tabs silently showed one owner's data with nothing saying whose.

These tests cover the fix:

- ``GET /users/me/billing/accounts`` lists every account the caller may act on,
  with the carriers each one covers.
- Every owner-scoped endpoint accepts ``?owner_id=`` to pick one of them.
- An ``owner_id`` the caller has no authority over is a 403, never a silent
  fallback to another account.
- Omitting ``owner_id`` keeps the historical default, so existing callers are
  unaffected.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash
from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio

ACCOUNTS = "/api/v1/users/me/billing/accounts"
CARDS = "/api/v1/users/me/permit-cards"

_RAW_CARD = {
    "card_holder_name": "Card Holder",
    "card_number": "4242424242424242",
    "card_expiry": "12/30",
    "card_cvv": "123",
    "billing_address": "1 Market St",
    "billing_city": "San Francisco",
    "billing_state": "CA",
    "billing_zip": "94107",
}


async def _make_user(db: AsyncSession, email: str, first_name: str) -> User:
    user = User(
        email=email,
        first_name=first_name,
        last_name="Owner",
        hashed_password=get_password_hash("password_123456"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


def _token(user: User) -> str:
    return create_access_token(token_version=0, subject=user.id)


async def _assign_role(
    db: AsyncSession, user: User, carrier_id: int, role_name: str
) -> None:
    """Assign a built-in carrier role (the ``carrier_id IS NULL`` role row)."""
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


async def _owned_carrier(
    db: AsyncSession, owner: User, usdot: str, name: str
) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        owner_id=owner.id,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await give_carrier_access(db, owner, carrier)
    return carrier


async def _delegate_billing(db: AsyncSession, member: User, carrier: Client) -> None:
    """Grant *member* the Admin + Billing Manager pair on *carrier*."""
    await _assign_role(db, member, carrier.id, "carrier_admin")
    await _assign_role(db, member, carrier.id, "billing_manager")


class TestListAccounts:
    async def test_no_authority_returns_empty_list_not_403(
        self, client: AsyncClient, test_token: str
    ):
        """The UI asks this before it knows the answer, so it must not 403."""
        res = await client.get(
            ACCOUNTS, headers={"Authorization": f"Bearer {test_token}"}
        )
        assert res.status_code == 200
        assert res.json() == []

    async def test_own_account_lists_the_carriers_it_funds(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        await _owned_carrier(db, test_user, "9970001", "Self Carrier")

        res = await client.get(
            ACCOUNTS, headers={"Authorization": f"Bearer {test_token}"}
        )
        assert res.status_code == 200
        body = res.json()
        assert len(body) == 1
        assert body[0]["owner_id"] == test_user.id
        assert body[0]["is_self"] is True
        assert [c["carrier_name"] for c in body[0]["carriers"]] == ["Self Carrier"]

    async def test_delegate_of_two_owners_sees_both_accounts(
        self, client: AsyncClient, db: AsyncSession
    ):
        owner_a = await _make_user(db, "acct_owner_a@example.com", "Alice")
        owner_b = await _make_user(db, "acct_owner_b@example.com", "Bob")
        carrier_a = await _owned_carrier(db, owner_a, "9970010", "Alpha Freight")
        carrier_b = await _owned_carrier(db, owner_b, "9970011", "Bravo Lines")

        member = await _make_user(db, "acct_delegate@example.com", "Dana")
        await _delegate_billing(db, member, carrier_a)
        await _delegate_billing(db, member, carrier_b)

        res = await client.get(
            ACCOUNTS, headers={"Authorization": f"Bearer {_token(member)}"}
        )
        assert res.status_code == 200
        body = res.json()
        assert [a["owner_id"] for a in body] == [owner_a.id, owner_b.id]
        assert all(a["is_self"] is False for a in body)
        # Each account is labelled by the carriers it covers — that's what the
        # switcher shows, and the whole point of the change.
        assert [c["carrier_name"] for c in body[0]["carriers"]] == ["Alpha Freight"]
        assert [c["carrier_name"] for c in body[1]["carriers"]] == ["Bravo Lines"]

    async def test_carriers_sharing_one_owner_collapse_into_one_account(
        self, client: AsyncClient, db: AsyncSession
    ):
        """One owner, two carriers — one balance, so one switcher entry."""
        owner = await _make_user(db, "acct_shared_owner@example.com", "Sam")
        first = await _owned_carrier(db, owner, "9970020", "Shared One")
        second = await _owned_carrier(db, owner, "9970021", "Shared Two")

        member = await _make_user(db, "acct_shared_delegate@example.com", "Dee")
        await _delegate_billing(db, member, first)
        await _delegate_billing(db, member, second)

        body = (
            await client.get(
                ACCOUNTS, headers={"Authorization": f"Bearer {_token(member)}"}
            )
        ).json()
        assert len(body) == 1
        assert {c["carrier_name"] for c in body[0]["carriers"]} == {
            "Shared One",
            "Shared Two",
        }

    async def test_admin_without_billing_manager_is_not_an_account(
        self, client: AsyncClient, db: AsyncSession
    ):
        """The two roles only grant billing authority when held together."""
        owner = await _make_user(db, "acct_partial_owner@example.com", "Pat")
        carrier = await _owned_carrier(db, owner, "9970030", "Partial Co")

        member = await _make_user(db, "acct_partial_member@example.com", "Mo")
        await _assign_role(db, member, carrier.id, "carrier_admin")

        res = await client.get(
            ACCOUNTS, headers={"Authorization": f"Bearer {_token(member)}"}
        )
        assert res.json() == []


class TestOwnerIdSelectsTheAccount:
    async def test_owner_id_reads_the_named_accounts_card_pool(
        self, client: AsyncClient, db: AsyncSession
    ):
        owner_a = await _make_user(db, "sel_owner_a@example.com", "Alice")
        owner_b = await _make_user(db, "sel_owner_b@example.com", "Bob")
        carrier_a = await _owned_carrier(db, owner_a, "9970100", "Alpha Freight")
        carrier_b = await _owned_carrier(db, owner_b, "9970101", "Bravo Lines")

        member = await _make_user(db, "sel_delegate@example.com", "Dana")
        await _delegate_billing(db, member, carrier_a)
        await _delegate_billing(db, member, carrier_b)
        headers = {"Authorization": f"Bearer {_token(member)}"}

        # One card in each owner's pool, added through the selected account.
        for owner, label in ((owner_a, "Alpha Card"), (owner_b, "Bravo Card")):
            created = await client.post(
                f"{CARDS}?owner_id={owner.id}",
                headers=headers,
                json={**_RAW_CARD, "card_label": label},
            )
            assert created.status_code == 201

        listed_a = await client.get(f"{CARDS}?owner_id={owner_a.id}", headers=headers)
        listed_b = await client.get(f"{CARDS}?owner_id={owner_b.id}", headers=headers)
        assert [c["card_label"] for c in listed_a.json()] == ["Alpha Card"]
        assert [c["card_label"] for c in listed_b.json()] == ["Bravo Card"]

    async def test_omitting_owner_id_keeps_the_historical_default(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Unchanged for existing callers: the lowest-carrier-id owner wins."""
        owner_a = await _make_user(db, "def_owner_a@example.com", "Alice")
        owner_b = await _make_user(db, "def_owner_b@example.com", "Bob")
        carrier_a = await _owned_carrier(db, owner_a, "9970110", "Alpha Freight")
        carrier_b = await _owned_carrier(db, owner_b, "9970111", "Bravo Lines")

        member = await _make_user(db, "def_delegate@example.com", "Dana")
        await _delegate_billing(db, member, carrier_a)
        await _delegate_billing(db, member, carrier_b)
        headers = {"Authorization": f"Bearer {_token(member)}"}

        await client.post(
            f"{CARDS}?owner_id={owner_a.id}",
            headers=headers,
            json={**_RAW_CARD, "card_label": "Alpha Card"},
        )
        default_listing = await client.get(CARDS, headers=headers)
        assert [c["card_label"] for c in default_listing.json()] == ["Alpha Card"]

        # ... and it is the account the switcher shows first.
        accounts = (await client.get(ACCOUNTS, headers=headers)).json()
        assert accounts[0]["owner_id"] == owner_a.id

    async def test_unauthorised_owner_id_is_403_not_a_silent_fallback(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Falling back would show the caller an account that isn't theirs."""
        owner_a = await _make_user(db, "den_owner_a@example.com", "Alice")
        stranger = await _make_user(db, "den_stranger@example.com", "Rae")
        carrier_a = await _owned_carrier(db, owner_a, "9970120", "Alpha Freight")
        await _owned_carrier(db, stranger, "9970121", "Stranger Co")

        member = await _make_user(db, "den_delegate@example.com", "Dana")
        await _delegate_billing(db, member, carrier_a)

        res = await client.get(
            f"{CARDS}?owner_id={stranger.id}",
            headers={"Authorization": f"Bearer {_token(member)}"},
        )
        assert res.status_code == 403

    async def test_owner_may_name_their_own_account(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        await _owned_carrier(db, test_user, "9970130", "Self Carrier")

        res = await client.get(
            f"{CARDS}?owner_id={test_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200

    async def test_non_owner_naming_their_own_id_is_still_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """`owner_id=me` must not become a way around the ownership gate."""
        res = await client.get(
            f"{CARDS}?owner_id={test_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403
