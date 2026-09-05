"""Tests for the carrier-scoped Telegram destination check.

Exercised against real rows in the two tables a connected chat is recorded in
(``bot_allowed_groups``, ``bot_allowed_dms``) rather than a stubbed set,
because what the service is *for* is deciding which rows count: active or
not, and which carrier owns them.
"""

from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.telegram_destination_service import (
    drop_unconnected_chat_ids,
    get_connected_chat_ids,
    partition_chat_ids,
    split_connected,
)


async def _make_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name=f"Carrier {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


async def _connect_group(
    db: AsyncSession, carrier: Client, group_id: str, *, is_active: bool = True
) -> BotAllowedGroup:
    group = BotAllowedGroup(
        telegram_group_id=group_id,
        telegram_group_title="Group",
        client_id=carrier.id,
        is_active=is_active,
    )
    await group.save(db)
    return group


async def _connect_dm(
    db: AsyncSession, carrier: Client, tg_user_id: str, *, is_active: bool = True
) -> BotAllowedDM:
    dm = BotAllowedDM(
        telegram_user_id=tg_user_id,
        display_name="Dispatcher",
        client_id=carrier.id,
        is_active=is_active,
    )
    await dm.save(db)
    return dm


class TestGetConnectedChatIds:
    async def test_unions_groups_and_dms(self, db: AsyncSession):
        carrier = await _make_carrier(db, "8880001")
        await _connect_group(db, carrier, "-100group")
        await _connect_dm(db, carrier, "555dm")

        assert await get_connected_chat_ids(db, carrier.id) == {"-100group", "555dm"}

    async def test_inactive_rows_are_not_connected(self, db: AsyncSession):
        """A disconnected group is not a destination — the case create-time
        validation alone could never catch, since the rule was legitimate on
        the day it was written."""
        carrier = await _make_carrier(db, "8880002")
        await _connect_group(db, carrier, "-100gone", is_active=False)
        await _connect_dm(db, carrier, "555gone", is_active=False)

        assert await get_connected_chat_ids(db, carrier.id) == set()

    async def test_another_carriers_rows_are_not_connected(self, db: AsyncSession):
        """The bug this service exists for: carrier B's group is reachable by
        the bot but is not a destination for carrier A."""
        carrier_a = await _make_carrier(db, "8880003")
        carrier_b = await _make_carrier(db, "8880004")
        await _connect_group(db, carrier_b, "-100carrier_b")
        await _connect_dm(db, carrier_b, "555carrier_b")

        assert await get_connected_chat_ids(db, carrier_a.id) == set()
        assert await get_connected_chat_ids(db, carrier_b.id) == {
            "-100carrier_b",
            "555carrier_b",
        }

    async def test_a_members_own_linked_chat_is_not_connected(self, db: AsyncSession):
        """``users.telegram_chat_id`` must never make a chat a destination.

        It is self-asserted — ``PATCH /api/v1/users/me`` writes it from the
        request body — so honouring it would let one user re-open the hole
        this service closes, by pointing their own profile at any chat and
        then naming it in a rule. Holding a carrier role does not change
        that; only the carrier connecting the chat does.
        """
        carrier = await _make_carrier(db, "8880005")
        role = CarrierRole(name="member_role_8880005", description="Member")
        await role.save(db)
        member = User(
            email="member8880005@example.com",
            first_name="Member",
            last_name="User",
            role=SystemRoleEnum.manager,
            is_active=True,
            telegram_chat_id="-100somewhere_else",
        )
        await member.save(db)
        await UserCarrierRole(
            user_id=member.id, carrier_id=carrier.id, carrier_role_id=role.id
        ).save(db)

        assert await get_connected_chat_ids(db, carrier.id) == set()

    async def test_no_connections_is_an_empty_set(self, db: AsyncSession):
        carrier = await _make_carrier(db, "8880006")
        assert await get_connected_chat_ids(db, carrier.id) == set()


class TestSplitConnected:
    def test_splits_preserving_input_order_and_spelling(self):
        connected, unconnected = split_connected(
            ["bad_1", "-100ok", "bad_2"], {"-100ok"}
        )

        assert connected == ["-100ok"]
        assert unconnected == ["bad_1", "bad_2"]

    def test_surrounding_whitespace_is_not_a_rejection(self):
        connected, unconnected = split_connected([" -100ok "], {"-100ok"})

        # Echoed back exactly as supplied — normalization is comparison-only.
        assert connected == [" -100ok "]
        assert unconnected == []

    def test_a_numeric_id_matches_its_string_connection(self):
        """A rule row written outside the API can hold the id as a number."""
        connected, unconnected = split_connected([-100123], {"-100123"})

        assert connected == [-100123]
        assert unconnected == []


class TestPartitionChatIds:
    async def test_splits_against_the_carriers_connections(self, db: AsyncSession):
        carrier = await _make_carrier(db, "8880007")
        await _connect_group(db, carrier, "-100ok")

        assert await partition_chat_ids(db, carrier.id, ["-100ok", "bad"]) == (
            ["-100ok"],
            ["bad"],
        )

    async def test_empty_input_short_circuits(self, db: AsyncSession):
        carrier = await _make_carrier(db, "8880008")
        assert await partition_chat_ids(db, carrier.id, []) == ([], [])


class TestDropUnconnectedChatIds:
    async def test_drops_unconnected_ids(self, db: AsyncSession):
        carrier = await _make_carrier(db, "8880009")
        await _connect_group(db, carrier, "-100ok")

        result = await drop_unconnected_chat_ids(
            db, carrier.id, ["-100ok", "-100someone_else"]
        )

        assert result == ["-100ok"]

    async def test_fails_closed_without_a_session(self):
        """No session means no way to verify, so nothing is sent."""
        assert await drop_unconnected_chat_ids(None, 1, ["-100ok"]) == []

    async def test_empty_input_needs_no_session(self):
        assert await drop_unconnected_chat_ids(None, 1, []) == []

    def test_a_blank_entry_is_in_neither_list(self):
        """A blank names nothing to connect and never delivered anywhere, so
        reporting it as a lost destination would be a standing false alarm."""
        connected, unconnected = split_connected(["", "   ", "-100ok"], {"-100ok"})

        assert connected == ["-100ok"]
        assert unconnected == []
