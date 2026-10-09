"""Voice identities only reach inboxes their user may take calls on.

``identities_allowed_by_db`` is the heartbeat's one-off check for an identity
minted before identities were recorded; ``drop_non_member_identities`` keeps
a removed member, an identity naming a foreign inbox, or a role without the
phone channel out of the inbound fan-out and the "all operators are busy"
count. ``list_voice_inboxes_for_user`` decides which inboxes get a token.
"""

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.calls.fanout import drop_non_member_identities
from src.services.unifiedchat_service.calls.voice_identities import (
    identities_allowed_by_db,
)
from src.services.unifiedchat_service.inbox_resolver import (
    list_voice_inboxes_for_user,
)


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name=usdot, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


async def _user(
    db: AsyncSession,
    email: str,
    *,
    role: SystemRoleEnum = SystemRoleEnum.user,
    is_active: bool = True,
) -> User:
    user = User(
        email=email,
        first_name="Op",
        last_name="Erator",
        hashed_password="x",
        role=role,
        is_active=is_active,
    )
    await user.save(db)
    return user


async def _join(
    db: AsyncSession, user: User, carrier: Client, role_name: str = "driver_ops"
) -> None:
    role = (
        await db.exec(select(CarrierRole).where(CarrierRole.name == role_name))
    ).one()
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
    ).save(db)


#: ``driver_ops`` takes calls; ``recruiter`` works Telegram only.
_TOGGLES = {
    "channel_role_permissions": {
        "phone": {"driver_ops": True},
        "telegram": {"recruiter": True},
    }
}


async def _inbox(db: AsyncSession, carrier_id: int | None) -> UcInbox:
    inbox = UcInbox(
        name="Inbox",
        type=UcInboxType.primary if carrier_id is None else UcInboxType.custom,
        carrier_id=carrier_id,
        additional_attributes=_TOGGLES if carrier_id is not None else {},
    )
    await inbox.save(db)
    return inbox


@pytest_asyncio.fixture
async def world(db: AsyncSession):
    carrier_a = await _carrier(db, "5510001")
    carrier_b = await _carrier(db, "5510002")
    inbox_a = await _inbox(db, carrier_a.id)
    inbox_b = await _inbox(db, carrier_b.id)
    primary = await _inbox(db, None)
    member = await _user(db, "member@a.example")
    await _join(db, member, carrier_a)
    return inbox_a, inbox_b, primary, member


class TestHeartbeatFallbackCheck:
    async def test_own_carriers_inbox_is_allowed(self, db: AsyncSession, world):
        inbox_a, _, _, member = world
        assert await identities_allowed_by_db(
            db, member.id, [f"operator-{member.id}-{inbox_a.id}-aa"]
        )

    async def test_another_carriers_inbox_is_refused(self, db: AsyncSession, world):
        inbox_a, inbox_b, _, member = world
        assert not await identities_allowed_by_db(
            db,
            member.id,
            [
                f"operator-{member.id}-{inbox_a.id}-aa",
                f"operator-{member.id}-{inbox_b.id}-bb",
            ],
        )

    async def test_the_primary_is_refused_to_a_carrier_user(
        self, db: AsyncSession, world
    ):
        _, _, primary, member = world
        assert not await identities_allowed_by_db(
            db, member.id, [f"operator-{member.id}-{primary.id}-aa"]
        )

    async def test_a_deactivated_user_is_refused(self, db: AsyncSession, world):
        inbox_a, _, _, member = world
        member.is_active = False
        await member.save(db)
        assert not await identities_allowed_by_db(
            db, member.id, [f"operator-{member.id}-{inbox_a.id}-aa"]
        )


class TestFanoutMembership:
    async def test_only_members_of_the_inboxs_carrier_ring(
        self, db: AsyncSession, world
    ):
        inbox_a, inbox_b, primary, member = world
        removed = await _user(db, "removed@a.example")  # holds no role any more
        inactive = await _user(db, "inactive@a.example", is_active=False)
        await _join(db, inactive, await Client.find(db, inbox_a.carrier_id))
        admin = await _user(db, "staff@example.com", role=SystemRoleEnum.admin)

        online = [
            f"operator-{member.id}-{inbox_a.id}-aa",  # member, own inbox
            f"operator-{member.id}-{inbox_b.id}-bb",  # member, foreign inbox
            f"operator-{removed.id}-{inbox_a.id}-cc",  # removed from carrier
            f"operator-{inactive.id}-{inbox_a.id}-dd",  # deactivated
            f"operator-{admin.id}-{primary.id}-ee",  # platform staff, primary
            f"operator-{member.id}-{primary.id}-ff",  # carrier user, primary
        ]

        kept = await drop_non_member_identities(db, online)

        assert kept == [
            f"operator-{member.id}-{inbox_a.id}-aa",
            f"operator-{admin.id}-{primary.id}-ee",
        ]


class TestPhoneChannel:
    async def test_a_role_without_phone_gets_no_token_and_does_not_ring(
        self, db: AsyncSession, world
    ):
        inbox_a, _, _, member = world
        carrier_a = await Client.find(db, inbox_a.carrier_id)
        recruiter = await _user(db, "recruiter@a.example")
        await _join(db, recruiter, carrier_a, "recruiter")
        identity = f"operator-{recruiter.id}-{inbox_a.id}-aa"

        assert await list_voice_inboxes_for_user(db, recruiter) == []
        assert not await identities_allowed_by_db(db, recruiter.id, [identity])
        assert await drop_non_member_identities(db, [identity]) == []
        # The phone-toggled role on the same inbox still gets both.
        assert [i.id for i in await list_voice_inboxes_for_user(db, member)] == [
            inbox_a.id
        ]
        kept = await drop_non_member_identities(
            db, [identity, f"operator-{member.id}-{inbox_a.id}-bb"]
        )
        assert kept == [f"operator-{member.id}-{inbox_a.id}-bb"]

    async def test_a_carrier_owner_takes_calls_without_a_toggle(
        self, db: AsyncSession, world
    ):
        inbox_a, _, _, _ = world
        carrier_a = await Client.find(db, inbox_a.carrier_id)
        owner = await _user(db, "owner@a.example")
        await _join(db, owner, carrier_a, "carrier_owner")
        identity = f"operator-{owner.id}-{inbox_a.id}-aa"

        assert [i.id for i in await list_voice_inboxes_for_user(db, owner)] == [
            inbox_a.id
        ]
        assert await drop_non_member_identities(db, [identity]) == [identity]
