"""Readiness endpoints: permission gates, tenancy, and the list filters.

The answer these serve is quoted straight back to users and composed into agent
replies, so the gates matter as much as the rules behind them.
"""

from datetime import UTC, date, datetime

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Readiness Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _join_as_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    """Make *user* the carrier owner, which holds every carrier permission."""
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _join_as(
    db: AsyncSession, user: User, carrier: Client, *, role: str, actor: User
) -> None:
    """Add *user* to *carrier* under a specific role.

    A denial test needs this rather than plain non-membership: a 403 raised
    because the user is not in the carrier at all would keep passing after the
    permission gate was deleted, which is the one thing it exists to catch.
    """
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )


async def _make_candidate(db: AsyncSession, carrier_id: int, **overrides) -> Driver:
    fields = {
        "client_id": carrier_id,
        "first_name": "Ready",
        "last_name": "Candidate",
        "lifecycle_stage": LifecycleStage.lead,
    }
    fields.update(overrides)
    candidate = Driver(**fields)
    await candidate.save(db)
    return candidate


async def _make_application(db: AsyncSession, driver_id: int, **overrides):
    fields = {
        "driver_id": driver_id,
        "ssn_encrypted": "enc:x",
        "fcra_consent": True,
        "psp_consent": True,
        "drug_alcohol_consent": True,
        "clearinghouse_consent": True,
    }
    fields.update(overrides)
    app = DriverApplication(**fields)
    await app.save(db)
    return app


async def _make_cdl(db: AsyncSession, carrier_id: int, candidate_id: int):
    doc = EntityDocument(
        client_id=carrier_id,
        # Filed under ``candidate``, which is what the product actually writes;
        # readiness has to match it there as well as under ``driver``.
        entity_type=EntityType.candidate,
        entity_id=candidate_id,
        document_type="CDL Front",
        status=DocumentStatus.valid,
    )
    await doc.save(db)
    return doc


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestPermissions:
    @pytest.mark.asyncio
    async def test_owner_can_read_one_candidates_readiness(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="RD100001")
        await _join_as_owner(db, admin_user, carrier)
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/readiness",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["driver_id"] == candidate.id
        assert body["is_blocked"] is True
        assert {r["code"] for r in body["blocked_reasons"]}
        # The contract: every reason names an owner and what to do.
        for reason in body["blocked_reasons"]:
            assert reason["owner"]
            assert reason["next_action"]

    @pytest.mark.asyncio
    async def test_a_role_without_hiring_view_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """403, and from the permission rather than from missing membership.

        ``fleet_manager`` is a member of the carrier and holds 36 permissions —
        just not ``hiring.view``. Running this as a non-member would pass for
        the wrong reason and keep passing if the gate were deleted.
        """
        carrier = await _make_carrier(db, usdot="RD100002")
        await _join_as_owner(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="fleet_manager", actor=admin_user)
        candidate = await _make_candidate(db, carrier.id)

        detail = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/readiness",
            headers=_auth(test_token),
        )
        listing = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness",
            headers=_auth(test_token),
        )

        assert detail.status_code == 403
        assert listing.status_code == 403

    @pytest.mark.asyncio
    async def test_unauthenticated_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="RD100003")
        await _join_as_owner(db, admin_user, carrier)

        resp = await client.get(f"/api/v1/carriers/{carrier.id}/candidates/readiness")

        assert resp.status_code == 401


class TestTenancy:
    @pytest.mark.asyncio
    async def test_a_candidate_of_another_carrier_is_not_found(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, usdot="RD100004")
        theirs = await _make_carrier(db, usdot="RD100005")
        await _join_as_owner(db, admin_user, mine)
        await _join_as_owner(db, admin_user, theirs)
        outsider = await _make_candidate(db, theirs.id, first_name="Other")

        resp = await client.get(
            f"/api/v1/carriers/{mine.id}/candidates/{outsider.id}/readiness",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_the_listing_covers_only_the_addressed_carrier(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, usdot="RD100006")
        theirs = await _make_carrier(db, usdot="RD100007")
        await _join_as_owner(db, admin_user, mine)
        await _join_as_owner(db, admin_user, theirs)
        ours = await _make_candidate(db, mine.id, first_name="Ours")
        await _make_candidate(db, theirs.id, first_name="Theirs")

        resp = await client.get(
            f"/api/v1/carriers/{mine.id}/candidates/readiness",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        assert [row["driver_id"] for row in resp.json()] == [ours.id]


class TestListing:
    @pytest.mark.asyncio
    async def test_the_literal_path_is_not_swallowed_by_the_id_route(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``/readiness`` must not arrive as ``candidate_id="readiness"``.

        It only stays a list route because it is registered before the
        parameterised one; moving it below would turn this into a 422.
        """
        carrier = await _make_carrier(db, usdot="RD100008")
        await _join_as_owner(db, admin_user, carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    @pytest.mark.asyncio
    async def test_ready_candidates_are_excluded_unless_asked_for(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="RD100009")
        await _join_as_owner(db, admin_user, carrier)
        blocked = await _make_candidate(db, carrier.id, first_name="Blocked")
        await _make_application(db, blocked.id)

        ready = await _make_candidate(
            db,
            carrier.id,
            first_name="Clear",
            license_number="D1",
            license_state="IL",
            date_of_birth=date(1990, 1, 1),
        )
        await _make_application(db, ready.id)
        await _make_cdl(db, carrier.id, ready.id)

        default = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness",
            headers=_auth(admin_token),
        )
        everyone = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness?include_ready=true",
            headers=_auth(admin_token),
        )

        assert [r["driver_id"] for r in default.json()] == [blocked.id]
        assert {r["driver_id"] for r in everyone.json()} == {blocked.id, ready.id}

    @pytest.mark.asyncio
    async def test_the_owner_filter_narrows_reasons_and_the_flag_follows(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Filtering by owner must not leave ``is_blocked`` answering the
        unfiltered question — a caller asking for its own work would read
        somebody else's blocker as its own.
        """
        carrier = await _make_carrier(db, usdot="RD100010")
        await _join_as_owner(db, admin_user, carrier)
        candidate = await _make_candidate(db, carrier.id)
        # No consents: a driver-owned reason, alongside the carrier-owned
        # missing licence and date of birth.
        await _make_application(db, candidate.id, fcra_consent=False, psp_consent=False)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness?owner=driver",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        rows = resp.json()
        assert len(rows) == 1
        assert {r["owner"] for r in rows[0]["blocked_reasons"]} == {"driver"}
        assert rows[0]["is_blocked"] is True
        # Everything derived from the reasons answers the filtered question
        # too — otherwise the caller reads somebody else's next action.
        assert rows[0]["next_action"] == rows[0]["blocked_reasons"][0]["next_action"]
        assert "carrier" not in rows[0]["summary"]

    @pytest.mark.asyncio
    async def test_an_unknown_owner_is_refused_rather_than_answered_empty(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A near-miss must not read as "nobody is blocked".

        As a bare string this returned [], which a caller — a model most of
        all — reports as the carrier being clear.
        """
        carrier = await _make_carrier(db, usdot="RD100012")
        await _join_as_owner(db, admin_user, carrier)
        candidate = await _make_candidate(db, carrier.id)
        await _make_application(db, candidate.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness?owner=carriers",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_the_listing_is_ordered_predictably(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A truncated page has to be a prefix of something, not a random slice."""
        carrier = await _make_carrier(db, usdot="RD100013")
        await _join_as_owner(db, admin_user, carrier)
        made = {}
        for last in ("Young", "Adams", "Mercer"):
            candidate = await _make_candidate(
                db, carrier.id, first_name="C", last_name=last
            )
            made[last] = candidate.id

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness",
            headers=_auth(admin_token),
        )

        # Asserted on ids rather than on the summary text, which is prose and
        # free to change without this behaviour changing.
        assert [row["driver_id"] for row in resp.json()] == [
            made["Adams"],
            made["Mercer"],
            made["Young"],
        ]

    @pytest.mark.asyncio
    async def test_archived_and_hired_people_are_out_of_scope(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """ "Who is blocked?" means the hiring pipeline.

        An archived candidate is a decision already made, and a hired driver
        has no pipeline left to be blocked in — listing either sends someone to
        work that does not exist.
        """
        carrier = await _make_carrier(db, usdot="RD100014")
        await _join_as_owner(db, admin_user, carrier)
        live = await _make_candidate(db, carrier.id, first_name="Live")
        archived = await _make_candidate(db, carrier.id, first_name="Archived")
        archived.archived_at = datetime.now(UTC)
        await archived.save(db)
        hired = await _make_candidate(
            db, carrier.id, first_name="Hired", lifecycle_stage=LifecycleStage.active
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness",
            headers=_auth(admin_token),
        )

        returned = {row["driver_id"] for row in resp.json()}
        assert live.id in returned
        assert archived.id not in returned
        assert hired.id not in returned

    @pytest.mark.asyncio
    async def test_an_owner_with_no_reasons_drops_the_candidate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="RD100011")
        await _join_as_owner(db, admin_user, carrier)
        candidate = await _make_candidate(db, carrier.id)
        await _make_application(db, candidate.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness?owner=provider",
            headers=_auth(admin_token),
        )

        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_the_scan_can_be_paged_past_its_own_ceiling(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``limit`` bounds candidates examined, so without ``offset`` the ones
        past it are unreachable by any request — and the answer says nothing
        about having stopped short, so a caller reads it as complete."""
        carrier = await _make_carrier(db, usdot="RD100015")
        await _join_as_owner(db, admin_user, carrier)
        made = {}
        for last in ("Adams", "Mercer", "Young"):
            candidate = await _make_candidate(
                db, carrier.id, first_name="C", last_name=last
            )
            made[last] = candidate.id

        first = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness?limit=2",
            headers=_auth(admin_token),
        )
        rest = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness?limit=2&offset=2",
            headers=_auth(admin_token),
        )

        assert [row["driver_id"] for row in first.json()] == [
            made["Adams"],
            made["Mercer"],
        ]
        assert [row["driver_id"] for row in rest.json()] == [made["Young"]], (
            "the tail of the carrier has to be reachable, in the same order"
        )

    @pytest.mark.asyncio
    async def test_a_negative_offset_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="RD100016")
        await _join_as_owner(db, admin_user, carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/readiness?offset=-1",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422
