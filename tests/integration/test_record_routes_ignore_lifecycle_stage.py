"""A record route resolves its id whatever lifecycle stage the row is in.

Candidates and drivers are one ``drivers`` table reached through two route
families, and each family's dependency names only the id its own path carries
(``src/api/deps.py``). That split is of parameter names alone: neither
dependency reads ``lifecycle_stage``, so the hiring routes still reach someone
who has already been hired, and the driver routes still reach a lead.

It is the premise the rest of ENG-848's fix rests on. One dependency used to
take both names, so FastAPI published the other as a query parameter on every
route in both families and the generated agent tool manifest offered the model
two ids for one record. Looking at a hired driver it chose ``driver_id``, which
fills no ``{candidate_id}`` placeholder, and the consent, application and MVR
calls made for those drivers failed before any request was sent.

Narrowing either dependency to its own stages would close the same journeys
again — this time with a 404 that reads as a bad id rather than as a rule
somebody added — so the rule is pinned here rather than left to the comment in
``deps.py`` that records it.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.hiring_service import PIPELINE_STAGES
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

#: Everyone out the other side of hiring — hired, gone quiet, or gone. Derived
#: from the stages the hiring module itself calls the pipeline, so a stage added
#: later lands in one group or the other instead of going unexamined.
PAST_PIPELINE_STAGES = tuple(s for s in LifecycleStage if s not in PIPELINE_STAGES)


async def _carrier(db: AsyncSession, *, usdot: str, user: User | None = None) -> Client:
    """A carrier, with ``user`` a member of it when one is given."""
    carrier = Client(
        name=f"Stage Test {usdot}",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    if user is not None:
        await UserClientMembership(
            user_id=user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _person(db: AsyncSession, carrier: Client, stage: LifecycleStage) -> Driver:
    person = Driver(
        client_id=carrier.id,
        first_name="Stage",
        last_name=stage.value.title(),
        lifecycle_stage=stage,
    )
    await person.save(db)
    return person


class TestARecordRouteResolvesEitherSideOfHiring:
    """Both families, both directions, and the 404 each one speaks."""

    def test_both_stage_groups_are_populated(self):
        """The two sweeps below are parametrised over these groups, and an
        empty one collects no cases at all — which reads exactly like a pass."""
        assert PIPELINE_STAGES, "no stage counts as still hiring"
        assert PAST_PIPELINE_STAGES, "no stage counts as past hiring"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stage", PAST_PIPELINE_STAGES, ids=lambda s: s.value)
    async def test_a_candidate_route_resolves_someone_past_the_pipeline(
        self,
        stage: LifecycleStage,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The cheapest door onto ``CandidateDep``, which every route in the
        family — the hiring ones ENG-848 was reported on included — resolves
        its record through before it does anything else."""
        carrier = await _carrier(db, usdot=f"LS1-{stage.value}"[:20], user=admin_user)
        person = await _person(db, carrier, stage)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{person.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["id"] == person.id

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stage", PIPELINE_STAGES, ids=lambda s: s.value)
    async def test_a_driver_route_resolves_someone_still_in_the_pipeline(
        self,
        stage: LifecycleStage,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The same rule the other way round, so neither dependency can be
        narrowed on the quiet argument that the other one covers it."""
        carrier = await _carrier(db, usdot=f"LS2-{stage.value}"[:20], user=admin_user)
        person = await _person(db, carrier, stage)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{person.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["id"] == person.id

    @pytest.mark.asyncio
    async def test_send_consents_reaches_someone_already_hired(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The journey the ticket was raised about, end to end.

        The sweeps above pin the dependency; this pins that a hiring route
        built on it still acts on a hired driver rather than 404ing. The send
        itself is stubbed — what is under test is which record the handler
        arrives at, not what it then emails.
        """
        from src.api.v1.endpoints import candidates as candidates_endpoint

        carrier = await _carrier(db, usdot="LS5-hired", user=admin_user)
        hired = await _person(db, carrier, LifecycleStage.active)
        hired.email = "hired@example.com"
        await hired.save(db)

        sent_to: list[int] = []

        async def fake_send_consent_link(db_arg, *, candidate, **kwargs):
            sent_to.append(candidate.id)
            return {"channels": [], "warnings": []}

        # Default raising=True on purpose: if the service function is renamed,
        # this should fail at the patch rather than somewhere downstream.
        monkeypatch.setattr(
            candidates_endpoint.hiring_service,
            "send_consent_link",
            fake_send_consent_link,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{hired.id}/send-consents",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"send_email": True},
        )

        assert resp.status_code == 200, resp.text
        assert sent_to == [hired.id]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("family", ["candidates", "drivers"])
    async def test_neither_route_reaches_another_carriers_record(
        self,
        family: str,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The other direction. Without this, both sweeps above would still pass
        over a dependency that had stopped scoping to the carrier at all."""
        mine = await _carrier(db, usdot=f"LS3-{family}"[:20], user=admin_user)
        theirs = await _carrier(db, usdot=f"LS4-{family}"[:20])
        outsider = await _person(db, theirs, LifecycleStage.active)

        resp = await client.get(
            f"/api/v1/carriers/{mine.id}/{family}/{outsider.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404, resp.text
        # Each family says which record it could not find. Sharing one lookup
        # is what makes it easy to end up sharing the first caller's wording.
        assert (
            resp.json()["detail"]
            == {
                "candidates": "Candidate not found",
                "drivers": "Driver not found",
            }[family]
        )
