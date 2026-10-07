"""Integration tests for the carrier's extra application questions.

Covers:
- GET seeds a starter set on first read, and does NOT switch the feature on
- RBAC: recruiter can manage, viewer/driver_ops get 403
- The ten-question ceiling, and option validation
- Tenant isolation: one carrier cannot read or edit another's questions
- Candidate detail carries a driver's answers and their referral attribution
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_application_question import (
    HEARD_ABOUT_US_KEY,
    MAX_OPTION_CHARS,
    MAX_OPTIONS_PER_QUESTION,
    MAX_QUESTIONS_PER_CARRIER,
    DriverQuestionAnswer,
)
from fleetmule_core.models.driver import Driver, DriverStatus, HiringSource
from fleetmule_core.models.driver_profile import DriverAccount
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import application_question_service as questions_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Test Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _make_user(db: AsyncSession, *, email: str) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    from datetime import timedelta

    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )


async def _give_carrier_role(
    db: AsyncSession, user: User, carrier: Client, role_name: str, actor: User
) -> None:
    """Membership + one named carrier role.

    ``actor`` has to be a super admin: ``assign_carrier_role`` checks
    ``members.assign_role`` on the actor, and a user cannot grant themselves a
    role they do not yet have.
    """
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await assign_carrier_role(db, user, carrier.id, role_name, actor)


async def _give_owner_access(db: AsyncSession, user: User, carrier: Client) -> None:
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


def _url(carrier_id: int, suffix: str = "") -> str:
    return f"/api/v1/carriers/{carrier_id}/application-questions{suffix}"


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class TestGetApplicationQuestions:
    @pytest.mark.asyncio
    async def test_first_read_seeds_defaults_but_leaves_the_feature_off(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Seeding gives a recruiter something to edit, not a live step.

        Growing a carrier's application by a step is a deliberate act; opening
        the settings tab is not.
        """
        carrier = await _make_carrier(db, usdot="AQ100001")
        await _give_owner_access(db, admin_user, carrier)

        resp = await client.get(
            _url(carrier.id), headers={"Authorization": f"Bearer {admin_token}"}
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["enabled"] is False
        assert len(data["questions"]) >= 1
        assert data["max_questions"] == MAX_QUESTIONS_PER_CARRIER
        assert data["questions"][0]["system_key"] == HEARD_ABOUT_US_KEY

    @pytest.mark.asyncio
    async def test_recruiter_can_manage_questions(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        """Recruiter holds the key explicitly — owning what candidates are
        asked is recruiting's job, not an administrative one."""
        carrier = await _make_carrier(db, usdot="AQ100002")
        recruiter = await _make_user(db, email="recruiter-aq@example.com")
        await _give_carrier_role(
            db, recruiter, carrier, "recruiter", actor=super_admin_user
        )

        resp = await client.get(
            _url(carrier.id),
            headers={"Authorization": f"Bearer {_token_for(recruiter)}"},
        )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role_name", ["viewer", "driver_ops", "fleet_manager"])
    async def test_roles_without_the_key_get_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        role_name: str,
    ):
        carrier = await _make_carrier(db, usdot=f"AQ2{role_name[:5]}")
        user = await _make_user(db, email=f"{role_name}-aq@example.com")
        await _give_carrier_role(db, user, carrier, role_name, actor=super_admin_user)

        resp = await client.get(
            _url(carrier.id), headers={"Authorization": f"Bearer {_token_for(user)}"}
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_another_carriers_questions_are_not_reachable(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        mine = await _make_carrier(db, usdot="AQ100003")
        theirs = await _make_carrier(db, usdot="AQ100004")
        recruiter = await _make_user(db, email="tenant-aq@example.com")
        await _give_carrier_role(
            db, recruiter, mine, "recruiter", actor=super_admin_user
        )

        resp = await client.get(
            _url(theirs.id),
            headers={"Authorization": f"Bearer {_token_for(recruiter)}"},
        )

        assert resp.status_code in (403, 404)


# ---------------------------------------------------------------------------
# Editing
# ---------------------------------------------------------------------------


class TestManageApplicationQuestions:
    @pytest.mark.asyncio
    async def test_toggle_switches_the_feature_on(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="AQ100005")
        await _give_owner_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        resp = await client.patch(
            _url(carrier.id), json={"enabled": True}, headers=headers
        )

        assert resp.status_code == 200
        assert resp.json()["enabled"] is True

    @pytest.mark.asyncio
    async def test_create_edit_reorder_delete(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="AQ100006")
        await _give_owner_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        seeded = (await client.get(_url(carrier.id), headers=headers)).json()[
            "questions"
        ]

        created = await client.post(
            _url(carrier.id),
            json={
                "prompt": "Which terminal suits you?",
                "question_type": "single_select",
                "options": ["Dallas", "Phoenix"],
            },
            headers=headers,
        )
        assert created.status_code == 201
        question_id = created.json()["id"]
        assert created.json()["position"] == seeded[-1]["position"] + 1

        edited = await client.patch(
            _url(carrier.id, f"/{question_id}"),
            json={"question_type": "text"},
            headers=headers,
        )
        assert edited.status_code == 200
        # Switching to free text drops options that no longer mean anything.
        assert edited.json()["options"] is None

        reordered = await client.post(
            _url(carrier.id, "/reorder"),
            json={"ordered_ids": [question_id]},
            headers=headers,
        )
        assert reordered.status_code == 200
        assert reordered.json()[0]["id"] == question_id

        deleted = await client.delete(
            _url(carrier.id, f"/{question_id}"), headers=headers
        )
        assert deleted.status_code == 204

        remaining = (await client.get(_url(carrier.id), headers=headers)).json()
        assert question_id not in [q["id"] for q in remaining["questions"]]

    @pytest.mark.asyncio
    async def test_delete_takes_the_answers_with_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A deleted question leaves no answer rows behind.

        Asserted through HTTP rather than against the service, because the
        cascade is what makes the endpoint's docstring true: an answer whose
        question no longer exists cannot be rendered on a candidate profile,
        so it must not survive the delete.
        """
        carrier = await _make_carrier(db, usdot="AQ100013")
        await _give_owner_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        account = DriverAccount(email="answers-aq@example.com", email_verified=True)
        await account.save(db)

        seeded = await questions_service.ensure_seeded(db, carrier.id)
        doomed, survivor = seeded[0], seeded[1]
        await questions_service.record_answers(
            db,
            carrier_id=carrier.id,
            driver_account_id=account.id,
            answers=[
                {"question_id": doomed.id, "selected_options": [doomed.options[0]]},
                {"question_id": survivor.id, "skipped": True},
            ],
        )

        resp = await client.delete(_url(carrier.id, f"/{doomed.id}"), headers=headers)
        assert resp.status_code == 204

        result = await db.exec(
            select(DriverQuestionAnswer).where(
                DriverQuestionAnswer.driver_account_id == account.id
            )
        )
        remaining = result.all()
        assert [a.question_id for a in remaining] == [survivor.id]

    @pytest.mark.asyncio
    async def test_reorder_ignores_another_carriers_question_id(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A foreign id in `ordered_ids` is a no-op, not a cross-tenant write.

        The reorder body is the one place a caller names ids it did not have
        to fetch through a tenant-scoped read, so the guard is worth pinning:
        the other carrier's positions must be untouched afterwards.
        """
        mine = await _make_carrier(db, usdot="AQ100014")
        theirs = await _make_carrier(db, usdot="AQ100015")
        await _give_owner_access(db, admin_user, mine)
        headers = {"Authorization": f"Bearer {admin_token}"}

        my_questions = await questions_service.ensure_seeded(db, mine.id)
        their_questions = await questions_service.ensure_seeded(db, theirs.id)
        their_positions_before = {q.id: q.position for q in their_questions}
        foreign_id = their_questions[-1].id

        resp = await client.post(
            _url(mine.id, "/reorder"),
            json={"ordered_ids": [foreign_id, my_questions[-1].id]},
            headers=headers,
        )

        assert resp.status_code == 200
        returned = resp.json()
        # The foreign id contributed nothing: only this carrier's rows come
        # back, and the one that was named leads.
        assert [q["id"] for q in returned] == [
            my_questions[-1].id,
            *[q.id for q in my_questions[:-1]],
        ]
        assert foreign_id not in [q["id"] for q in returned]

        after = await questions_service.list_questions(db, theirs.id)
        assert {q.id: q.position for q in after} == their_positions_before

    @pytest.mark.asyncio
    async def test_eleventh_question_is_a_409(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="AQ100007")
        await _give_owner_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        # Seed first, then fill to the ceiling.
        existing = (await client.get(_url(carrier.id), headers=headers)).json()[
            "questions"
        ]
        for i in range(MAX_QUESTIONS_PER_CARRIER - len(existing)):
            resp = await client.post(
                _url(carrier.id),
                json={"prompt": f"Question {i}", "question_type": "text"},
                headers=headers,
            )
            assert resp.status_code == 201

        overflow = await client.post(
            _url(carrier.id),
            json={"prompt": "One too many", "question_type": "text"},
            headers=headers,
        )

        assert overflow.status_code == 409

    @pytest.mark.asyncio
    async def test_choice_question_with_one_option_is_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="AQ100008")
        await _give_owner_access(db, admin_user, carrier)

        resp = await client.post(
            _url(carrier.id),
            json={
                "prompt": "Pick one",
                "question_type": "single_select",
                "options": ["Only one"],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("options", "usdot"),
        [
            (["opt"] * (MAX_OPTIONS_PER_QUESTION + 1), "AQ100016"),
            (["x" * (MAX_OPTION_CHARS + 1), "fine"], "AQ100017"),
        ],
        ids=["too_many_options", "over_length_option"],
    )
    async def test_option_list_is_bounded_at_the_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        options: list[str],
        usdot: str,
    ):
        """Both ceilings 422 before the service is reached.

        The service enforces the same two, but a body is parsed before it gets
        there — so an unbounded list is built in memory either way unless the
        schema says how long it may be.
        """
        carrier = await _make_carrier(db, usdot=usdot)
        await _give_owner_access(db, admin_user, carrier)

        resp = await client.post(
            _url(carrier.id),
            json={
                "prompt": "Pick one",
                "question_type": "single_select",
                "options": options,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_editing_another_carriers_question_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Scoped in the WHERE clause, so a guessed id looks like a deleted one."""
        mine = await _make_carrier(db, usdot="AQ100009")
        theirs = await _make_carrier(db, usdot="AQ100010")
        await _give_owner_access(db, admin_user, mine)
        theirs_questions = await questions_service.ensure_seeded(db, theirs.id)

        resp = await client.patch(
            _url(mine.id, f"/{theirs_questions[0].id}"),
            json={"prompt": "Hijacked"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Reading answers back on the candidate
# ---------------------------------------------------------------------------


class TestCandidateAnswersAndReferral:
    @pytest.mark.asyncio
    async def test_candidate_detail_carries_answers_and_referral(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="AQ100011")
        await _give_owner_access(db, admin_user, carrier)

        account = DriverAccount(email="applicant-aq@example.com", email_verified=True)
        await account.save(db)
        referrer = DriverAccount(email="ramirez-aq@example.com", email_verified=True)
        await referrer.save(db)

        seeded = await questions_service.ensure_seeded(db, carrier.id)
        await questions_service.record_answers(
            db,
            carrier_id=carrier.id,
            driver_account_id=account.id,
            answers=[
                {"question_id": seeded[0].id, "selected_options": ["Indeed"]},
                {"question_id": seeded[1].id, "skipped": True},
            ],
        )

        candidate = Driver(
            client_id=carrier.id,
            first_name="Jo",
            last_name="Driver",
            driver_account_id=account.id,
            status=DriverStatus.lead,
            source=HiringSource.referral,
            utm_source="driver_referral",
            referrer_driver_account_id=referrer.id,
        )
        await candidate.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()

        answers = data["question_answers"]
        assert len(answers) == 2
        assert answers[0]["answer"] == "Indeed"
        # A skip is shown, not dropped: "declined to say" is information, and
        # an absent row would read as "we never asked".
        assert answers[1]["skipped"] is True
        assert answers[1]["answer"] is None

        assert data["referral"]["utm_source"] == "driver_referral"
        # Masked, not the address itself: the ``ref`` tag that named this
        # account came off a link, so a recruiter must not be handed a
        # stranger's email by anyone who guesses a uuid.
        assert data["referral"]["referrer_name"] == "ra\u2022\u2022\u2022@example.com"

    @pytest.mark.asyncio
    async def test_referral_is_null_for_an_untagged_candidate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """So the UI hides the block rather than rendering empty rows."""
        carrier = await _make_carrier(db, usdot="AQ100012")
        await _give_owner_access(db, admin_user, carrier)

        candidate = Driver(
            client_id=carrier.id,
            first_name="Pat",
            last_name="Walkin",
            status=DriverStatus.lead,
        )
        await candidate.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["referral"] is None
        assert resp.json()["question_answers"] == []
