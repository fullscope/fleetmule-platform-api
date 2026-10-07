"""Integration tests for pre-qualification questions and new-lead notices.

Covers:
- GET seeds editable examples and leaves the feature off
- The audience defaults to everyone; an empty or unknown settings change is a 422
- RBAC: recruiter can manage, driver_ops gets 403
- The five-question ceiling and the prompt's column width
- Tenant isolation: one carrier cannot edit another's questions
- A lead started from the universal link is announced to the hiring team,
  and a notice that fails does not fail the lead
"""

from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.lead_prequal_question import (
    MAX_PREQUAL_PROMPT_CHARS,
    MAX_PREQUAL_QUESTIONS,
)
from fleetmule_core.models.notification import (
    NotificationType,
    UserNotification,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from fleetmule_core.services import notification_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str, token: str | None = None):
    carrier = Client(
        name="Prequal Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    if token:
        carrier.public_application_enabled = True
        carrier.public_application_token = token
    await carrier.save(db)
    return carrier


async def _member(
    db: AsyncSession, carrier: Client, role: str, *, email: str, actor: User
) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(db, user, carrier.id, role, actor)
    return user


def _auth(user: User) -> dict[str, str]:
    from datetime import timedelta

    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )
    return {"Authorization": f"Bearer {token}"}


def _url(carrier_id: int, suffix: str = "") -> str:
    return f"/api/v1/carriers/{carrier_id}/lead-prequal{suffix}"


# ---------------------------------------------------------------------------
# The editor
# ---------------------------------------------------------------------------


class TestLeadPrequalEditor:
    async def test_first_read_seeds_examples_and_leaves_the_feature_off(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ100001")
        recruiter = await _member(
            db, carrier, "recruiter", email="pq-r1@example.com", actor=super_admin_user
        )

        resp = await client.get(_url(carrier.id), headers=_auth(recruiter))

        assert resp.status_code == 200
        data = resp.json()
        assert data["enabled"] is False
        assert data["max_questions"] == MAX_PREQUAL_QUESTIONS
        assert data["max_prompt_chars"] == MAX_PREQUAL_PROMPT_CHARS
        assert len(data["questions"]) >= 1
        assert all(q["expected_answer"] is True for q in data["questions"])

    async def test_driver_ops_cannot_touch_the_questions(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ100002")
        ops = await _member(
            db,
            carrier,
            "driver_ops",
            email="pq-ops@example.com",
            actor=super_admin_user,
        )

        assert (
            await client.get(_url(carrier.id), headers=_auth(ops))
        ).status_code == 403
        resp = await client.post(
            _url(carrier.id), json={"prompt": "Q?"}, headers=_auth(ops)
        )
        assert resp.status_code == 403

    async def test_switch_create_edit_delete(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ100003")
        recruiter = await _member(
            db, carrier, "recruiter", email="pq-r3@example.com", actor=super_admin_user
        )
        headers = _auth(recruiter)

        resp = await client.patch(
            _url(carrier.id), json={"enabled": True}, headers=headers
        )
        assert resp.status_code == 200
        assert resp.json()["enabled"] is True

        resp = await client.post(
            _url(carrier.id),
            json={"prompt": "  Any DUI in 5 years?  ", "expected_answer": False},
            headers=headers,
        )
        assert resp.status_code == 201
        created = resp.json()
        assert created["prompt"] == "Any DUI in 5 years?"
        assert created["expected_answer"] is False

        resp = await client.patch(
            _url(carrier.id, f"/{created['id']}"),
            json={"expected_answer": True, "active": False},
            headers=headers,
        )
        assert resp.status_code == 200
        assert resp.json()["expected_answer"] is True
        assert resp.json()["active"] is False

        resp = await client.delete(
            _url(carrier.id, f"/{created['id']}"), headers=headers
        )
        assert resp.status_code == 204
        # Written before the editor was ever opened, so the carrier's set was
        # this one question: deleting it leaves the set empty, not re-seeded.
        remaining = (await client.get(_url(carrier.id), headers=headers)).json()
        assert remaining["questions"] == []

    async def test_audience_is_everyone_until_narrowed(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ100008")
        recruiter = await _member(
            db, carrier, "recruiter", email="pq-r8@example.com", actor=super_admin_user
        )
        headers = _auth(recruiter)

        assert (await client.get(_url(carrier.id), headers=headers)).json()[
            "audience"
        ] == "everyone"

        resp = await client.patch(
            _url(carrier.id), json={"audience": "ad_links"}, headers=headers
        )

        assert resp.status_code == 200
        # Changing who is asked leaves the switch where it was.
        assert resp.json()["audience"] == "ad_links"
        assert resp.json()["enabled"] is False

    @pytest.mark.parametrize(
        "body", [{}, {"audience": "friends_only"}, {"enabled": None}]
    )
    async def test_a_settings_patch_that_saves_nothing_is_a_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        body: dict,
    ):
        carrier = await _make_carrier(db, usdot="PQ100009")
        recruiter = await _member(
            db, carrier, "recruiter", email="pq-r9@example.com", actor=super_admin_user
        )

        resp = await client.patch(_url(carrier.id), json=body, headers=_auth(recruiter))

        assert resp.status_code == 422

    async def test_sixth_question_is_refused(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ100004")
        recruiter = await _member(
            db, carrier, "recruiter", email="pq-r4@example.com", actor=super_admin_user
        )
        headers = _auth(recruiter)
        existing = len(
            (await client.get(_url(carrier.id), headers=headers)).json()["questions"]
        )
        for i in range(MAX_PREQUAL_QUESTIONS - existing):
            resp = await client.post(
                _url(carrier.id), json={"prompt": f"Q{i}?"}, headers=headers
            )
            assert resp.status_code == 201

        resp = await client.post(
            _url(carrier.id), json={"prompt": "One more?"}, headers=headers
        )

        assert resp.status_code == 409

    async def test_prompt_over_the_column_width_is_a_422(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ100005")
        recruiter = await _member(
            db, carrier, "recruiter", email="pq-r5@example.com", actor=super_admin_user
        )

        resp = await client.post(
            _url(carrier.id),
            json={"prompt": "x" * (MAX_PREQUAL_PROMPT_CHARS + 1)},
            headers=_auth(recruiter),
        )

        assert resp.status_code == 422

    async def test_another_carriers_question_is_a_404(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        mine = await _make_carrier(db, usdot="PQ100006")
        theirs = await _make_carrier(db, usdot="PQ100007")
        me = await _member(
            db, mine, "recruiter", email="pq-r6@example.com", actor=super_admin_user
        )
        them = await _member(
            db, theirs, "recruiter", email="pq-r7@example.com", actor=super_admin_user
        )
        their_q = (await client.get(_url(theirs.id), headers=_auth(them))).json()[
            "questions"
        ][0]

        resp = await client.patch(
            _url(mine.id, f"/{their_q['id']}"),
            json={"active": False},
            headers=_auth(me),
        )
        assert resp.status_code == 404
        resp = await client.delete(
            _url(mine.id, f"/{their_q['id']}"), headers=_auth(me)
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# New-lead notice from the universal link
# ---------------------------------------------------------------------------


_BODY = {"first_name": "Jane", "last_name": "Doe", "email": "jane.lead@example.com"}


class TestUniversalStartAnnouncesTheLead:
    async def test_recruiter_is_told_and_fleet_manager_is_not(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ200001", token="pq-start-1")
        recruiter = await _member(
            db, carrier, "recruiter", email="pq-s1@example.com", actor=super_admin_user
        )
        fleet = await _member(
            db,
            carrier,
            "fleet_manager",
            email="pq-s2@example.com",
            actor=super_admin_user,
        )

        resp = await client.post("/api/v1/public/apply/start/pq-start-1", json=_BODY)

        assert resp.status_code == 201
        lead = (
            await db.exec(select(Driver).where(Driver.client_id == carrier.id))
        ).one()
        rows = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.type == NotificationType.candidate_lead_created,
                    UserNotification.client_id == carrier.id,
                )
            )
        ).all()
        assert {r.user_id for r in rows} == {recruiter.id}
        assert fleet.id not in {r.user_id for r in rows}
        (row,) = rows
        assert row.entity_id == lead.id
        assert row.message == "Jane Doe started an application."

    async def test_a_failed_notice_still_creates_the_lead(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ200002", token="pq-start-2")
        await _member(
            db, carrier, "recruiter", email="pq-s3@example.com", actor=super_admin_user
        )

        async def boom(**kwargs):
            raise RuntimeError("notification store unavailable")

        with patch.object(notification_service, "notify_lead_created", boom):
            resp = await client.post(
                "/api/v1/public/apply/start/pq-start-2", json=_BODY
            )

        assert resp.status_code == 201
        assert resp.json()["application_token"]
        leads = (
            await db.exec(select(Driver).where(Driver.client_id == carrier.id))
        ).all()
        assert len(leads) == 1

    async def test_a_notice_failing_after_it_wrote_rolls_back_only_itself(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _make_carrier(db, usdot="PQ200003", token="pq-start-3")
        recruiter = await _member(
            db, carrier, "recruiter", email="pq-s4@example.com", actor=super_admin_user
        )

        async def fails_after_writing(**kwargs):
            # The real notice runs up to the fan-out; this one writes and
            # flushes a recipient row, then fails, so the savepoint has
            # something to roll back.
            db_ = kwargs["db"]
            db_.add(
                UserNotification(
                    user_id=recruiter.id,
                    client_id=kwargs["client_id"],
                    type=NotificationType.candidate_lead_created,
                    title="half-written",
                    message="half-written",
                )
            )
            await db_.flush()
            raise RuntimeError("notification store unavailable")

        with patch.object(
            notification_service, "notify_client_users_rbac", fails_after_writing
        ):
            resp = await client.post(
                "/api/v1/public/apply/start/pq-start-3", json=_BODY
            )

        assert resp.status_code == 201
        assert resp.json()["application_token"]
        leads = (
            await db.exec(select(Driver).where(Driver.client_id == carrier.id))
        ).all()
        assert len(leads) == 1
        notices = (
            await db.exec(
                select(UserNotification).where(UserNotification.client_id == carrier.id)
            )
        ).all()
        assert notices == []
