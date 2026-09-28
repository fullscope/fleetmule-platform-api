"""Integration tests for PEV inbound employer-reply capture.

Covers ``PevService.handle_inbound_reply`` (correlation → PevResponse + follow-up
Task) and the ``email_reply`` timeline event exposed by the PEV list endpoint.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.pev import (
    PevAttempt,
    PevAttemptMethod,
    PevRequest,
    PevRequestStatus,
    PevResponse,
)
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.pev_reply_address import build_pev_reply_address
from fleetmule_core.services.pev_service import pev_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_usdot_counter = 9000


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


async def _make_carrier(db: AsyncSession, user: User) -> Client:
    carrier = Client(
        name="PEV Reply Carrier",
        usdot_number=_next_usdot(),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_driver(
    db: AsyncSession, client_id: int, *, recruiter_user_id: int | None = None
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Jane",
        last_name="Applicant",
        lifecycle_stage=LifecycleStage.screening,
        recruiter_user_id=recruiter_user_id,
    )
    await driver.save(db)
    app = DriverApplication(
        driver_id=driver.id, first_name="Jane", last_name="Applicant"
    )
    await app.save(db)
    return driver


async def _make_pev(
    db: AsyncSession,
    driver_id: int,
    client_id: int,
    *,
    thread_id: str | None = "thread-abc",
    message_id: str | None = "msg-out-1",
) -> PevRequest:
    pev = PevRequest(
        driver_id=driver_id,
        client_id=client_id,
        employer_name="Old Trucking Co",
        employer_email="hr@oldtrucking.example.com",
        status=PevRequestStatus.sent,
        provider_thread_id=thread_id,
        provider_message_id=message_id,
    )
    await pev.save(db)
    return pev


def molly_reads(
    verdict: str = "confirmed",
    recommend: bool = True,
    summary: str = "Employer confirmed Jane worked there 2020-2023.",
):
    """Stub the single model call that reads a PEV's whole contact history.

    Per-reply verdicts are gone: one summary and one task now cover every
    channel, so there is one call to stub rather than one per message.
    """
    from fleetmule_core.services.pev_contact_analysis import PevContactRead

    return patch(
        "fleetmule_core.services.pev_contact_analysis.analyse_contact_history",
        AsyncMock(
            return_value=PevContactRead(
                summary=summary,
                verdict=verdict,
                recommend_complete=recommend,
                suggested_actions=["Mark this PEV verified"] if recommend else [],
            )
        ),
    )


async def _reply_and_refresh(db, **kwargs):
    """Record an emailed reply, then refresh the PEV — as the webhook does.

    ``record_inbound_reply`` stores the message; the summary and the task are
    the PEV's and are refreshed by the caller (``compliance_inbound`` in
    production), which therefore opts out of core's per-reply task. Tests go
    through both so they exercise the real sequence.
    """
    from src.services.pev_contact_history import refresh_pev_summary

    response = await pev_service.handle_inbound_reply(
        db, per_reply_task=False, **kwargs
    )
    if response is not None:
        await refresh_pev_summary(db, response.pev_request_id)
    return response


class TestHandleInboundReply:
    @pytest.mark.asyncio
    async def test_reply_creates_response_and_task_assigned_to_requester(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id)

        # The requester = the user who triggered a manual send.
        attempt = PevAttempt(
            pev_request_id=pev.id,
            email_sent_to=pev.employer_email,
            method=PevAttemptMethod.manual,
            triggered_by_user_id=admin_user.id,
            sent_at=datetime.now(UTC),
            success=True,
        )
        await attempt.save(db)

        with molly_reads():
            response = await _reply_and_refresh(
                db,
                thread_id="thread-abc",
                in_reply_to=None,
                from_email="hr@oldtrucking.example.com",
                from_name="HR Team",
                subject="Re: Fleetmule PEV Request",
                body_text="Yes, Jane worked here from 2020-2023 as a driver.",
                message_id="msg-reply-1",
            )

        assert response is not None
        assert response.pev_request_id == pev.id
        assert response.from_email == "hr@oldtrucking.example.com"
        # The task is the PEV's, not the reply's — one per verification.
        assert response.task_id is None

        await db.refresh(pev)
        task = await Task.find(db, pev.contact_task_id)
        assert task is not None
        assert task.client_id == carrier.id
        assert task.linked_entity_type == "pev_request"
        assert task.linked_entity_id == pev.id
        assert task.module == "hiring"
        assert task.status == TaskStatus.todo
        assert task.assignee_ids == [admin_user.id]

    @pytest.mark.asyncio
    async def test_reply_matches_via_signed_tag_without_thread(
        self, db: AsyncSession, admin_user: User
    ):
        """Resend-style: no thread id, correlate purely via the signed +pev tag."""
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(
            db, driver.id, carrier.id, thread_id=None, message_id=None
        )

        tagged = build_pev_reply_address("molly@fleetmule.com", pev.id)
        assert tagged is not None and f"+pev-{pev.id}-" in tagged

        response = await pev_service.handle_inbound_reply(
            db,
            per_reply_task=False,
            thread_id=None,
            in_reply_to=None,
            recipients=[tagged],
            from_email="hr@oldtrucking.example.com",
            body_text="Yes, confirmed via reply.",
            message_id="msg-reply-tag-1",
        )

        assert response is not None
        assert response.pev_request_id == pev.id

    @pytest.mark.asyncio
    async def test_reply_forged_tag_not_matched(
        self, db: AsyncSession, admin_user: User
    ):
        """A tag with a bad signature must not correlate (no thread fallback)."""
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(
            db, driver.id, carrier.id, thread_id=None, message_id=None
        )

        forged = f"molly+pev-{pev.id}-deadbeef@fleetmule.com"
        response = await pev_service.handle_inbound_reply(
            db,
            per_reply_task=False,
            thread_id=None,
            in_reply_to=None,
            recipients=[forged],
            from_email="attacker@example.com",
            body_text="forged",
            message_id="msg-reply-forged-1",
        )

        assert response is None

    @pytest.mark.asyncio
    async def test_reply_matches_via_in_reply_to_fallback(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id, thread_id=None)

        response = await pev_service.handle_inbound_reply(
            db,
            per_reply_task=False,
            thread_id="unrelated-thread",
            in_reply_to="msg-out-1",  # matches pev.provider_message_id
            from_email="hr@oldtrucking.example.com",
            body_text="Confirmed.",
            message_id="msg-reply-2",
        )

        assert response is not None
        assert response.pev_request_id == pev.id

    @pytest.mark.asyncio
    async def test_reply_no_match_returns_none(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_pev(db, driver.id, carrier.id)

        response = await pev_service.handle_inbound_reply(
            db,
            per_reply_task=False,
            thread_id="does-not-exist",
            in_reply_to="also-nope",
            from_email="stranger@example.com",
            body_text="Wrong inbox",
            message_id="msg-reply-3",
        )

        assert response is None
        # No task created.
        tasks = (await db.exec(select(Task))).all()
        assert tasks == []

    @pytest.mark.asyncio
    async def test_reply_is_idempotent_on_message_id(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id)

        kwargs = {
            "thread_id": "thread-abc",
            "from_email": "hr@oldtrucking.example.com",
            "body_text": "Duplicate delivery",
            "message_id": "msg-dup-1",
        }
        first = await pev_service.handle_inbound_reply(
            db, per_reply_task=False, **kwargs
        )
        second = await pev_service.handle_inbound_reply(
            db, per_reply_task=False, **kwargs
        )

        assert first is not None and second is not None
        assert first.id == second.id

        responses = (
            await db.exec(
                select(PevResponse).where(PevResponse.pev_request_id == pev.id)
            )
        ).all()
        assert len(responses) == 1
        # And still one task: the PEV's, which a redelivery updates rather than
        # duplicates.
        tasks = (await db.exec(select(Task))).all()
        assert len(tasks) <= 1

    @pytest.mark.asyncio
    async def test_assignee_falls_back_to_candidate_recruiter(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        # No triggered attempt — assignee should come from the driver's recruiter.
        driver = await _make_driver(db, carrier.id, recruiter_user_id=admin_user.id)
        await _make_pev(db, driver.id, carrier.id)

        with molly_reads():
            response = await _reply_and_refresh(
                db,
                thread_id="thread-abc",
                from_email="hr@oldtrucking.example.com",
                body_text="Reply",
                message_id="msg-reply-4",
            )

        assert response is not None
        pev = await PevRequest.find(db, response.pev_request_id)
        task = await Task.find(db, pev.contact_task_id)
        assert task is not None
        assert task.assignee_ids == [admin_user.id]


class TestReplyAiAnalysis:
    @pytest.mark.asyncio
    async def test_confirmed_verdict_stored_and_task_prioritized(
        self, db: AsyncSession, admin_user: User, monkeypatch
    ):
        """A 'confirmed' verdict lands on the PEV and bumps its task to high."""
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id)

        with molly_reads():
            response = await _reply_and_refresh(
                db,
                thread_id="thread-abc",
                from_email="hr@oldtrucking.example.com",
                body_text="Yes, Jane worked here 2020-2023, eligible for rehire.",
                message_id="msg-reply-ai-1",
            )

        assert response is not None
        await db.refresh(pev)
        assert pev.contact_verdict == "confirmed"
        assert pev.contact_recommend_complete is True
        assert "2020-2023" in (pev.contact_summary or "")
        assert "Mark this PEV verified" in pev.contact_suggested_actions

        task = await Task.find(db, pev.contact_task_id)
        assert task is not None
        assert task.priority == TaskPriority.high

    @pytest.mark.asyncio
    async def test_unclear_verdict_leaves_normal_priority(
        self, db: AsyncSession, admin_user: User, monkeypatch
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id)

        with molly_reads(
            verdict="unclear",
            recommend=False,
            summary="Auto-reply: out of office until Monday.",
        ):
            response = await _reply_and_refresh(
                db,
                thread_id="thread-abc",
                from_email="hr@oldtrucking.example.com",
                body_text="Out of office until Monday.",
                message_id="msg-reply-ai-2",
            )

        assert response is not None
        await db.refresh(pev)
        assert pev.contact_verdict == "unclear"
        assert pev.contact_recommend_complete is False
        task = await Task.find(db, pev.contact_task_id)
        assert task is not None
        assert task.priority == TaskPriority.normal

    @pytest.mark.asyncio
    async def test_analysis_unavailable_is_noop(
        self, db: AsyncSession, admin_user: User, monkeypatch
    ):
        """When Molly AI returns None (no key/failure), capture still works.

        The reply is stored either way. The summary is *not* written and its
        digest is left unset, so the next contact event tries again rather than
        this history being written off with no summary.
        """
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id)

        with patch(
            "fleetmule_core.services.pev_contact_analysis.analyse_contact_history",
            AsyncMock(return_value=None),
        ):
            response = await _reply_and_refresh(
                db,
                thread_id="thread-abc",
                from_email="hr@oldtrucking.example.com",
                body_text="Confirmed.",
                message_id="msg-reply-ai-3",
            )

        assert response is not None
        await db.refresh(pev)
        assert pev.contact_summary is None
        assert pev.contact_summary_digest is None


class TestPevReplyTimelineEvent:
    @pytest.mark.asyncio
    async def test_list_endpoint_exposes_email_reply_event(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id)

        with molly_reads():
            response = await _reply_and_refresh(
                db,
                thread_id="thread-abc",
                from_email="hr@oldtrucking.example.com",
                body_text="Jane is eligible for rehire.",
                message_id="msg-reply-5",
            )
        assert response is not None

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        rows = resp.json()
        target = next(r for r in rows if r["id"] == pev.id)

        reply_events = [
            e for e in target["timeline_events"] if e["type"] == "email_reply"
        ]
        assert len(reply_events) == 1
        event = reply_events[0]
        assert "Jane is eligible for rehire." in (event["description"] or "")

        # The verdict and the task hang off the PEV now, not the entry.
        summary = target["verification_summary"]
        assert summary["verdict"] == "confirmed"
        assert summary["task_status"] == "todo"
        assert summary["task_id"] is not None

        assert len(target["responses"]) == 1
        assert target["responses"][0]["from_email"] == "hr@oldtrucking.example.com"


class TestReplyTaskCompletesPev:
    @pytest.mark.asyncio
    async def test_completing_reply_task_email_verifies_pev(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Completing the reply follow-up task marks its PEV completed."""
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id)

        with molly_reads():
            response = await _reply_and_refresh(
                db,
                thread_id="thread-abc",
                from_email="hr@oldtrucking.example.com",
                body_text="Confirmed employment 2020-2023.",
                message_id="msg-reply-complete-1",
            )
        assert response is not None
        await db.refresh(pev)
        assert pev.contact_task_id is not None

        # Recruiter completes the PEV's single follow-up task via the tasks API.
        complete_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{pev.contact_task_id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert complete_resp.status_code == 200

        # The PEV request is now completed (email-verified — no signed form).
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        target = next(r for r in list_resp.json() if r["id"] == pev.id)
        assert target["status"] == "completed"
        assert target["completed_at"] is not None
        assert target["esign_agreement_status"] != "completed"

    @pytest.mark.asyncio
    async def test_complete_via_email_reply_is_idempotent_and_skips_voided(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        pev = await _make_pev(db, driver.id, carrier.id)

        # Void it — completion must not override a deliberate void.
        pev.status = PevRequestStatus.voided
        await pev.save(db)

        result = await pev_service.complete_via_email_reply(
            db, pev_request_id=pev.id, actor_id=admin_user.id
        )
        assert result is not None
        assert result.status == PevRequestStatus.voided
