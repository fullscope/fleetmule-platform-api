"""Integration tests for insurance-agent inbound reply capture.

Covers ``insurance_notification_service.handle_inbound_reply`` (correlation →
InsuranceResponse + follow-up Task), the notification history exposed on the
candidate detail endpoint, and the manual/auto send paths recording an
``InsuranceNotification`` row per email.
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.insurance_contact import InsuranceContact
from fleetmule_core.models.insurance_notification import (
    InsuranceNotification,
    InsuranceResponse,
)
from fleetmule_core.models.notification import NotificationType, UserNotification
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services import (
    insurance_notification_service,
    insurance_reply_analysis,
)
from fleetmule_core.services.insurance_reply_address import (
    build_insurance_reply_address,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_usdot_counter = 9500


@pytest.fixture(autouse=True)
def _reply_analysis_unavailable(monkeypatch):
    """Reply analysis answers "unavailable" unless a test patches it itself.

    Unpatched, it makes a real model call whenever ``APP_GOOGLE_API_KEY`` is
    set, as it is in a developer's ``.env``: a network call in the default suite
    with no timeout, which hung the run until pytest-timeout fired. Tests that
    need a verdict patch ``analyze_insurance_reply`` themselves, over this.
    """

    async def _unavailable(**_kwargs):
        return None

    monkeypatch.setattr(
        insurance_reply_analysis, "analyze_insurance_reply", _unavailable
    )


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


async def _make_carrier(db: AsyncSession, user: User, **settings) -> Client:
    carrier = Client(
        name="Insurance Reply Carrier",
        usdot_number=_next_usdot(),
        driver_count=0,
        vehicle_count=0,
        settings=settings or None,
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
        last_name="Hire",
        status=DriverStatus.onboarding,
        recruiter_user_id=recruiter_user_id,
    )
    await driver.save(db)
    return driver


async def _make_contact(
    db: AsyncSession,
    client_id: int,
    *,
    agent_name: str = "Pat Agent",
    agent_email: str = "agent@insureco.example.com",
) -> InsuranceContact:
    contact = InsuranceContact(
        client_id=client_id,
        agent_name=agent_name,
        agent_email=agent_email,
        company_name="InsureCo",
    )
    await contact.save(db)
    return contact


async def _make_notification(
    db: AsyncSession,
    driver_id: int,
    client_id: int,
    *,
    thread_id: str | None = "ins-thread-abc",
    message_id: str | None = "ins-msg-out-1",
    triggered_by_user_id: int | None = None,
) -> InsuranceNotification:
    notification = InsuranceNotification(
        driver_id=driver_id,
        client_id=client_id,
        contact_email="agent@insureco.example.com",
        contact_name="Pat Agent",
        method="manual",
        triggered_by_user_id=triggered_by_user_id,
        send_count=1,
        sent_at=datetime.now(UTC),
        success=True,
        provider_thread_id=thread_id,
        provider_message_id=message_id,
    )
    await notification.save(db)
    return notification


class TestHandleInboundReply:
    @pytest.mark.asyncio
    async def test_reply_creates_response_and_task_assigned_to_sender(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        notification = await _make_notification(
            db, driver.id, carrier.id, triggered_by_user_id=admin_user.id
        )

        response = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            from_name="Pat Agent",
            subject="Re: New Driver Hire - Insurance Review Request",
            body_text="Jane has been added to the policy effective today.",
            message_id="ins-msg-reply-1",
        )

        assert response is not None
        assert response.insurance_notification_id == notification.id
        assert response.from_email == "agent@insureco.example.com"
        assert response.task_id is not None

        task = await Task.find(db, response.task_id)
        assert task is not None
        assert task.client_id == carrier.id
        assert task.linked_entity_type == "insurance_notification"
        assert task.linked_entity_id == notification.id
        assert task.module == "hiring"
        assert task.status == TaskStatus.todo
        assert task.assignee_ids == [admin_user.id]

    @pytest.mark.asyncio
    async def test_reply_matches_via_signed_tag_without_thread(
        self, db: AsyncSession, admin_user: User
    ):
        """Resend-style: no thread id, correlate purely via the signed +ins tag."""
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        notification = await _make_notification(
            db, driver.id, carrier.id, thread_id=None, message_id=None
        )

        tagged = build_insurance_reply_address("molly@fleetmule.com", notification.id)
        assert tagged is not None and f"+ins-{notification.id}-" in tagged

        response = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id=None,
            recipients=[tagged],
            from_email="agent@insureco.example.com",
            body_text="Approved.",
            message_id="ins-msg-reply-tag-1",
        )

        assert response is not None
        assert response.insurance_notification_id == notification.id
        assert response.task_id is not None

    @pytest.mark.asyncio
    async def test_reply_forged_tag_not_matched(
        self, db: AsyncSession, admin_user: User
    ):
        """A tag with a bad signature must not correlate (no thread fallback)."""
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        notification = await _make_notification(
            db, driver.id, carrier.id, thread_id=None, message_id=None
        )

        forged = f"molly+ins-{notification.id}-deadbeef@fleetmule.com"
        response = await insurance_notification_service.handle_inbound_reply(
            db,
            recipients=[forged],
            from_email="attacker@example.com",
            body_text="forged",
            message_id="ins-msg-reply-forged-1",
        )

        assert response is None

    @pytest.mark.asyncio
    async def test_pev_tag_does_not_match_insurance(
        self, db: AsyncSession, admin_user: User
    ):
        """A PEV-namespaced tag for the same id must not resolve as insurance."""
        from fleetmule_core.services.pev_reply_address import build_pev_reply_address

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        notification = await _make_notification(
            db, driver.id, carrier.id, thread_id=None, message_id=None
        )

        pev_tagged = build_pev_reply_address("molly@fleetmule.com", notification.id)
        response = await insurance_notification_service.handle_inbound_reply(
            db,
            recipients=[pev_tagged],
            from_email="hr@elsewhere.example.com",
            body_text="wrong namespace",
            message_id="ins-msg-reply-ns-1",
        )

        assert response is None

    @pytest.mark.asyncio
    async def test_reply_matches_via_in_reply_to_fallback(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        notification = await _make_notification(
            db, driver.id, carrier.id, thread_id=None
        )

        response = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="unrelated-thread",
            in_reply_to="ins-msg-out-1",
            from_email="agent@insureco.example.com",
            body_text="Approved.",
            message_id="ins-msg-reply-2",
        )

        assert response is not None
        assert response.insurance_notification_id == notification.id

    @pytest.mark.asyncio
    async def test_reply_no_match_returns_none(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_notification(db, driver.id, carrier.id)

        response = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="does-not-exist",
            in_reply_to="also-nope",
            from_email="stranger@example.com",
            body_text="Wrong inbox",
            message_id="ins-msg-reply-3",
        )

        assert response is None
        tasks = (await db.exec(select(Task))).all()
        assert tasks == []

    @pytest.mark.asyncio
    async def test_reply_is_idempotent_on_message_id(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        notification = await _make_notification(db, driver.id, carrier.id)

        kwargs = {
            "thread_id": "ins-thread-abc",
            "from_email": "agent@insureco.example.com",
            "body_text": "Duplicate delivery",
            "message_id": "ins-msg-dup-1",
        }
        first = await insurance_notification_service.handle_inbound_reply(db, **kwargs)
        second = await insurance_notification_service.handle_inbound_reply(db, **kwargs)

        assert first is not None and second is not None
        assert first.id == second.id

        responses = (
            await db.exec(
                select(InsuranceResponse).where(
                    InsuranceResponse.insurance_notification_id == notification.id
                )
            )
        ).all()
        assert len(responses) == 1
        tasks = (await db.exec(select(Task))).all()
        assert len(tasks) == 1

    @pytest.mark.asyncio
    async def test_assignee_falls_back_to_candidate_recruiter(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user)
        # Auto-sent notice — no triggering user, so the driver's recruiter wins.
        driver = await _make_driver(db, carrier.id, recruiter_user_id=admin_user.id)
        await _make_notification(db, driver.id, carrier.id)

        response = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            body_text="Reply",
            message_id="ins-msg-reply-4",
        )

        assert response is not None
        task = await Task.find(db, response.task_id)
        assert task is not None
        assert task.assignee_ids == [admin_user.id]


class TestReplyAiAnalysis:
    @pytest.mark.asyncio
    async def test_confirmed_verdict_stored_and_task_prioritized(
        self, db: AsyncSession, admin_user: User, monkeypatch
    ):
        from fleetmule_core.services import insurance_reply_analysis
        from fleetmule_core.services.insurance_reply_analysis import (
            InsuranceReplyVerdict,
        )

        async def fake_analyze(**kwargs):
            return InsuranceReplyVerdict(
                verdict="confirmed",
                recommend_record=True,
                summary="InsureCo added Jane to the policy.",
            )

        monkeypatch.setattr(
            insurance_reply_analysis, "analyze_insurance_reply", fake_analyze
        )

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_notification(db, driver.id, carrier.id)

        response = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            body_text="Jane is added to the policy, no issues.",
            message_id="ins-msg-reply-ai-1",
        )

        assert response is not None
        assert response.ai_verdict == "confirmed"
        assert response.ai_recommend_record is True
        assert "policy" in (response.ai_summary or "")

        task = await Task.find(db, response.task_id)
        assert task is not None
        assert task.priority == TaskPriority.high

    @pytest.mark.asyncio
    async def test_unclear_verdict_leaves_normal_priority(
        self, db: AsyncSession, admin_user: User, monkeypatch
    ):
        from fleetmule_core.services import insurance_reply_analysis
        from fleetmule_core.services.insurance_reply_analysis import (
            InsuranceReplyVerdict,
        )

        async def fake_analyze(**kwargs):
            return InsuranceReplyVerdict(
                verdict="unclear",
                recommend_record=False,
                summary="Auto-reply: out of office until Monday.",
            )

        monkeypatch.setattr(
            insurance_reply_analysis, "analyze_insurance_reply", fake_analyze
        )

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_notification(db, driver.id, carrier.id)

        response = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            body_text="Out of office until Monday.",
            message_id="ins-msg-reply-ai-2",
        )

        assert response is not None
        assert response.ai_verdict == "unclear"
        task = await Task.find(db, response.task_id)
        assert task is not None
        assert task.priority == TaskPriority.normal

    @pytest.mark.asyncio
    async def test_analysis_unavailable_is_noop(
        self, db: AsyncSession, admin_user: User, monkeypatch
    ):
        """When Molly AI returns None (no key/failure), capture still works."""
        from fleetmule_core.services import insurance_reply_analysis

        async def fake_analyze(**kwargs):
            return None

        monkeypatch.setattr(
            insurance_reply_analysis, "analyze_insurance_reply", fake_analyze
        )

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_notification(db, driver.id, carrier.id)

        response = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            body_text="Approved.",
            message_id="ins-msg-reply-ai-3",
        )

        assert response is not None
        assert response.ai_verdict is None
        assert response.task_id is not None


class TestCandidateDetailExposesReplies:
    @pytest.mark.asyncio
    async def test_detail_endpoint_exposes_notification_and_reply(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        from fleetmule_core.services import insurance_reply_analysis
        from fleetmule_core.services.insurance_reply_analysis import (
            InsuranceReplyVerdict,
        )

        async def fake_analyze(**kwargs):
            return InsuranceReplyVerdict(
                verdict="confirmed",
                recommend_record=True,
                summary="InsureCo approved the driver.",
            )

        monkeypatch.setattr(
            insurance_reply_analysis, "analyze_insurance_reply", fake_analyze
        )

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        notification = await _make_notification(db, driver.id, carrier.id)

        reply = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            from_name="Pat Agent",
            body_text="Driver approved and added to the policy.",
            message_id="ins-msg-reply-5",
        )
        assert reply is not None

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        body = resp.json()

        notifications = body["insurance_notifications"]
        assert len(notifications) == 1
        assert notifications[0]["id"] == notification.id
        assert notifications[0]["contact_email"] == "agent@insureco.example.com"
        assert notifications[0]["method"] == "manual"

        replies = notifications[0]["responses"]
        assert len(replies) == 1
        assert replies[0]["task_id"] == reply.task_id
        assert replies[0]["task_status"] == "todo"
        assert replies[0]["ai_verdict"] == "confirmed"
        assert replies[0]["ai_recommend_record"] is True
        assert "approved" in (replies[0]["body_text"] or "").lower()


class TestReplyTaskRecordsResponse:
    @pytest.mark.asyncio
    async def test_completing_reply_task_records_confirmed_response(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        from fleetmule_core.services import insurance_reply_analysis
        from fleetmule_core.services.insurance_reply_analysis import (
            InsuranceReplyVerdict,
        )

        async def fake_analyze(**kwargs):
            return InsuranceReplyVerdict(
                verdict="confirmed",
                recommend_record=True,
                summary="InsureCo approved the driver.",
            )

        monkeypatch.setattr(
            insurance_reply_analysis, "analyze_insurance_reply", fake_analyze
        )

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        driver.insurance_notification_status = "sent"
        await driver.save(db)
        await _make_notification(db, driver.id, carrier.id)

        reply = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            body_text="Driver approved and added to the policy.",
            message_id="ins-msg-reply-complete-1",
        )
        assert reply is not None and reply.task_id is not None

        complete_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{reply.task_id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert complete_resp.status_code == 200

        await db.refresh(driver)
        assert driver.insurance_notification_status == "confirmed"
        assert driver.insurance_notification_responded_at is not None
        assert "approved" in (driver.insurance_notification_response or "").lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["bulk", "last_subtask"])
    async def test_every_completion_path_records_the_response(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        path: str,
    ):
        """Bulk done and the last subtask ticked complete it as /complete does."""
        from fleetmule_core.models.subtask import Subtask
        from fleetmule_core.services import insurance_reply_analysis
        from fleetmule_core.services.insurance_reply_analysis import (
            InsuranceReplyVerdict,
        )

        async def fake_analyze(**kwargs):
            return InsuranceReplyVerdict(
                verdict="confirmed",
                recommend_record=True,
                summary="InsureCo approved the driver.",
            )

        monkeypatch.setattr(
            insurance_reply_analysis, "analyze_insurance_reply", fake_analyze
        )

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        driver.insurance_notification_status = "sent"
        await driver.save(db)
        await _make_notification(db, driver.id, carrier.id)
        reply = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            body_text="Driver approved and added to the policy.",
            message_id=f"ins-msg-reply-{path}-1",
        )
        assert reply is not None and reply.task_id is not None
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{carrier.id}/tasks"

        if path == "bulk":
            resp = await client.post(
                f"{base}/bulk-status",
                headers=headers,
                json={"task_ids": [reply.task_id], "status": "done"},
            )
        else:
            subtask = Subtask(
                task_id=reply.task_id,
                client_id=carrier.id,
                title="Read the reply",
                sort_order=1,
            )
            await subtask.save(db)
            resp = await client.patch(
                f"{base}/{reply.task_id}/subtasks/{subtask.id}/toggle",
                headers=headers,
            )
        assert resp.status_code == 200

        task = await db.get(Task, reply.task_id)
        await db.refresh(task)
        assert task.status == TaskStatus.done
        await db.refresh(driver)
        assert driver.insurance_notification_status == "confirmed"
        completed = await db.exec(
            select(UserNotification).where(
                UserNotification.type == NotificationType.task_completed,
                UserNotification.entity_id == reply.task_id,
            )
        )
        assert completed.all() != []

    @pytest.mark.asyncio
    async def test_unclear_reply_does_not_record_a_response(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Completing a task on an ambiguous reply must not invent an approval."""
        from fleetmule_core.services import insurance_reply_analysis
        from fleetmule_core.services.insurance_reply_analysis import (
            InsuranceReplyVerdict,
        )

        async def fake_analyze(**kwargs):
            return InsuranceReplyVerdict(
                verdict="unclear",
                recommend_record=False,
                summary="Agent asked for the driver's MVR first.",
            )

        monkeypatch.setattr(
            insurance_reply_analysis, "analyze_insurance_reply", fake_analyze
        )

        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        driver.insurance_notification_status = "sent"
        await driver.save(db)
        await _make_notification(db, driver.id, carrier.id)

        reply = await insurance_notification_service.handle_inbound_reply(
            db,
            thread_id="ins-thread-abc",
            from_email="agent@insureco.example.com",
            body_text="Can you send the MVR first?",
            message_id="ins-msg-reply-unclear-1",
        )
        assert reply is not None and reply.task_id is not None

        complete_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{reply.task_id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert complete_resp.status_code == 200

        await db.refresh(driver)
        assert driver.insurance_notification_status == "sent"


class TestSendsAreRecorded:
    @pytest.mark.asyncio
    async def test_manual_send_records_a_notification_per_contact(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_contact(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}"
            "/send-insurance-notification",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200

        notifications = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).all()
        assert len(notifications) == 1
        assert notifications[0].method == "manual"
        assert notifications[0].triggered_by_user_id == admin_user.id
        assert notifications[0].contact_email == "agent@insureco.example.com"
        assert notifications[0].send_count == 1

    @pytest.mark.asyncio
    async def test_manual_send_emails_only_the_picked_contacts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_contact(db, carrier.id)
        picked = await _make_contact(
            db,
            carrier.id,
            agent_name="Sam Broker",
            agent_email="broker@insureco.example.com",
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}"
            "/send-insurance-notification",
            json={"contact_ids": [picked.id]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200

        notifications = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).all()
        assert [n.contact_email for n in notifications] == [
            "broker@insureco.example.com"
        ]

    @pytest.mark.asyncio
    async def test_manual_send_refuses_another_carriers_contact(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user)
        other_carrier = await _make_carrier(db, admin_user)
        driver = await _make_driver(db, carrier.id)
        await _make_contact(db, carrier.id)
        foreign = await _make_contact(db, other_carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}"
            "/send-insurance-notification",
            json={"contact_ids": [foreign.id]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 400
        assert str(foreign.id) in resp.json()["detail"]

        notifications = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).all()
        assert notifications == []

    @pytest.mark.asyncio
    async def test_auto_send_records_a_notification_with_trigger_step(
        self, db: AsyncSession, admin_user: User
    ):
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier(
            db,
            admin_user,
            insurance_notification={
                "trigger_point": "after_mvr",
                "auto_send": True,
                "requirement_level": "optional",
            },
        )
        driver = await _make_driver(db, carrier.id)
        await _make_contact(db, carrier.id)

        sent = await hiring_service.maybe_auto_send_insurance_notification(
            db, candidate=driver, trigger_step="mvr"
        )
        assert sent is True

        notifications = (
            await db.exec(
                select(InsuranceNotification).where(
                    InsuranceNotification.driver_id == driver.id
                )
            )
        ).all()
        assert len(notifications) == 1
        assert notifications[0].method == "auto"
        assert notifications[0].trigger_step == "mvr"
        assert notifications[0].triggered_by_user_id is None
