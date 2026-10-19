"""ENG-628: one history per alert, tasks linked to alerts, and dispute task dates.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from unittest.mock import patch

from fleetmule_core.models.carrier import (
    Alert,
    AlertAcknowledgment,
    AlertAcknowledgmentAction,
    AlertSeverity,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.dispute import Dispute, DisputeStatus
from fleetmule_core.models.document_request import DocumentRequest
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.task import Task
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.conftest import requires_eng628_core

_usdot = iter(range(7628001, 7628999))


async def _carrier(db: AsyncSession) -> Client:
    carrier = Client(
        name="History Carrier", usdot_number=str(next(_usdot)), driver_count=1
    )
    await carrier.save(db)
    return carrier


async def _owner(db: AsyncSession, user: User, carrier: Client) -> None:
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _role(
    db: AsyncSession, user: User, carrier: Client, role: str, actor: User
) -> None:
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )


async def _doc_alert(db: AsyncSession, carrier: Client) -> tuple[Alert, Driver]:
    driver = Driver(client_id=carrier.id, first_name="Bridget", last_name="Serrato")
    await driver.save(db)
    alert = Alert(
        client_id=carrier.id,
        category="doc:Medical Card",
        severity=AlertSeverity.critical,
        title="Medical Card Expiring in 7 Days",
        message="Bridget Serrato's Medical Card expires soon.",
        entity_type="driver",
        entity_id=driver.id,
        entity_name="Bridget Serrato",
    )
    await alert.save(db)
    return alert, driver


def _url(carrier: Client, alert: Alert) -> str:
    return f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/history"


@requires_eng628_core
class TestAlertHistoryRoute:
    async def test_an_owner_sees_every_kind(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await _owner(db, admin_user, carrier)
        alert, driver = await _doc_alert(db, carrier)
        await AlertAcknowledgment(
            alert_id=alert.id,
            client_id=carrier.id,
            action=AlertAcknowledgmentAction.comment,
            note="Called the driver",
            actor_name="Akbar",
        ).save(db)
        await Task(
            client_id=carrier.id,
            title="Get the new med card",
            linked_entity_type="alert",
            linked_entity_id=alert.id,
            created_by=None,
            assignee_ids=[],
        ).save(db)
        await DocumentRequest(
            client_id=carrier.id, driver_id=driver.id, document_types=["Medical Card"]
        ).save(db)

        response = await client.get(
            _url(carrier, alert), headers={"Authorization": f"Bearer {admin_token}"}
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["alert_id"] == alert.id
        assert body["truncated"] is False
        assert sorted(e["kind"] for e in body["entries"]) == [
            "acknowledgment",
            "document_request",
            "task",
        ]
        task = next(e for e in body["entries"] if e["kind"] == "task")
        assert task["summary"] == "Get the new med card"
        assert task["ref_type"] == "task"

    async def test_a_fleet_manager_sees_only_their_tasks_and_no_documents(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
    ):
        carrier = await _carrier(db)
        await _role(db, test_user, carrier, "fleet_manager", super_admin_user)
        alert, driver = await _doc_alert(db, carrier)
        for title, assignees in (("Mine", [test_user.id]), ("Not mine", [])):
            await Task(
                client_id=carrier.id,
                title=title,
                linked_entity_type="alert",
                linked_entity_id=alert.id,
                assignee_ids=assignees,
            ).save(db)
        await DocumentRequest(
            client_id=carrier.id, driver_id=driver.id, document_types=["Medical Card"]
        ).save(db)

        response = await client.get(
            _url(carrier, alert), headers={"Authorization": f"Bearer {test_token}"}
        )

        assert response.status_code == 200, response.text
        assert [(e["kind"], e["summary"]) for e in response.json()["entries"]] == [
            ("task", "Mine")
        ]

    async def test_a_role_without_compliance_view_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
    ):
        carrier = await _carrier(db)
        await _role(db, test_user, carrier, "recruiter", super_admin_user)
        alert, _ = await _doc_alert(db, carrier)

        response = await client.get(
            _url(carrier, alert), headers={"Authorization": f"Bearer {test_token}"}
        )

        assert response.status_code == 403

    async def test_another_carriers_alert_is_not_found(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        mine, theirs = await _carrier(db), await _carrier(db)
        await _owner(db, admin_user, mine)
        alert, _ = await _doc_alert(db, theirs)

        response = await client.get(
            f"/api/v1/carriers/{mine.id}/compliance/alerts/{alert.id}/history",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestAlertHistoryBeforeThePin:
    async def test_answers_503_on_a_core_without_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await _owner(db, admin_user, carrier)
        alert, _ = await _doc_alert(db, carrier)

        with patch("src.api.v1.endpoints.compliance.ALERT_HISTORY_IN_CORE", False):
            response = await client.get(
                _url(carrier, alert),
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 503


class TestTasksLinkToAlerts:
    async def test_a_task_links_to_this_carriers_alert_and_is_labelled_by_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await _owner(db, admin_user, carrier)
        alert, _ = await _doc_alert(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "title": "Chase the med card",
                "linked_entity_type": "alert",
                "linked_entity_id": alert.id,
            },
        )

        assert response.status_code == 201, response.text
        assert response.json()["linked_entity_label"] == alert.title

    async def test_another_carriers_alert_is_refused_on_create_and_update(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        mine, theirs = await _carrier(db), await _carrier(db)
        await _owner(db, admin_user, mine)
        foreign, _ = await _doc_alert(db, theirs)
        headers = {"Authorization": f"Bearer {admin_token}"}
        link = {"linked_entity_type": "alert", "linked_entity_id": foreign.id}

        create = await client.post(
            f"/api/v1/carriers/{mine.id}/tasks/",
            headers=headers,
            json={"title": "Sneaky", **link},
        )
        assert create.status_code == 422
        assert create.json()["detail"] == "Alert not found for this carrier"

        task = Task(client_id=mine.id, title="Plain", created_by=admin_user.id)
        await task.save(db)
        update = await client.put(
            f"/api/v1/carriers/{mine.id}/tasks/{task.id}", headers=headers, json=link
        )
        assert update.status_code == 422


@requires_eng628_core
class TestDisputeTaskDateSuggestions:
    async def test_moving_the_due_date_suggests_moving_the_followup(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await _owner(db, admin_user, carrier)
        dispute = Dispute(
            client_id=carrier.id,
            status=DisputeStatus.escalated,
            opened_at=datetime(2026, 7, 17, tzinfo=UTC),
            due_date=date(2026, 8, 12),
        )
        await dispute.save(db)
        followup = Task(
            client_id=carrier.id,
            title="Follow up with Sneh Patel",
            due_date=date(2026, 8, 12),
            linked_entity_type="dispute",
            linked_entity_id=dispute.id,
            ai_dedup_key=f"dispute_followup:{dispute.id}:1",
        )
        await followup.save(db)
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute.id}"

        before = await client.get(base, headers=headers)
        assert before.json()["task_date_suggestions"] == []

        patched = await client.patch(
            base, headers=headers, json={"due_date": "2026-09-03"}
        )
        assert patched.status_code == 200, patched.text

        detail = (await client.get(base, headers=headers)).json()
        assert detail["task_date_suggestions"] == [
            {
                "task_id": followup.id,
                "title": "Follow up with Sneh Patel",
                "task_due_date": "2026-08-12",
                "suggested_due_date": "2026-09-03",
            }
        ]
        moved = [e for e in detail["events"] if e["event_type"] == "due_date_changed"]
        assert [e["metadata_"] for e in moved] == [
            {"from": "2026-08-12", "to": "2026-09-03"}
        ]

    async def test_a_reader_not_on_the_task_is_not_told_about_it(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
    ):
        carrier = await _carrier(db)
        await _role(db, test_user, carrier, "fleet_manager", super_admin_user)
        dispute = Dispute(
            client_id=carrier.id,
            status=DisputeStatus.escalated,
            opened_at=datetime(2026, 7, 17, tzinfo=UTC),
            due_date=date(2026, 9, 3),
        )
        await dispute.save(db)
        await Task(
            client_id=carrier.id,
            title="Somebody else's follow-up",
            due_date=date(2026, 8, 12),
            linked_entity_type="dispute",
            linked_entity_id=dispute.id,
            ai_dedup_key=f"dispute_followup:{dispute.id}:1",
            assignee_ids=[],
        ).save(db)

        detail = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert detail.status_code == 200, detail.text
        assert detail.json()["task_date_suggestions"] == []
