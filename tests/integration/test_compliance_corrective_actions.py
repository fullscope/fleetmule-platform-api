"""Integration tests for corrective actions, the safety report and crash DataQs.

Covers the lifecycle routes, the permission gates (view vs manage, by role),
cross-tenant isolation, evidence upload and its copy onto a crash dispute, the
audit-readiness report, the task label, and the agent-surface split (reads
tagged, writes not).
"""

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.fmcsa import (
    FmcsaCrash,
    FmcsaInspection,
    FmcsaViolation,
    ViolationType,
)
from fleetmule_core.models.task import Task
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token
from tests.conftest import requires_corrective_actions_core

pytestmark = requires_corrective_actions_core

_PDF = b"%PDF-1.4\n%minimal pdf body\n"
_TODAY = date.today()


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _base(carrier: Client) -> str:
    return f"/api/v1/carriers/{carrier.id}/compliance"


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    return await Client(name=f"Carrier {usdot}", usdot_number=usdot).save(db)


async def _owner(db: AsyncSession, user: User, carrier: Client) -> None:
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _user_with_role(
    db: AsyncSession, carrier: Client, role_name: str, owner: User
) -> tuple[User, str]:
    user = await User(
        email=f"{role_name}-{carrier.id}@example.com",
        first_name=role_name,
        hashed_password="x",
        is_active=True,
        role=SystemRoleEnum.user,
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role_name, actor=owner
    )
    return user, create_access_token(subject=str(user.id))


async def _crash(db: AsyncSession, carrier: Client, **kw) -> FmcsaCrash:
    return await FmcsaCrash(
        client_id=carrier.id,
        carrier_usdot=carrier.usdot_number,
        report_number=kw.pop("report_number", f"CR-{carrier.id}-{_TODAY}"),
        crash_date=kw.pop("crash_date", _TODAY - timedelta(days=5)),
        injuries=1,
        tow_away=True,
        **kw,
    ).save(db)


async def _violation(db: AsyncSession, carrier: Client) -> FmcsaViolation:
    insp = await FmcsaInspection(
        client_id=carrier.id,
        carrier_usdot=carrier.usdot_number,
        report_number=f"IN-{carrier.id}",
        inspection_date=_TODAY - timedelta(days=10),
    ).save(db)
    return await FmcsaViolation(
        inspection_id=insp.id,
        violation_code="393.9A",
        violation_type=ViolationType.vehicle,
        severity=6,
    ).save(db)


async def _create(client, carrier, token, **body) -> dict:
    body.setdefault("action_type", "coaching")
    resp = await client.post(
        f"{_base(carrier)}/corrective-actions", json=body, headers=_auth(token)
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


class TestCorrectiveActionLifecycle:
    @pytest.mark.asyncio
    async def test_record_list_get_and_complete(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00001")
        await _owner(db, admin_user, carrier)
        crash = await _crash(db, carrier)
        follow_up = (_TODAY + timedelta(days=7)).isoformat()

        created = await _create(
            client,
            carrier,
            admin_token,
            subject_type="crash",
            subject_id=crash.id,
            preventability="not_preventable",
            review_finding="Rear-ended at a red light",
            reviewer_email="consultant@safety.example",
            responsible_user_id=admin_user.id,
            follow_up_date=follow_up,
        )
        assert created["subject_report_number"] == crash.report_number
        assert created["reviewer_display"] == "consultant@safety.example"
        assert created["dataq_suggestion"]["request_type"] == "crash_not_preventable"

        listed = await client.get(
            f"{_base(carrier)}/corrective-actions",
            params={"crash_id": crash.id},
            headers=_auth(admin_token),
        )
        assert listed.status_code == 200
        assert [a["id"] for a in listed.json()["items"]] == [created["id"]]

        detail = await client.get(
            f"{_base(carrier)}/corrective-actions/{created['id']}",
            headers=_auth(admin_token),
        )
        assert detail.status_code == 200
        body = detail.json()
        assert [e["event_type"] for e in body["events"]] == ["created"]
        assert body["follow_up_task_id"] is not None

        missing_date = await client.post(
            f"{_base(carrier)}/corrective-actions/{created['id']}/complete",
            json={"outcome": "not_effective"},
            headers=_auth(admin_token),
        )
        assert missing_date.status_code == 422

        done = await client.post(
            f"{_base(carrier)}/corrective-actions/{created['id']}/complete",
            json={"outcome": "effective", "outcome_notes": "Ride-along passed"},
            headers=_auth(admin_token),
        )
        assert done.status_code == 200
        assert done.json()["status"] == "completed"

        task = await db.get(Task, body["follow_up_task_id"])
        await db.refresh(task)
        assert task.status.value == "done"

        late_edit = await client.patch(
            f"{_base(carrier)}/corrective-actions/{created['id']}",
            json={"action_details": "x"},
            headers=_auth(admin_token),
        )
        assert late_edit.status_code == 409

    @pytest.mark.asyncio
    async def test_update_cancel_and_dismiss(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00002")
        await _owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)
        created = await _create(
            client,
            carrier,
            admin_token,
            subject_type="violation",
            subject_id=violation.id,
            record_issue="citation_dismissed",
        )
        assert created["dataq_suggestion"]["request_type"] == "violation_challenge"
        assert created["subject_violation_code"] == "393.9A"

        patched = await client.patch(
            f"{_base(carrier)}/corrective-actions/{created['id']}",
            json={"status": "in_progress", "note": "Started"},
            headers=_auth(admin_token),
        )
        assert patched.status_code == 200
        assert patched.json()["status"] == "in_progress"

        dismissed = await client.post(
            f"{_base(carrier)}/corrective-actions/{created['id']}/dismiss-dataq",
            headers=_auth(admin_token),
        )
        assert dismissed.status_code == 200
        assert dismissed.json()["dataq_suggestion"] is None

        no_reason = await client.post(
            f"{_base(carrier)}/corrective-actions/{created['id']}/cancel",
            json={"reason": ""},
            headers=_auth(admin_token),
        )
        assert no_reason.status_code == 422
        cancelled = await client.post(
            f"{_base(carrier)}/corrective-actions/{created['id']}/cancel",
            json={"reason": "Recorded twice"},
            headers=_auth(admin_token),
        )
        assert cancelled.json()["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_bad_input_is_a_4xx(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00003")
        await _owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        preventability_on_violation = await client.post(
            f"{_base(carrier)}/corrective-actions",
            json={
                "subject_type": "violation",
                "subject_id": violation.id,
                "action_type": "coaching",
                "preventability": "preventable",
            },
            headers=_auth(admin_token),
        )
        assert preventability_on_violation.status_code == 400

        unknown_type = await client.post(
            f"{_base(carrier)}/corrective-actions",
            json={
                "subject_type": "violation",
                "subject_id": violation.id,
                "action_type": "firing_squad",
            },
            headers=_auth(admin_token),
        )
        assert unknown_type.status_code == 422

        bad_email = await client.post(
            f"{_base(carrier)}/corrective-actions",
            json={
                "subject_type": "violation",
                "subject_id": violation.id,
                "action_type": "coaching",
                "responsible_email": "not-an-address",
            },
            headers=_auth(admin_token),
        )
        assert bad_email.status_code == 422


class TestPermissionsAndIsolation:
    @pytest.mark.asyncio
    async def test_viewer_reads_and_cannot_write(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00010")
        await _owner(db, admin_user, carrier)
        crash = await _crash(db, carrier)
        _, viewer_token = await _user_with_role(db, carrier, "viewer", admin_user)

        assert (
            await client.get(
                f"{_base(carrier)}/corrective-actions", headers=_auth(viewer_token)
            )
        ).status_code == 200
        assert (
            await client.get(
                f"{_base(carrier)}/safety-report", headers=_auth(viewer_token)
            )
        ).status_code == 200
        refused = await client.post(
            f"{_base(carrier)}/corrective-actions",
            json={
                "subject_type": "crash",
                "subject_id": crash.id,
                "action_type": "coaching",
            },
            headers=_auth(viewer_token),
        )
        assert refused.status_code == 403

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role_name", ["fleet_manager", "driver_ops"])
    async def test_safety_roles_can_record(
        self, client: AsyncClient, db: AsyncSession, admin_user, role_name
    ):
        carrier = await _carrier(db, f"CA0002{len(role_name)}")
        await _owner(db, admin_user, carrier)
        crash = await _crash(db, carrier)
        _, token = await _user_with_role(db, carrier, role_name, admin_user)

        await _create(client, carrier, token, subject_type="crash", subject_id=crash.id)

    @pytest.mark.asyncio
    async def test_membership_without_a_role_is_refused(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        carrier = await _carrier(db, "CA00030")
        await UserClientMembership(
            user_id=test_user.id, client_id=carrier.id, access_scope="full"
        ).save(db)

        resp = await client.get(
            f"{_base(carrier)}/corrective-actions", headers=_auth(test_token)
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_another_carriers_records_are_not_found(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        mine = await _carrier(db, "CA00040")
        theirs = await _carrier(db, "CA00041")
        await _owner(db, admin_user, mine)
        await _owner(db, admin_user, theirs)
        their_crash = await _crash(db, theirs)
        their_action = await _create(
            client,
            theirs,
            admin_token,
            subject_type="crash",
            subject_id=their_crash.id,
        )

        assert (
            await client.get(
                f"{_base(mine)}/corrective-actions/{their_action['id']}",
                headers=_auth(admin_token),
            )
        ).status_code == 404
        cross_subject = await client.post(
            f"{_base(mine)}/corrective-actions",
            json={
                "subject_type": "crash",
                "subject_id": their_crash.id,
                "action_type": "coaching",
            },
            headers=_auth(admin_token),
        )
        assert cross_subject.status_code == 404
        cross_dispute = await client.post(
            f"{_base(mine)}/crashes/{their_crash.id}/disputes",
            json={"request_type": "crash_not_preventable"},
            headers=_auth(admin_token),
        )
        assert cross_dispute.status_code == 404
        listed = await client.get(
            f"{_base(mine)}/corrective-actions", headers=_auth(admin_token)
        )
        assert listed.json()["items"] == []


def _s3(*, upload_ok=True, copy_ok=True) -> MagicMock:
    s3 = MagicMock()
    s3.upload_file.return_value = upload_ok
    s3.copy_object.return_value = copy_ok
    s3.get_presigned_download_url.return_value = "https://s3.example/signed"
    return s3


class TestEvidenceAndCrashDataQ:
    @pytest.mark.asyncio
    async def test_evidence_uploads_downloads_and_copies_onto_the_dispute(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00050")
        await _owner(db, admin_user, carrier)
        crash = await _crash(db, carrier)
        action = await _create(
            client,
            carrier,
            admin_token,
            subject_type="crash",
            subject_id=crash.id,
            preventability="not_preventable",
        )
        s3 = _s3()
        module = "src.api.v1.endpoints.compliance_corrective_actions.get_s3_service"

        with patch(module, return_value=s3):
            up = await client.post(
                f"{_base(carrier)}/corrective-actions/{action['id']}/documents/upload",
                files={"file": ("police_report.pdf", _PDF, "application/pdf")},
                headers=_auth(admin_token),
            )
            assert up.status_code == 201, up.text
            key = s3.upload_file.call_args.kwargs["object_name"]
            assert key.startswith(
                f"clients/{carrier.id}/corrective-actions/{action['id']}/documents/"
            )

            link = await client.get(
                f"{_base(carrier)}/corrective-actions/{action['id']}/documents/"
                f"{up.json()['id']}/download",
                headers=_auth(admin_token),
            )
            assert link.json() == {"url": "https://s3.example/signed"}

            opened = await client.post(
                f"{_base(carrier)}/crashes/{crash.id}/disputes",
                json={
                    "request_type": "crash_not_preventable",
                    "summary": "Struck in the rear",
                    "corrective_action_id": action["id"],
                },
                headers=_auth(admin_token),
            )
        assert opened.status_code == 201, opened.text
        dispute = opened.json()
        assert dispute["crash_id"] == crash.id
        assert dispute["crash_report_number"] == crash.report_number
        assert dispute["violation_id"] is None
        assert s3.copy_object.call_count == 1

        detail = await client.get(
            f"{_base(carrier)}/disputes/{dispute['id']}", headers=_auth(admin_token)
        )
        assert detail.status_code == 200
        assert detail.json()["crash"]["report_number"] == crash.report_number
        assert [d["filename"] for d in detail.json()["documents"]] == [
            "police_report.pdf"
        ]

        by_crash = await client.get(
            f"{_base(carrier)}/disputes",
            params={"crash_id": crash.id},
            headers=_auth(admin_token),
        )
        assert [d["id"] for d in by_crash.json()["items"]] == [dispute["id"]]

        # The open request now stands in for the suggestion.
        again = await client.get(
            f"{_base(carrier)}/corrective-actions/{action['id']}",
            headers=_auth(admin_token),
        )
        assert again.json()["dataq_suggestion"] is None

    @pytest.mark.asyncio
    async def test_evidence_from_another_records_action_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00060")
        await _owner(db, admin_user, carrier)
        crash = await _crash(db, carrier)
        other = await _crash(db, carrier, report_number="CR-OTHER")
        action = await _create(
            client, carrier, admin_token, subject_type="crash", subject_id=other.id
        )

        resp = await client.post(
            f"{_base(carrier)}/crashes/{crash.id}/disputes",
            json={
                "request_type": "crash_not_preventable",
                "corrective_action_id": action["id"],
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_a_crash_dispute_closes_with_what_cpdp_determined(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00070")
        await _owner(db, admin_user, carrier)
        crash = await _crash(db, carrier)
        violation = await _violation(db, carrier)
        crash_dispute = await client.post(
            f"{_base(carrier)}/crashes/{crash.id}/disputes",
            json={"request_type": "crash_not_preventable"},
            headers=_auth(admin_token),
        )
        violation_dispute = await client.post(
            f"{_base(carrier)}/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )

        resolved = await client.post(
            f"{_base(carrier)}/disputes/{crash_dispute.json()['id']}/resolve",
            json={"resolution": "modified", "crash_determination": "not_preventable"},
            headers=_auth(admin_token),
        )
        assert resolved.status_code == 200, resolved.text
        assert resolved.json()["resolution"] == "modified"
        assert resolved.json()["crash_determination"] == "not_preventable"

        refused = await client.post(
            f"{_base(carrier)}/disputes/{violation_dispute.json()['id']}/resolve",
            json={"resolution": "modified", "crash_determination": "not_preventable"},
            headers=_auth(admin_token),
        )
        assert refused.status_code == 409
        # Not a resolution any core release knows, so no row can carry it.
        bad = await client.post(
            f"{_base(carrier)}/disputes/{violation_dispute.json()['id']}/resolve",
            json={"resolution": "not_preventable"},
            headers=_auth(admin_token),
        )
        assert bad.status_code == 422

    @pytest.mark.asyncio
    async def test_crash_reviews_batch_a_table_page(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00075")
        other = await _carrier(db, "CA00076")
        await _owner(db, admin_user, carrier)
        await _owner(db, admin_user, other)
        crash = await _crash(db, carrier)
        bare = await _crash(db, carrier, report_number="CR-BARE")
        theirs = await _crash(db, other, report_number="CR-THEIRS")
        action = await _create(
            client, carrier, admin_token, subject_type="crash", subject_id=crash.id
        )
        await _create(
            client, other, admin_token, subject_type="crash", subject_id=theirs.id
        )
        dispute = await client.post(
            f"{_base(carrier)}/crashes/{crash.id}/disputes",
            json={"request_type": "crash_data_incorrect"},
            headers=_auth(admin_token),
        )

        resp = await client.get(
            f"{_base(carrier)}/crashes/reviews",
            params=[
                ("crash_id", crash.id),
                ("crash_id", bare.id),
                ("crash_id", theirs.id),
            ],
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        by_id = {r["crash_id"]: r for r in resp.json()}
        assert [a["id"] for a in by_id[crash.id]["actions"]] == [action["id"]]
        assert by_id[crash.id]["dispute"]["id"] == dispute.json()["id"]
        assert by_id[bare.id] == {"crash_id": bare.id, "actions": [], "dispute": None}
        assert by_id[theirs.id]["actions"] == []

        too_many = await client.get(
            f"{_base(carrier)}/crashes/reviews",
            params=[("crash_id", n) for n in range(101)],
            headers=_auth(admin_token),
        )
        assert too_many.status_code == 422


class TestSafetyReportAndTasks:
    @pytest.mark.asyncio
    async def test_the_report_counts_what_is_owed(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00080")
        await _owner(db, admin_user, carrier)
        await _violation(db, carrier)
        crash = await _crash(db, carrier)
        await _create(
            client,
            carrier,
            admin_token,
            subject_type="crash",
            subject_id=crash.id,
            follow_up_date=(_TODAY - timedelta(days=1)).isoformat(),
        )

        resp = await client.get(
            f"{_base(carrier)}/safety-report", headers=_auth(admin_token)
        )
        assert resp.status_code == 200
        report = resp.json()
        assert report["totals"]["outstanding"] == 1
        assert report["totals"]["overdue"] == 1
        assert report["needs_action_inspections"] == 1
        assert report["needs_action_crashes"] == 0
        assert report["top_violations"][0]["violation_code"] == "393.9A"

        backwards = await client.get(
            f"{_base(carrier)}/safety-report",
            params={"period_start": "2026-02-01", "period_end": "2026-01-01"},
            headers=_auth(admin_token),
        )
        assert backwards.status_code == 422

    @pytest.mark.asyncio
    async def test_the_follow_up_task_is_labelled_by_its_record(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "CA00090")
        await _owner(db, admin_user, carrier)
        crash = await _crash(db, carrier, report_number="OK0000000388")
        await _create(
            client,
            carrier,
            admin_token,
            subject_type="crash",
            subject_id=crash.id,
            follow_up_date=(_TODAY + timedelta(days=3)).isoformat(),
        )

        tasks = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/", headers=_auth(admin_token)
        )
        assert tasks.status_code == 200
        [task] = [
            t
            for t in tasks.json()["items"]
            if t["linked_entity_type"] == "corrective_action"
        ]
        assert task["linked_entity_label"] == "Crash OK0000000388"
        rows = (await db.exec(select(Task).where(Task.client_id == carrier.id))).all()
        assert len(rows) == 1


class TestAgentSurface:
    def test_reads_are_tagged_and_writes_are_not(self):
        from src.main import app  # noqa: PLC0415

        ops = {
            op["operationId"]: op.get("tags", [])
            for item in app.openapi()["paths"].values()
            for op in item.values()
            if isinstance(op, dict) and "operationId" in op
        }
        for read in (
            "list_corrective_actions",
            "get_corrective_action",
            "download_corrective_action_document",
            "get_safety_report",
        ):
            assert "agent:compliance" in ops[read], read
        for write in (
            "create_corrective_action",
            "update_corrective_action",
            "complete_corrective_action",
            "cancel_corrective_action",
            "dismiss_corrective_action_dataq",
            "upload_corrective_action_document",
            "open_crash_dispute",
            # A read, but a batch of two tools' answers for the web's table.
            "list_crash_reviews",
        ):
            assert not any(t.startswith("agent:") for t in ops[write]), write
