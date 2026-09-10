"""Integration tests for the compliance dispute + lawyer endpoints.

Covers the happy path (open → escalate → resolve), permission gates,
cross-tenant isolation, and the auto-task creation on escalation. The
escalation endpoint dispatches a UnifiedInbox notification via
``notify_lawyer_after_escalation``; in tests we stub the UC dispatcher
and stub the notify call itself so we don't need a full UnifiedInbox
setup (inbox provisioning, SMTP, Twilio) just to verify the escalate
state change.
"""

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.fmcsa.fmcsa_socrata_service import (
    FMCSASocrataService,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.dispute import (
    Dispute,
    DisputeDocument,
    DisputeStatus,
    Lawyer,
)
from fleetmule_core.models.fmcsa import (
    FmcsaInspection,
    FmcsaViolation,
    ViolationType,
)
from fleetmule_core.models.task import Task
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import get_uc_dispatcher
from src.main import app

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _override_uc_dispatcher():
    """Stub the UC dispatcher so escalate endpoints don't fail on app.state lookup.

    The real dispatcher is wired in the FastAPI lifespan; tests don't run that.
    """
    mock_dispatcher = AsyncMock()
    mock_dispatcher.dispatch = AsyncMock()

    async def _override(request=None):
        return mock_dispatcher

    app.dependency_overrides[get_uc_dispatcher] = _override
    yield
    app.dependency_overrides.pop(get_uc_dispatcher, None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _carrier(db: AsyncSession, usdot: str = "1234567") -> Client:
    c = Client(name="Test Carrier", usdot_number=usdot)
    await c.save(db)
    return c


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _grant_membership_only(db: AsyncSession, user: User, carrier: Client) -> None:
    """Carrier membership without carrier_owner role — gets 403 at perm check."""
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)


async def _violation(db: AsyncSession, carrier: Client) -> FmcsaViolation:
    insp = FmcsaInspection(
        client_id=carrier.id,
        carrier_usdot=carrier.usdot_number,
        report_number=f"RPT-{carrier.id}",
        inspection_date=date(2025, 1, 1),
    )
    await insp.save(db)
    v = FmcsaViolation(
        inspection_id=insp.id,
        violation_code="393.9A",
        violation_type=ViolationType.vehicle,
    )
    await v.save(db)
    return v


async def _lawyer(db: AsyncSession, carrier: Client, **kw) -> Lawyer:
    defaults = {
        "client_id": carrier.id,
        "name": "Jane Lawyer",
        "email": "jane@example.com",
        "phone": "+15555550100",
    }
    defaults.update(kw)
    lawyer = Lawyer(**defaults)
    await lawyer.save(db)
    return lawyer


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Lawyers
# ---------------------------------------------------------------------------


class TestLawyersEndpoints:
    @pytest.mark.asyncio
    async def test_create_and_list_lawyer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/lawyers",
            json={"name": "Sam Counsel", "email": "sam@firm.com"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        lawyer_id = resp.json()["id"]

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/lawyers",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert any(item["id"] == lawyer_id for item in items)

    @pytest.mark.asyncio
    async def test_delete_lawyer_soft_deactivates(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        lawyer = await _lawyer(db, carrier)

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/compliance/lawyers/{lawyer.id}",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 204

        await db.refresh(lawyer)
        assert lawyer.is_active is False


# ---------------------------------------------------------------------------
# Disputes lifecycle
# ---------------------------------------------------------------------------


class TestDisputeLifecycle:
    @pytest.mark.asyncio
    async def test_open_dispute_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={
                "summary": "Vehicle was not OOS at time of inspection.",
                "initial_note": "Need to pull dashcam footage.",
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["status"] == "open"
        assert body["violation_id"] == violation.id
        assert body["opened_by_user_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_list_disputes_filters_by_inspection_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        v1 = await _violation(db, carrier)

        insp2 = FmcsaInspection(
            client_id=carrier.id,
            carrier_usdot=carrier.usdot_number,
            report_number=f"RPT-{carrier.id}-B",
            inspection_date=date(2025, 2, 1),
        )
        await insp2.save(db)
        v2 = FmcsaViolation(
            inspection_id=insp2.id,
            violation_code="392.2S",
            violation_type=ViolationType.vehicle,
        )
        await v2.save(db)

        await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{v1.id}/disputes",
            json={"summary": "first"},
            headers=_auth(admin_token),
        )
        await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{v2.id}/disputes",
            json={"summary": "second"},
            headers=_auth(admin_token),
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes",
            params={"inspection_id": v1.inspection_id},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        items = resp.json()["items"]
        assert len(items) == 1
        assert items[0]["violation_id"] == v1.id
        assert items[0]["inspection_id"] == v1.inspection_id

    @pytest.mark.asyncio
    async def test_open_dispute_rejects_cross_tenant_violation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        my_carrier = await _carrier(db, usdot="1111111")
        other_carrier = await _carrier(db, usdot="2222222")
        await _grant_owner(db, admin_user, my_carrier)
        other_violation = await _violation(db, other_carrier)

        resp = await client.post(
            f"/api/v1/carriers/{my_carrier.id}/compliance/violations/{other_violation.id}/disputes",
            json={"summary": "should fail"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_update_dispute_status_records_event(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}",
            json={"status": "under_review", "note": "Pulled records."},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "under_review"

        detail = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}",
            headers=_auth(admin_token),
        )
        events = detail.json()["events"]
        # opened + status_changed
        assert len(events) == 2
        assert events[-1]["event_type"] == "status_changed"

    @pytest.mark.asyncio
    async def test_escalate_creates_task_and_links_lawyer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)
        lawyer = await _lawyer(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        # The notification path goes through UnifiedInbox and tries to
        # resolve a carrier inbox that doesn't exist in this test setup —
        # stub the notify call so the endpoint focuses on the state change.
        with patch(
            "src.api.v1.endpoints.compliance_disputes.notify_lawyer_after_escalation",
            new=AsyncMock(),
        ) as mock_notify:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/escalate",
                json={
                    "lawyer_id": lawyer.id,
                    "message_to_lawyer": "Please advise.",
                },
                headers=_auth(admin_token),
            )
            assert mock_notify.await_count == 1

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] == "escalated"
        assert body["lawyer_id"] == lawyer.id
        assert body["escalated_by_user_id"] == admin_user.id

        # An auto-task should have been created and linked.
        task_result = await db.exec(
            select(Task).where(
                Task.client_id == carrier.id,
                Task.linked_entity_type == "dispute",
                Task.linked_entity_id == dispute_id,
            )
        )
        tasks = list(task_result.all())
        assert len(tasks) == 1
        assert tasks[0].assignee_ids == [admin_user.id]
        assert tasks[0].module == "compliance"

    @pytest.mark.asyncio
    async def test_escalate_rejects_other_carriers_lawyer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        my_carrier = await _carrier(db, usdot="1111111")
        other_carrier = await _carrier(db, usdot="2222222")
        await _grant_owner(db, admin_user, my_carrier)
        violation = await _violation(db, my_carrier)
        other_lawyer = await _lawyer(db, other_carrier, email="other@x.com")

        open_resp = await client.post(
            f"/api/v1/carriers/{my_carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        resp = await client.post(
            f"/api/v1/carriers/{my_carrier.id}/compliance/disputes/{dispute_id}/escalate",
            json={"lawyer_id": other_lawyer.id},
            headers=_auth(admin_token),
        )
        # Cross-tenant lawyer lookup → 404 at _get_lawyer_or_404
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_resolve_dispute_is_terminal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/resolve",
            json={"resolution": "removed", "notes": "FMCSA agreed."},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "resolved"
        assert resp.json()["resolution"] == "removed"

        # Subsequent resolve should 409.
        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/resolve",
            json={"resolution": "upheld"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 409

    @pytest.mark.asyncio
    async def test_reopen_resolved_dispute_clears_outcome(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        resolve_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/resolve",
            json={"resolution": "removed", "notes": "FMCSA agreed."},
            headers=_auth(admin_token),
        )
        assert resolve_resp.status_code == 200
        assert resolve_resp.json()["status"] == "resolved"

        # Reverting a resolved dispute is now allowed and wipes the outcome.
        reopen_resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}",
            json={"status": "open"},
            headers=_auth(admin_token),
        )
        assert reopen_resp.status_code == 200, reopen_resp.text
        body = reopen_resp.json()
        assert body["status"] == "open"
        assert body["resolution"] is None
        assert body["resolved_at"] is None
        assert body["resolved_by_user_id"] is None

    @pytest.mark.asyncio
    async def test_edit_summary_after_resolve_preserves_outcome(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "original"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/resolve",
            json={"resolution": "upheld"},
            headers=_auth(admin_token),
        )

        # Summary stays editable on a resolved dispute, and editing it must
        # not disturb the recorded outcome.
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}",
            json={"summary": "corrected summary"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["summary"] == "corrected summary"
        assert body["status"] == "resolved"
        assert body["resolution"] == "upheld"


# ---------------------------------------------------------------------------
# Permission gates
# ---------------------------------------------------------------------------


class TestDisputePermissions:
    @pytest.mark.asyncio
    async def test_list_disputes_requires_view_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A user with only membership (no carrier role) should get 403."""
        carrier = await _carrier(db)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_escalate_requires_escalate_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        """Anonymous/no-role user cannot escalate even if dispute exists."""
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)
        lawyer = await _lawyer(db, carrier)

        # Admin opens the dispute.
        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        # test_user has membership but no role.
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/escalate",
            json={"lawyer_id": lawyer.id},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# DB sanity
# ---------------------------------------------------------------------------


class TestDisputeDbSanity:
    @pytest.mark.asyncio
    async def test_dispute_row_persists_with_expected_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )

        result = await db.exec(select(Dispute).where(Dispute.client_id == carrier.id))
        disputes = list(result.all())
        assert len(disputes) == 1
        assert disputes[0].status == DisputeStatus.open


# ---------------------------------------------------------------------------
# POST /disputes/{dispute_id}/documents/upload
# ---------------------------------------------------------------------------


# Minimal valid file payloads that pass resolve_content_type's magic-byte
# check. The endpoint reads the magic bytes first and falls back to the
# multipart header, so the body's prefix is what counts.
_PDF_BYTES = b"%PDF-1.4\n%minimal pdf body\n"
_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _mock_s3(*, upload_ok: bool = True) -> MagicMock:
    """Return a mock S3Service whose upload_file returns upload_ok."""
    s3 = MagicMock()
    s3.upload_file.return_value = upload_ok
    return s3


class TestDisputeDocumentUpload:
    """POST /disputes/{dispute_id}/documents/upload — validates file
    size (<=25 MB), MIME allowlist, dispute scoping, and S3-failure
    fallback before persisting a DisputeDocument."""

    @pytest.mark.asyncio
    async def test_upload_pdf_under_limit_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, usdot="UPLD0001")
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        s3 = _mock_s3(upload_ok=True)
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/documents/upload",
                files={"file": ("evidence.pdf", _PDF_BYTES, "application/pdf")},
                data={"is_lawyer_doc": "false"},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["filename"] == "evidence.pdf"
        assert body["mime_type"] == "application/pdf"
        assert body["size_bytes"] == len(_PDF_BYTES)
        assert body["is_lawyer_doc"] is False

        # S3 received the bytes under a tenant-scoped key.
        s3.upload_file.assert_called_once()
        s3_key = s3.upload_file.call_args.kwargs["object_name"]
        assert s3_key.startswith(
            f"clients/{carrier.id}/disputes/{dispute_id}/documents/"
        )
        assert s3_key.endswith("/evidence.pdf")

        # Row was persisted.
        result = await db.exec(
            select(DisputeDocument).where(DisputeDocument.dispute_id == dispute_id)
        )
        docs = list(result.all())
        assert len(docs) == 1
        assert docs[0].mime_type == "application/pdf"
        assert docs[0].uploaded_by_id == admin_user.id

    @pytest.mark.asyncio
    async def test_upload_oversize_file_returns_413(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Anything beyond 25 MB is rejected before touching S3 — the cap
        prevents abusive uploads from consuming Gemini OCR / storage budget."""
        carrier = await _carrier(db, usdot="UPLD0002")
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        # 25 MB + 1 byte. Use a PDF-magic prefix so size is the only reason
        # to reject (not the type check).
        oversized = _PDF_BYTES + b"\x00" * (25 * 1024 * 1024)

        s3 = _mock_s3()
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/documents/upload",
                files={"file": ("huge.pdf", oversized, "application/pdf")},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 413
        assert "25MB" in resp.json()["detail"]
        s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_upload_at_exact_size_limit_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The check uses `>`, so exactly 25 MB must pass — guards against
        an off-by-one regression that would refuse a legitimate 25 MB doc."""
        carrier = await _carrier(db, usdot="UPLD0003")
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        # Pad up to exactly 25 MB total (PDF prefix included).
        total = 25 * 1024 * 1024
        payload = _PDF_BYTES + b"\x00" * (total - len(_PDF_BYTES))
        assert len(payload) == total

        s3 = _mock_s3(upload_ok=True)
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/documents/upload",
                files={"file": ("max.pdf", payload, "application/pdf")},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 201
        assert resp.json()["size_bytes"] == total

    @pytest.mark.asyncio
    async def test_upload_unsupported_mime_type_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A header claiming an executable type with no matching magic
        bytes falls back to the header value → not in the allowlist → 400."""
        carrier = await _carrier(db, usdot="UPLD0004")
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        s3 = _mock_s3()
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/documents/upload",
                files={
                    "file": (
                        "malware.exe",
                        b"MZ\x00\x00random executable bytes",
                        "application/x-msdownload",
                    )
                },
                headers=_auth(admin_token),
            )

        assert resp.status_code == 400
        assert "Unsupported file type" in resp.json()["detail"]
        s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_upload_to_unknown_dispute_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, usdot="UPLD0005")
        await _grant_owner(db, admin_user, carrier)

        s3 = _mock_s3()
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/99999/documents/upload",
                files={"file": ("a.pdf", _PDF_BYTES, "application/pdf")},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 404
        assert resp.json()["detail"] == "Dispute not found"
        s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_upload_cross_tenant_dispute_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Dispute exists, but on another carrier — uploading via my
        carrier's URL must 404 (tenant isolation), not leak existence."""
        my_carrier = await _carrier(db, usdot="UPLD0006A")
        other_carrier = await _carrier(db, usdot="UPLD0006B")
        await _grant_owner(db, admin_user, my_carrier)
        await _grant_owner(db, admin_user, other_carrier)

        other_violation = await _violation(db, other_carrier)
        open_resp = await client.post(
            f"/api/v1/carriers/{other_carrier.id}/compliance/violations/{other_violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        other_dispute_id = open_resp.json()["id"]

        s3 = _mock_s3()
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{my_carrier.id}/compliance/disputes/{other_dispute_id}/documents/upload",
                files={"file": ("a.pdf", _PDF_BYTES, "application/pdf")},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 404
        s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_upload_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        """compliance.disputes.manage gates uploads — membership alone
        (no carrier role) is rejected at the permission layer before any
        request body is read."""
        carrier = await _carrier(db, usdot="UPLD0007")
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        # test_user has membership but no role → 403 at require_carrier_permission.
        await _grant_membership_only(db, test_user, carrier)

        s3 = _mock_s3()
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/documents/upload",
                files={"file": ("a.pdf", _PDF_BYTES, "application/pdf")},
                headers=_auth(test_token),
            )

        assert resp.status_code == 403
        s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_upload_s3_failure_returns_502_and_does_not_persist(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When the S3 PUT fails, the endpoint returns 502 and must NOT
        persist a DisputeDocument row — otherwise the UI would show a
        link to an object that doesn't exist."""
        carrier = await _carrier(db, usdot="UPLD0008")
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        s3 = _mock_s3(upload_ok=False)
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/documents/upload",
                files={"file": ("a.pdf", _PDF_BYTES, "application/pdf")},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 502
        s3.upload_file.assert_called_once()

        result = await db.exec(
            select(DisputeDocument).where(DisputeDocument.dispute_id == dispute_id)
        )
        assert list(result.all()) == []

    @pytest.mark.asyncio
    async def test_upload_sanitizes_filename_with_path_traversal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``../../etc/passwd``-style filenames must be stripped to the
        basename before going into the S3 key, or one tenant could write
        objects under another tenant's prefix."""
        carrier = await _carrier(db, usdot="UPLD0009")
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        s3 = _mock_s3(upload_ok=True)
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/documents/upload",
                files={
                    "file": (
                        "../../../etc/passwd.pdf",
                        _PDF_BYTES,
                        "application/pdf",
                    )
                },
                headers=_auth(admin_token),
            )

        assert resp.status_code == 201
        s3_key = s3.upload_file.call_args.kwargs["object_name"]
        assert "../" not in s3_key
        assert s3_key.endswith("/passwd.pdf")
        assert resp.json()["filename"] == "passwd.pdf"

    @pytest.mark.asyncio
    async def test_upload_png_is_accepted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Images are valid evidence — verify the allowlist isn't PDF-only."""
        carrier = await _carrier(db, usdot="UPLD0010")
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        s3 = _mock_s3(upload_ok=True)
        with patch(
            "src.api.v1.endpoints.compliance_disputes.get_s3_service",
            return_value=s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/documents/upload",
                files={"file": ("dashcam.png", _PNG_BYTES, "image/png")},
                data={"is_lawyer_doc": "true"},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 201
        body = resp.json()
        assert body["mime_type"] == "image/png"
        assert body["is_lawyer_doc"] is True


# ---------------------------------------------------------------------------
# Regression: disputes must survive an FMCSA violation sync
# ---------------------------------------------------------------------------


class TestDisputeSurvivesFmcsaSync:
    """Regression coverage for the data-loss bug: every FMCSA sync used to
    blanket delete-then-recreate ``fmcsa_violations``, and because
    ``Dispute.violation_id`` was ``ON DELETE CASCADE`` this silently
    cascade-deleted every dispute (manual "Sync" button and the daily
    ``fmcsa_auto_sync`` Celery task alike). ``sync_violations`` now upserts
    by natural key instead, and the FK is ``ON DELETE SET NULL``."""

    @pytest.mark.asyncio
    async def test_list_disputes_after_sync_keeps_dispute_and_violation_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, usdot="9995551")
        await _grant_owner(db, admin_user, carrier)

        insp = FmcsaInspection(
            client_id=carrier.id,
            carrier_usdot=carrier.usdot_number,
            report_number="SYNC-SURVIVE-RPT",
            inspection_date=date(2025, 1, 1),
            fmcsa_inspection_id="FMCSA-SURVIVE-1",
        )
        await insp.save(db)
        violation = FmcsaViolation(
            inspection_id=insp.id,
            violation_code="393.9A",
            violation_type=ViolationType.vehicle,
        )
        await violation.save(db)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "Vehicle was not OOS at time of inspection."},
            headers=_auth(admin_token),
        )
        assert open_resp.status_code == 201, open_resp.text
        dispute_id = open_resp.json()["id"]

        # Replay the identical violation through the sync service — exactly
        # what the manual "Sync" button / daily fmcsa_auto_sync task do.
        payload = [
            {
                "inspection_id": "FMCSA-SURVIVE-1",
                "violation_code": "393.9A",
                "out_of_service_indicator": "N",
                "insp_violation_category_id": "5",
            }
        ]
        service = FMCSASocrataService()
        with patch.object(
            service, "_fetch_socrata", new=AsyncMock(return_value=payload)
        ):
            result = await service.sync_violations(client_id=carrier.id, db=db)
        assert result["violations_found"] == 1

        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes",
            headers=_auth(admin_token),
        )
        assert list_resp.status_code == 200
        items = list_resp.json()["items"]
        assert len(items) == 1
        assert items[0]["id"] == dispute_id
        assert items[0]["violation_id"] == violation.id
        assert items[0]["violation_code"] == "393.9A"
        assert items[0]["inspection_report_number"] == "SYNC-SURVIVE-RPT"

        detail_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}",
            headers=_auth(admin_token),
        )
        assert detail_resp.status_code == 200
        detail_body = detail_resp.json()
        assert detail_body["violation_id"] == violation.id
        assert detail_body["violation"]["id"] == violation.id

    @pytest.mark.asyncio
    async def test_list_disputes_after_violation_pruned_falls_back_to_snapshot(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When a subsequent sync drops the specific violation a dispute was
        opened against, the dispute must remain listed (never cascade
        deleted) and fall back to its snapshot columns for violation_code /
        inspection_report_number once the live violation is gone.

        Note: the test SQLite DB (tests/conftest.py) doesn't enable
        ``PRAGMA foreign_keys=ON``, so ``ON DELETE SET NULL`` isn't actually
        enforced by SQLite here — that DB-level behavior is covered by the
        fleetmule-core unit tests, which run with FK enforcement on. This
        test instead verifies the API-level contract: the violation row is
        actually gone, the dispute survives, and the list/detail responses
        render the snapshot fallback correctly regardless of the raw
        ``violation_id`` column value.
        """
        carrier = await _carrier(db, usdot="9995552")
        await _grant_owner(db, admin_user, carrier)

        insp = FmcsaInspection(
            client_id=carrier.id,
            carrier_usdot=carrier.usdot_number,
            report_number="SYNC-PRUNE-RPT",
            inspection_date=date(2025, 1, 1),
            fmcsa_inspection_id="FMCSA-PRUNE-1",
        )
        await insp.save(db)
        violation = FmcsaViolation(
            inspection_id=insp.id,
            violation_code="395.8",
            violation_type=ViolationType.driver,
        )
        await violation.save(db)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "Disputing the HOS record violation."},
            headers=_auth(admin_token),
        )
        assert open_resp.status_code == 201, open_resp.text
        dispute_id = open_resp.json()["id"]

        # Sync payload no longer reports this violation for the inspection.
        service = FMCSASocrataService()
        with patch.object(service, "_fetch_socrata", new=AsyncMock(return_value=[])):
            result = await service.sync_violations(client_id=carrier.id, db=db)
        assert result["violations_found"] == 0

        # The specific violation row is gone (pruned, not blanket-deleted)...
        remaining_violation = await db.exec(
            select(FmcsaViolation).where(FmcsaViolation.id == violation.id)
        )
        assert remaining_violation.one_or_none() is None

        # ...but the dispute itself was never touched by a cascade delete.
        surviving_dispute = await db.exec(
            select(Dispute).where(Dispute.id == dispute_id)
        )
        assert surviving_dispute.one_or_none() is not None

        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes",
            headers=_auth(admin_token),
        )
        assert list_resp.status_code == 200
        items = list_resp.json()["items"]
        assert len(items) == 1
        assert items[0]["id"] == dispute_id
        # Live violation join found nothing (row is gone) — falls back to
        # the dispute's own snapshot columns for code + report number.
        assert items[0]["violation_code"] == "395.8"
        assert items[0]["inspection_report_number"] == "SYNC-PRUNE-RPT"
