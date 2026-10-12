"""
Integration tests for document unlinked + link endpoints.
"""

from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str = "1000001"
) -> Client:
    """Create a carrier with UserClientMembership only — no carrier role.

    Used for permission-denial tests (test_user with membership but no
    carrier-tier permissions → 403 from require_carrier_permission).
    """
    c = Client(
        name="Doc Test Client",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=c.id,
        access_scope="full",
    )
    await m.save(db)
    return c


async def _make_client_with_carrier_owner_access(
    db: AsyncSession, user: User, *, usdot: str = "1000001"
) -> Client:
    """Create a carrier with UserClientMembership + carrier_owner role.

    Used for tests that need full carrier access (admin_user workflows).
    """
    c = Client(
        name="Doc Test Client",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=c.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_unlinked_doc(
    db: AsyncSession,
    client_id: int,
    *,
    doc_type: str = "Medical Card",
    with_file: bool = True,
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.driver,
        entity_id=None,
        document_type=doc_type,
        status=DocumentStatus.unlinked,
    )
    await doc.save(db)
    if with_file:
        f = EntityDocumentFile(
            document_id=doc.id,
            s3_key=f"clients/{client_id}/unlinked/{doc.id}/file.pdf",
            filename="file.pdf",
            mime_type="application/pdf",
            size_bytes=12345,
        )
        await f.save(db)
    return doc


async def _make_linked_doc(
    db: AsyncSession, client_id: int, entity_id: int
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.driver,
        entity_id=entity_id,
        document_type="CDL",
        status=DocumentStatus.valid,
    )
    await doc.save(db)
    return doc


# ---------------------------------------------------------------------------
# GET /unlinked
# ---------------------------------------------------------------------------


class TestListUnlinkedDocuments:
    """Test GET /api/v1/carriers/{client_id}/documents/unlinked"""

    @pytest.mark.asyncio
    async def test_list_unlinked_returns_only_null_entity_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: returns only docs with entity_id IS NULL."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2000001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="A",
            last_name="B",
            status=DriverStatus.active,
        )
        await driver.save(db)

        unlinked = await _make_unlinked_doc(db, c.id)
        await _make_linked_doc(db, c.id, driver.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/unlinked",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data["items"]) == 1
        assert data["items"][0]["id"] == unlinked.id
        assert data["items"][0]["entity_id"] is None

    @pytest.mark.asyncio
    async def test_list_unlinked_includes_nested_files(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Response contains nested file records with expected fields."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2000002"
        )
        await _make_unlinked_doc(db, c.id, with_file=True)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/unlinked",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data["items"]) == 1
        files = data["items"][0]["files"]
        assert len(files) == 1
        f = files[0]
        assert f["filename"] == "file.pdf"
        assert "s3_key" in f
        assert f["mime_type"] == "application/pdf"
        assert f["size_bytes"] == 12345

    @pytest.mark.asyncio
    async def test_list_unlinked_empty_when_no_unlinked_docs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when client has no unlinked documents."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2000010"
        )

        # Create only a linked doc — no unlinked docs
        driver = Driver(
            client_id=c.id,
            first_name="X",
            last_name="Y",
            status=DriverStatus.active,
        )
        await driver.save(db)
        await _make_linked_doc(db, c.id, driver.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/unlinked",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["items"] == []

    @pytest.mark.asyncio
    async def test_list_unlinked_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Manager without documents.view permission is denied."""
        c = await _make_client_with_membership(db, test_user, usdot="2000003")

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/unlinked",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# PATCH /{doc_id}/link
# ---------------------------------------------------------------------------


class TestLinkDocument:
    """Test PATCH /api/v1/carriers/{client_id}/documents/{doc_id}/link"""

    @pytest.mark.asyncio
    async def test_link_document_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Linking sets entity_id, entity_type, status and returns nested files."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="3000001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Link",
            last_name="Target",
            status=DriverStatus.active,
        )
        await driver.save(db)

        doc = await _make_unlinked_doc(db, c.id, with_file=True)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}/link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"entity_type": "driver", "entity_id": driver.id},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["entity_id"] == driver.id
        assert data["entity_type"] == "driver"
        assert data["status"] == "pending_review"

        # Verify nested files are present in response
        assert "files" in data
        assert len(data["files"]) == 1
        f = data["files"][0]
        assert f["filename"] == "file.pdf"
        assert "s3_key" in f
        assert f["mime_type"] == "application/pdf"
        assert f["size_bytes"] == 12345

        # Verify DB state was actually updated
        from sqlmodel import select

        result = await db.exec(
            select(EntityDocument).where(EntityDocument.id == doc.id)
        )
        updated_doc = result.one()
        assert updated_doc.entity_id == driver.id
        assert updated_doc.entity_type == EntityType.driver
        assert updated_doc.status == DocumentStatus.pending_review

    @pytest.mark.parametrize("sent_as", ["driver", "candidate"])
    @pytest.mark.asyncio
    async def test_a_candidate_s_document_is_linked_to_the_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        sent_as: str,
    ):
        """A candidate is a driver (ENG-947): linking one as ``driver`` is no
        longer refused for being in hiring, and the deprecated ``candidate``
        spelling links the same way."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="3000009"
        )
        candidate = Driver(
            client_id=c.id,
            first_name="Link",
            last_name="Candidate",
            status=DriverStatus.screening,
        )
        await candidate.save(db)
        doc = await _make_unlinked_doc(db, c.id, with_file=True)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}/link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"entity_type": sent_as, "entity_id": candidate.id},
        )

        assert resp.status_code == 200, resp.text
        assert (resp.json()["entity_type"], resp.json()["entity_id"]) == (
            "driver",
            candidate.id,
        )

    @pytest.mark.asyncio
    async def test_link_document_to_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Linking to a vehicle entity works correctly."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="3000002"
        )
        vehicle = Vehicle(
            client_id=c.id,
            unit_number="V-001",
        )
        await vehicle.save(db)

        doc = await _make_unlinked_doc(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}/link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"entity_type": "vehicle", "entity_id": vehicle.id},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["entity_id"] == vehicle.id
        assert data["entity_type"] == "vehicle"

    @pytest.mark.asyncio
    async def test_link_document_nonexistent_entity_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Linking to an entity that does not exist returns 404."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="3000003"
        )
        doc = await _make_unlinked_doc(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}/link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"entity_type": "driver", "entity_id": 999999},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_link_document_cross_client_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Linking a document that belongs to a different client returns 403."""
        # Client A — admin is member
        client_a = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="3000004"
        )
        # Client B — no membership needed; we just create the doc there
        client_b = Client(
            name="Other Client",
            usdot_number="3000005",
            driver_count=0,
            vehicle_count=0,
        )
        await client_b.save(db)

        doc = await _make_unlinked_doc(db, client_b.id)

        driver = Driver(
            client_id=client_a.id,
            first_name="A",
            last_name="B",
            status=DriverStatus.active,
        )
        await driver.save(db)

        # Try to link client_b's document via client_a's endpoint
        resp = await client.patch(
            f"/api/v1/carriers/{client_a.id}/documents/{doc.id}/link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"entity_type": "driver", "entity_id": driver.id},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_link_document_entity_wrong_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Linking to an entity that belongs to a different client returns 404."""
        client_a = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="3000006"
        )
        client_b = Client(
            name="Entity Owner",
            usdot_number="3000007",
            driver_count=0,
            vehicle_count=0,
        )
        await client_b.save(db)

        # Driver belongs to client_b
        driver = Driver(
            client_id=client_b.id,
            first_name="Other",
            last_name="Driver",
            status=DriverStatus.active,
        )
        await driver.save(db)

        # Doc belongs to client_a
        doc = await _make_unlinked_doc(db, client_a.id)

        resp = await client.patch(
            f"/api/v1/carriers/{client_a.id}/documents/{doc.id}/link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"entity_type": "driver", "entity_id": driver.id},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_link_already_linked_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Re-linking an already-linked document updates to the new entity."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="3000009"
        )
        driver1 = Driver(
            client_id=c.id,
            first_name="First",
            last_name="Driver",
            status=DriverStatus.active,
        )
        driver2 = Driver(
            client_id=c.id,
            first_name="Second",
            last_name="Driver",
            status=DriverStatus.active,
        )
        await driver1.save(db)
        await driver2.save(db)

        # Create a document already linked to driver1
        doc = await _make_linked_doc(db, c.id, driver1.id)

        # Re-link to driver2
        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}/link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"entity_type": "driver", "entity_id": driver2.id},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["entity_id"] == driver2.id
        assert data["entity_type"] == "driver"
        assert data["status"] == "pending_review"

    @pytest.mark.asyncio
    async def test_link_document_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Manager without documents.upload permission is denied."""
        c = await _make_client_with_membership(db, test_user, usdot="3000008")
        doc = await _make_unlinked_doc(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}/link",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"entity_type": "driver", "entity_id": 1},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# GET / (generic list) — verify it now requires documents.view
# ---------------------------------------------------------------------------


class TestListDocumentsPermission:
    """Test that GET /api/v1/carriers/{client_id}/documents/ requires DOCUMENTS_VIEW."""

    @pytest.mark.asyncio
    async def test_list_documents_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Manager without documents.view permission is denied on generic list."""
        c = await _make_client_with_membership(db, test_user, usdot="4000001")

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_list_documents_admin_allowed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin bypasses permissions and can list documents."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="4000002"
        )

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# GET /{document_id}
# ---------------------------------------------------------------------------


class TestGetDocument:
    """Test GET /api/v1/carriers/{client_id}/documents/{document_id}"""

    @pytest.mark.asyncio
    async def test_get_document_returns_document_with_files(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: returns document with nested files list (no MissingGreenlet)."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6000001"
        )
        doc = await _make_unlinked_doc(db, c.id, with_file=True)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == doc.id
        assert "files" in data
        assert isinstance(data["files"], list)
        assert len(data["files"]) == 1
        assert data["files"][0]["filename"] == "file.pdf"

    @pytest.mark.asyncio
    async def test_get_document_with_no_files_returns_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Document with no attached files returns an empty files list."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6000002"
        )
        doc = await _make_unlinked_doc(db, c.id, with_file=False)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == doc.id
        assert data["files"] == []

    @pytest.mark.asyncio
    async def test_get_document_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent document_id returns 404."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6000003"
        )

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_get_document_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """User without documents.view permission is denied."""
        c = await _make_client_with_membership(db, test_user, usdot="6000004")
        doc = await _make_unlinked_doc(db, c.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# GET /required-types
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# POST /upload — size limits & document_type sanitization
# ---------------------------------------------------------------------------


class TestUploadDocumentSecurity:
    """Security tests for POST /api/v1/carriers/{client_id}/documents/upload"""

    @pytest.mark.asyncio
    async def test_upload_rejects_file_over_25mb(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Files exceeding 25 MB are rejected with 413."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6000001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Big",
            last_name="File",
            status=DriverStatus.active,
        )
        await driver.save(db)

        oversized = b"x" * (25 * 1024 * 1024 + 1)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/upload",
            headers={"Authorization": f"Bearer {admin_token}"},
            files={"file": ("big.pdf", oversized, "application/pdf")},
            data={
                "entity_type": "driver",
                "entity_id": str(driver.id),
                "document_type": "CDL",
            },
        )

        assert resp.status_code == 413
        assert "size" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_upload_sanitizes_document_type_path_traversal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Path traversal in document_type is stripped from the S3 key segment.

        The DB record stores the original (stripped) value so the frontend can
        match it against required-document lists. The S3 key must never contain
        un-sanitized path components — ``sanitize_s3_segment`` guarantees that.
        """
        from unittest.mock import MagicMock, call, patch

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6000002"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Traversal",
            last_name="Test",
            status=DriverStatus.active,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with patch(
            "src.api.v1.endpoints.documents.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("test.pdf", b"fakepdf", "application/pdf")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(driver.id),
                    "document_type": "../../etc/passwd",
                },
            )

        assert resp.status_code == 201
        data = resp.json()

        # The DB record preserves the original value (stripped) — this is
        # intentional so the frontend can match it against required-doc lists.
        assert data["document_type"] == "../../etc/passwd"

        # The S3 key must NOT contain the traversal — sanitize_s3_segment
        # strips path components before building the key.
        upload_call_kwargs = mock_s3.upload_file.call_args
        s3_key_used = upload_call_kwargs.kwargs.get(
            "object_name",
            upload_call_kwargs.args[1] if len(upload_call_kwargs.args) > 1 else "",
        )
        assert "../../" not in s3_key_used
        assert "etc/passwd" not in s3_key_used
        # sanitize_s3_segment("../../etc/passwd") → "passwd"
        assert "passwd" in s3_key_used


# ---------------------------------------------------------------------------
# molly-doc-score-2: upload always dispatches the MVR/PSP screening review
# ---------------------------------------------------------------------------


class TestUploadDocumentScreeningReviewDispatch:
    """POST /documents/upload always dispatches the MVR/PSP screening review
    (link_and_dispatch_screening_review), independently of ``use_ai``."""

    @pytest.mark.asyncio
    async def test_upload_mvr_typed_document_without_use_ai_dispatches_screening_review(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A typed "MVR Report" upload dispatches the review immediately even
        with use_ai off — the review task downloads the PDF itself."""
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Mvr",
            last_name="Upload",
            status=DriverStatus.active,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("mvr.pdf", b"fakepdf", "application/pdf")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(driver.id),
                    "document_type": "MVR Report",
                    "use_ai": "false",
                },
            )

        assert resp.status_code == 201
        mock_task.delay.assert_called_once()
        kwargs = mock_task.delay.call_args.kwargs
        assert kwargs["driver_id"] == driver.id
        assert kwargs["screening_type"] == "mvr"
        assert kwargs["send_notification"] is False
        assert kwargs["source"] == "document"
        assert kwargs["document_id"] is not None

        await db.refresh(driver)
        assert driver.mvr_report_document_id == kwargs["document_id"]

    @pytest.mark.asyncio
    async def test_upload_other_typed_document_without_use_ai_does_not_dispatch(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A generic "Other" upload with use_ai off never links (no
        extraction ran to detect/promote the type), so no review dispatches
        — it is picked up later by the document_ai_backfill automation."""
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200002"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Other",
            last_name="Upload",
            status=DriverStatus.active,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("other.pdf", b"fakepdf", "application/pdf")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(driver.id),
                    "document_type": "Other",
                    "use_ai": "false",
                },
            )

        assert resp.status_code == 201
        mock_task.delay.assert_not_called()

        await db.refresh(driver)
        assert driver.mvr_report_document_id is None
        assert driver.psp_report_document_id is None


class TestExtractEndpointForcesRedispatch:
    """POST /{document_id}/extract must pass ``force=True`` to
    ``link_and_dispatch_screening_review`` so a manual re-analysis always
    re-reviews, even when the existing review already covers this exact
    document (molly-doc-score-2)."""

    @pytest.mark.asyncio
    async def test_extract_redispatches_review_even_when_already_covered(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from unittest.mock import AsyncMock, MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200003"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Extract",
            last_name="Force",
            status=DriverStatus.active,
        )
        await driver.save(db)

        doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type="MVR Report",
            status=DocumentStatus.valid,
        )
        await doc.save(db)
        f = EntityDocumentFile(
            document_id=doc.id,
            filename="mvr.pdf",
            s3_key=f"test/mvr_{doc.id}.pdf",
            size_bytes=1024,
            mime_type="application/pdf",
            is_primary=True,
        )
        await f.save(db)

        # Existing review already covers this exact document — without
        # force=True, link_and_dispatch_screening_review's de-dupe would
        # skip the dispatch entirely (see
        # test_screening_document_link_service.py for the unit-level case).
        driver.ai_screening_reviews = {"mvr": {"score": 70, "document_id": doc.id}}
        driver.mvr_report_document_id = doc.id
        await driver.save(db)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/{doc.id}/extract",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        mock_task.delay.assert_called_once()
        kwargs = mock_task.delay.call_args.kwargs
        assert kwargs["driver_id"] == driver.id
        assert kwargs["screening_type"] == "mvr"
        assert kwargs["document_id"] == doc.id


# ---------------------------------------------------------------------------
# ENG-310 "global documents"
# ---------------------------------------------------------------------------


class TestGlobalDocumentUploadBlocked:
    """Global-prefixed document types must be rejected on driver/vehicle/
    candidate uploads, and allowed only on entity_type='carrier'."""

    @pytest.mark.asyncio
    async def test_create_document_blocks_global_type_on_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7000001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Global",
            last_name="Blocked",
            status=DriverStatus.active,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "entity_type": "driver",
                "entity_id": driver.id,
                "document_type": "Global Drivers Document::Fleet Handbook",
            },
        )

        assert resp.status_code == 400
        assert "Carrier Documents tab" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_document_blocks_global_type_on_candidate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7000002"
        )
        candidate = Driver(
            client_id=c.id,
            first_name="Global",
            last_name="Candidate",
            status=DriverStatus.screening,
        )
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "entity_type": "candidate",
                "entity_id": candidate.id,
                "document_type": "Global Drivers Document::Fleet Handbook",
            },
        )

        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_create_document_blocks_global_type_on_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7000003"
        )
        vehicle = Vehicle(client_id=c.id, unit_number="V-GLOBAL")
        await vehicle.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "entity_type": "vehicle",
                "entity_id": vehicle.id,
                "document_type": "Global Trucks Document::IFTA",
            },
        )

        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_create_document_allows_global_type_on_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7000004"
        )

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "entity_type": "carrier",
                "entity_id": c.id,
                "document_type": "Global Trucks Document::IFTA",
            },
        )

        assert resp.status_code == 201
        assert resp.json()["document_type"] == "Global Trucks Document::IFTA"

    @pytest.mark.asyncio
    async def test_upload_document_blocks_global_type_on_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7000005"
        )
        vehicle = Vehicle(client_id=c.id, unit_number="V-UPLOAD")
        await vehicle.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/upload",
            headers={"Authorization": f"Bearer {admin_token}"},
            files={"file": ("ifta.pdf", b"fakepdf", "application/pdf")},
            data={
                "entity_type": "vehicle",
                "entity_id": str(vehicle.id),
                "document_type": "Global Trucks Document::IFTA",
            },
        )

        assert resp.status_code == 400
        assert "Carrier Documents tab" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_presign_blocks_global_type_on_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7000006"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Presign",
            last_name="Blocked",
            status=DriverStatus.active,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/presign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "filename": "handbook.pdf",
                "content_type": "application/pdf",
                "entity_type": "driver",
                "entity_id": driver.id,
                "document_type": "Global Drivers Document::Fleet Handbook",
            },
        )

        assert resp.status_code == 400
        assert "Carrier Documents tab" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_document_allows_non_global_type_on_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Sanity check: regular (non-global) document types are unaffected."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7000007"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Regular",
            last_name="Doc",
            status=DriverStatus.active,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "entity_type": "driver",
                "entity_id": driver.id,
                "document_type": "CDL Front",
            },
        )

        assert resp.status_code == 201


class TestDocumentTypeLengthValidation:
    """``document_type`` is stored in a DB column with ``max_length=50``.

    Oversized input must be rejected at the schema layer (422), not bubble
    up as a raw Postgres ``DataError`` (500). This matters now that the
    ENG-310 global-doc prefixes (e.g. ``"Global Trailers Document::"`` = 26
    chars) leave little room before hitting the limit.
    """

    @pytest.mark.asyncio
    async def test_create_document_document_type_over_50_chars_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7200001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Too",
            last_name="Long",
            status=DriverStatus.active,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "entity_type": "driver",
                "entity_id": driver.id,
                "document_type": "x" * 51,
            },
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_presign_document_type_over_50_chars_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7200002"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Too",
            last_name="Long",
            status=DriverStatus.active,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/presign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "filename": "handbook.pdf",
                "content_type": "application/pdf",
                "entity_type": "driver",
                "entity_id": driver.id,
                "document_type": "x" * 51,
            },
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_upload_document_type_over_50_chars_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7200003"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Too",
            last_name="Long",
            status=DriverStatus.active,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/upload",
            headers={"Authorization": f"Bearer {admin_token}"},
            files={"file": ("test.pdf", b"fakepdf", "application/pdf")},
            data={
                "entity_type": "driver",
                "entity_id": str(driver.id),
                "document_type": "x" * 51,
            },
        )

        assert resp.status_code == 422


class TestListDocumentsByType:
    """ENG-928: finding one slot's copies meant paging a truck's whole history
    — 32 rows, mostly superseded permits — and the old cab card sat on page 2,
    where two agents reported it "does not exist"."""

    @pytest.mark.asyncio
    async def test_every_copy_of_one_type_and_nothing_else(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7100009"
        )
        tractor = Vehicle(client_id=c.id, unit_number="0070", type="tractor")
        await tractor.save(db)

        def _doc(document_type: str, status: DocumentStatus) -> EntityDocument:
            return EntityDocument(
                client_id=c.id,
                entity_type=EntityType.vehicle,
                entity_id=tractor.id,
                document_type=document_type,
                status=status,
            )

        old = _doc("IRP apportioned registration cab card", DocumentStatus.expired)
        await old.save(db)
        for _ in range(3):
            await _doc("Oregon weight-mile tax permit", DocumentStatus.expired).save(db)
        new = _doc("IRP apportioned registration cab card", DocumentStatus.valid)
        await new.save(db)
        ifta = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            document_type="Global Trucks Document::IFTA license and decals",
            status=DocumentStatus.valid,
        )
        await ifta.save(db)

        async def _listed(document_type: str) -> tuple[set[int], int]:
            resp = await client.get(
                f"/api/v1/carriers/{c.id}/documents/",
                headers={"Authorization": f"Bearer {admin_token}"},
                params={
                    "entity_type": "vehicle",
                    "entity_id": tractor.id,
                    "document_type": document_type,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            return {item["id"] for item in body["items"]}, body["total"]

        assert await _listed(" irp  Apportioned registration cab card ") == (
            {old.id, new.id},
            2,
        )
        # A global row answers to its display name, and only to its own type.
        assert await _listed("IFTA license and decals") == ({ifta.id}, 1)
        # Blank is no filter: everything, the global row included.
        ids, total = await _listed("  ")
        assert {old.id, new.id, ifta.id} <= ids and total == 6


class TestListDocumentsSurfacesGlobalDocuments:
    """The carrier's global-typed documents must be surfaced (read-only) on
    matching driver/candidate/vehicle listings, flagged via is_global."""

    @pytest.mark.asyncio
    async def test_driver_listing_includes_matching_carrier_global(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7100001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Surface",
            last_name="Test",
            status=DriverStatus.active,
        )
        await driver.save(db)

        global_doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            document_type="Global Drivers Document::Fleet Handbook",
            status=DocumentStatus.valid,
        )
        await global_doc.save(db)

        own_doc = await _make_linked_doc(db, c.id, driver.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"entity_type": "driver", "entity_id": driver.id},
        )

        assert resp.status_code == 200
        data = resp.json()
        items_by_id = {item["id"]: item for item in data["items"]}

        assert own_doc.id in items_by_id
        assert items_by_id[own_doc.id]["is_global"] is False

        assert global_doc.id in items_by_id
        global_item = items_by_id[global_doc.id]
        assert global_item["is_global"] is True
        assert global_item["global_source_entity_type"] == "carrier"
        assert global_item["document_type"] == "Global Drivers Document::Fleet Handbook"

    @pytest.mark.asyncio
    async def test_tractor_listing_includes_trucks_and_fleet_globals_only(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7100002"
        )
        tractor = Vehicle(client_id=c.id, unit_number="TRACTOR-1", type="tractor")
        await tractor.save(db)

        truck_doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            document_type="Global Trucks Document::IFTA",
            status=DocumentStatus.valid,
        )
        await truck_doc.save(db)

        fleet_doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            document_type="Global Fleet Document::Safety Policy",
            status=DocumentStatus.valid,
        )
        await fleet_doc.save(db)

        trailer_doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            document_type="Global Trailers Document::Inspection",
            status=DocumentStatus.valid,
        )
        await trailer_doc.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"entity_type": "vehicle", "entity_id": tractor.id},
        )

        assert resp.status_code == 200
        ids = {item["id"] for item in resp.json()["items"]}

        assert truck_doc.id in ids
        assert fleet_doc.id in ids
        assert trailer_doc.id not in ids

    @pytest.mark.asyncio
    async def test_carrier_own_listing_does_not_flag_is_global(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Viewing the Carrier Documents tab itself shows the global doc as a
        normal (non-flagged) carrier document — it IS the source, not a
        surfaced copy."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7100003"
        )
        global_doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            document_type="Global Trucks Document::IFTA",
            status=DocumentStatus.valid,
        )
        await global_doc.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"entity_type": "carrier", "entity_id": c.id},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        assert items[0]["id"] == global_doc.id
        assert items[0]["is_global"] is False

    @pytest.mark.asyncio
    async def test_global_doc_only_prepended_on_first_page_not_duplicated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """With more entity docs than fit on one page, the carrier global
        must appear on page 1 only — not duplicated onto page 2 (ENG-310
        review fix)."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7100004"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Paged",
            last_name="Test",
            status=DriverStatus.active,
        )
        await driver.save(db)

        global_doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            document_type="Global Drivers Document::Fleet Handbook",
            status=DocumentStatus.valid,
        )
        await global_doc.save(db)

        # Two of the driver's own docs so a size=1 page split has a page 2.
        own_doc_1 = await _make_linked_doc(db, c.id, driver.id)
        own_doc_2 = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type="Medical Card",
            status=DocumentStatus.valid,
        )
        await own_doc_2.save(db)

        resp_page1 = await client.get(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={
                "entity_type": "driver",
                "entity_id": driver.id,
                "size": 1,
                "page": 1,
            },
        )
        resp_page2 = await client.get(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={
                "entity_type": "driver",
                "entity_id": driver.id,
                "size": 1,
                "page": 2,
            },
        )

        assert resp_page1.status_code == 200
        assert resp_page2.status_code == 200
        page1 = resp_page1.json()
        page2 = resp_page2.json()

        page1_ids = [item["id"] for item in page1["items"]]
        page2_ids = [item["id"] for item in page2["items"]]

        # The global doc is surfaced once, on page 1 only.
        assert global_doc.id in page1_ids
        assert global_doc.id not in page2_ids
        # No item appears on both pages.
        assert set(page1_ids).isdisjoint(page2_ids)
        assert own_doc_1.id in page1_ids + page2_ids
        assert own_doc_2.id in page1_ids + page2_ids


class TestRequiredDocumentTypesEndpoint:
    """Test GET /api/v1/carriers/{client_id}/documents/required-types"""

    @pytest.mark.asyncio
    async def test_required_types_returns_global_defaults(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier with no settings predates baselines: it gets the legacy lists."""
        from fleetmule_core.constants.required_documents import (
            LEGACY_REQUIRED_DOCUMENTS,
        )

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="5000001"
        )

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/required-types",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data == LEGACY_REQUIRED_DOCUMENTS

    @pytest.mark.asyncio
    async def test_required_types_with_client_override(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Client with a driver override returns custom driver list; other keys fall back to globals."""
        from fleetmule_core.constants.required_documents import (
            LEGACY_REQUIRED_DOCUMENTS,
        )
        from sqlalchemy.orm.attributes import flag_modified

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="5000002"
        )

        # Set a custom driver doc list directly on the model
        c.settings = {
            "required_documents": {"driver": ["Custom Doc 1", "Custom Doc 2"]}
        }
        flag_modified(c, "settings")
        await c.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/required-types",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()

        # Driver should return the custom list
        assert data["driver"] == ["Custom Doc 1", "Custom Doc 2"]

        # All other entity types should fall back to global defaults
        assert data["vehicle"] == LEGACY_REQUIRED_DOCUMENTS["vehicle"]
        assert data["truck"] == LEGACY_REQUIRED_DOCUMENTS["truck"]
        assert data["trailer"] == LEGACY_REQUIRED_DOCUMENTS["trailer"]
        assert data["global_driver"] == []
        assert data["global_vehicle"] == []
        assert data["carrier"] == LEGACY_REQUIRED_DOCUMENTS["carrier"]
        # A candidate is a driver (ENG-947): one list for both.
        assert "candidate" not in data

    @pytest.mark.asyncio
    async def test_required_types_global_lists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Global driver/vehicle lists are returned alongside entity defaults."""
        from fleetmule_core.constants.required_documents import (
            LEGACY_REQUIRED_DOCUMENTS,
        )
        from sqlalchemy.orm.attributes import flag_modified

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="5000010"
        )
        c.settings = {
            "required_documents": {
                "global_driver": ["Fleet Handbook"],
                "global_vehicle": ["Fleet Permit"],
            }
        }
        flag_modified(c, "settings")
        await c.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/required-types",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["global_driver"] == ["Fleet Handbook"]
        assert data["global_vehicle"] == ["Fleet Permit"]
        assert data["driver"] == LEGACY_REQUIRED_DOCUMENTS["driver"]
        assert data["truck"] == LEGACY_REQUIRED_DOCUMENTS["truck"]

    @pytest.mark.asyncio
    async def test_required_types_legacy_vehicle_copies_to_truck_and_trailer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Legacy ``vehicle`` override is exposed on both truck and trailer keys."""
        from sqlalchemy.orm.attributes import flag_modified

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="5000011"
        )
        c.settings = {"required_documents": {"vehicle": ["Legacy Vehicle Doc"]}}
        flag_modified(c, "settings")
        await c.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/required-types",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["vehicle"] == ["Legacy Vehicle Doc"]
        assert data["truck"] == ["Legacy Vehicle Doc"]
        assert data["trailer"] == ["Legacy Vehicle Doc"]

    @pytest.mark.asyncio
    async def test_required_types_separate_truck_and_trailer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Truck and trailer lists can be configured independently."""
        from sqlalchemy.orm.attributes import flag_modified

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="5000012"
        )
        c.settings = {
            "required_documents": {
                "truck": ["Truck Insurance"],
                "trailer": ["Trailer Registration"],
            }
        }
        flag_modified(c, "settings")
        await c.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/required-types",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["truck"] == ["Truck Insurance"]
        assert data["trailer"] == ["Trailer Registration"]

    @pytest.mark.asyncio
    async def test_required_types_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth token returns 401."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="5000003"
        )

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/required-types",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_required_types_accessible_to_fleet_manager(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A fleet_manager (who lacks documents.view) can read required types.

        This endpoint has no permission gate — ``ClientDep`` carrier
        membership is sufficient.  Regression guard for the 403 bug fix.
        """
        from datetime import timedelta

        # Create a fleet_manager user with carrier membership
        user = User(
            email="fleet_mgr_reqtypes@example.com",
            first_name="Fleet",
            last_name="Manager",
            hashed_password=get_password_hash("pass123"),
            is_active=True,
        )
        await user.save(db)
        token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))

        carrier = Client(
            name="ReqTypes FM Co",
            usdot_number="5000004",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)

        # Assign fleet_manager carrier role (does NOT include documents.view)
        result = await db.exec(
            select(CarrierRole).where(CarrierRole.name == "fleet_manager")
        )
        role = result.one()
        db.add(
            UserCarrierRole(
                user_id=user.id,
                carrier_id=carrier.id,
                carrier_role_id=role.id,
            )
        )
        await db.commit()

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/documents/required-types",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        # Should return the default required document types
        assert "driver" in data
        assert isinstance(data["driver"], list)


# ---------------------------------------------------------------------------
# Compliance rescan dispatch on document lifecycle events
# (SUP-94 / SUP-55 / SUP-117 regression tests)
# ---------------------------------------------------------------------------
#
# Nothing previously re-ran the compliance alert scan after a document was
# created, updated, or deleted — so a document satisfying a required-doc
# check (or a deleted document that should now be "missing") left stale
# alerts active until some unrelated trigger (a CDL/compliance driver-field
# edit) or a manual "Generate Alerts" click ran a rescan. These tests assert
# that document create/upload/update/delete now dispatch an opportunistic
# background rescan for the owning carrier.


@pytest.mark.usefixtures("broker_dispatch_inline")
class TestDocumentComplianceRescanDispatch:
    """Document create/upload/update/delete dispatch a compliance rescan."""

    @pytest.mark.asyncio
    async def test_create_document_dispatches_compliance_rescan(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6100001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Jane",
            last_name="Doe",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        with patch(
            "src.workers.tasks.driver_post_save.run_compliance_scan"
        ) as mock_scan:
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={
                    "entity_type": "driver",
                    "entity_id": driver.id,
                    "document_type": "Medical Card",
                },
            )

        assert resp.status_code == 201
        mock_scan.delay.assert_called_once_with(c.id)

    @pytest.mark.asyncio
    async def test_update_document_dispatches_compliance_rescan(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6100002"
        )
        doc = await _make_unlinked_doc(db, c.id)

        with patch(
            "src.workers.tasks.driver_post_save.run_compliance_scan"
        ) as mock_scan:
            resp = await client.patch(
                f"/api/v1/carriers/{c.id}/documents/{doc.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"notes": "reviewed"},
            )

        assert resp.status_code == 200
        mock_scan.delay.assert_called_once_with(c.id)

    @pytest.mark.asyncio
    async def test_delete_document_dispatches_compliance_rescan(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Regression test for SUP-94: deleting a document must re-run the
        compliance scan so stale alerts tied to it get re-evaluated instead
        of remaining active indefinitely."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6100003"
        )
        doc = await _make_unlinked_doc(db, c.id)

        with patch(
            "src.workers.tasks.driver_post_save.run_compliance_scan"
        ) as mock_scan:
            resp = await client.delete(
                f"/api/v1/carriers/{c.id}/documents/{doc.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 204
        mock_scan.delay.assert_called_once_with(c.id)

    @pytest.mark.asyncio
    async def test_upload_document_dispatches_compliance_rescan(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /documents/upload (multipart) must also trigger the rescan."""
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6100004"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Upload",
            last_name="Rescan",
            status=DriverStatus.active,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with (
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.workers.tasks.driver_post_save.run_compliance_scan"
            ) as mock_scan,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("test.pdf", b"fakepdf", "application/pdf")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(driver.id),
                    "document_type": "Medical Card",
                },
            )

        assert resp.status_code == 201
        mock_scan.delay.assert_called_once_with(c.id)

    @pytest.mark.asyncio
    async def test_link_document_dispatches_compliance_rescan(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH /{document_id}/link must trigger the rescan (SUP-55): linking
        an unlinked document to a driver/vehicle/candidate/carrier can resolve
        that entity's "missing document" alert."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6100005"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Link",
            last_name="Rescan",
            status=DriverStatus.active,
        )
        await driver.save(db)

        doc = await _make_unlinked_doc(db, c.id, with_file=True)

        with patch(
            "src.workers.tasks.driver_post_save.run_compliance_scan"
        ) as mock_scan:
            resp = await client.patch(
                f"/api/v1/carriers/{c.id}/documents/{doc.id}/link",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"entity_type": "driver", "entity_id": driver.id},
            )

        assert resp.status_code == 200
        mock_scan.delay.assert_called_once_with(c.id)

    @pytest.mark.asyncio
    async def test_extract_rescans_after_the_document_is_dated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """ENG-928: an upload without ``use_ai`` is scanned while the new copy
        has no expiry, so the old copy keeps its alert. Extraction is what
        dates it, so the rescan has to follow extraction, not precede it."""
        from unittest.mock import AsyncMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6100006"
        )
        doc = await _make_unlinked_doc(db, c.id, with_file=True)
        order: list[str] = []

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=lambda *a, **k: order.append("extract")),
            ),
            patch(
                "src.workers.tasks.driver_post_save.run_compliance_scan"
            ) as mock_scan,
        ):
            mock_scan.delay.side_effect = lambda *a: order.append("scan")
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/{doc.id}/extract",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        mock_scan.delay.assert_called_once_with(c.id)
        assert order == ["extract", "scan"]


class TestHtmlDocumentUpload:
    """HTML driver documents (portal print-outs saved as .html).

    Accepted like any other document, but never handed back to the browser
    with an inline disposition — the stored bytes are the uploader's own
    markup.
    """

    _HTML = (
        b"<!DOCTYPE html><html><body><h1>Motor Vehicle Record</h1>"
        b"<script>alert(1)</script></body></html>"
    )

    @pytest.mark.asyncio
    async def test_upload_html_driver_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An .html upload is stored and typed text/html."""
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200001"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Html",
            last_name="Upload",
            status=DriverStatus.active,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with patch(
            "src.api.v1.endpoints.documents.get_s3_service", return_value=mock_s3
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("mvr_result.html", self._HTML, "text/html")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(driver.id),
                    "document_type": "MVR Report",
                },
            )

        assert resp.status_code == 201
        document_id = resp.json()["id"]

        file_record = (
            await db.exec(
                select(EntityDocumentFile).where(
                    EntityDocumentFile.document_id == document_id
                )
            )
        ).one()
        assert file_record.filename == "mvr_result.html"
        # The database keeps the true type — that is what drives previews.
        assert file_record.mime_type == "text/html"

        # The stored object does not: markup is written as inert text with an
        # attachment disposition pinned to it, so no URL minted for this key by
        # any code path can render the markup in a browser.
        upload_kwargs = mock_s3.upload_file.call_args.kwargs
        assert upload_kwargs["content_type"] == "text/plain; charset=utf-8"
        assert upload_kwargs["content_disposition"] == "attachment"
        assert upload_kwargs["file_content"] == self._HTML  # bytes untouched

    @pytest.mark.asyncio
    async def test_upload_html_sent_as_octet_stream_is_typed_html(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Markup is typed by its content, so a generic header can't smuggle
        HTML past the inline-disposition guard."""
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200002"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Sniff",
            last_name="Upload",
            status=DriverStatus.active,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with patch(
            "src.api.v1.endpoints.documents.get_s3_service", return_value=mock_s3
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("report.html", self._HTML, "application/octet-stream")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(driver.id),
                    "document_type": "Other",
                },
            )

        assert resp.status_code == 201
        assert (
            mock_s3.upload_file.call_args.kwargs["content_type"]
            == "text/plain; charset=utf-8"
        )
        assert (
            mock_s3.upload_file.call_args.kwargs["content_disposition"] == "attachment"
        )

    @pytest.mark.asyncio
    async def test_html_download_is_forced_to_attachment(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An inline download request for HTML is downgraded to attachment.

        Serving carrier-supplied markup inline from a presigned URL would be
        stored XSS.
        """
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200003"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Html",
            last_name="Download",
            status=DriverStatus.active,
        )
        await driver.save(db)

        doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type="MVR Report",
            status=DocumentStatus.pending_review,
        )
        await doc.save(db)
        file_record = EntityDocumentFile(
            document_id=doc.id,
            s3_key=f"clients/{c.id}/driver/{driver.id}/MVR Report/mvr.html",
            filename="mvr.html",
            mime_type="text/html",
            size_bytes=len(self._HTML),
        )
        await file_record.save(db)

        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = True
        mock_s3.get_presigned_download_url.return_value = "https://s3.test/signed"

        with patch(
            "src.api.v1.endpoints.documents.get_s3_service", return_value=mock_s3
        ):
            resp = await client.get(
                f"/api/v1/carriers/{c.id}/documents/{doc.id}/files/"
                f"{file_record.id}/download?disposition=inline",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert (
            mock_s3.get_presigned_download_url.call_args.kwargs["disposition"]
            == "attachment"
        )

    @pytest.mark.asyncio
    async def test_pdf_download_still_allows_inline(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The guard is markup-specific — PDFs still preview inline."""
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200004"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Pdf",
            last_name="Download",
            status=DriverStatus.active,
        )
        await driver.save(db)

        doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type="CDL",
            status=DocumentStatus.pending_review,
        )
        await doc.save(db)
        file_record = EntityDocumentFile(
            document_id=doc.id,
            s3_key=f"clients/{c.id}/driver/{driver.id}/CDL/cdl.pdf",
            filename="cdl.pdf",
            mime_type="application/pdf",
            size_bytes=10,
        )
        await file_record.save(db)

        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = True
        mock_s3.get_presigned_download_url.return_value = "https://s3.test/signed"

        with patch(
            "src.api.v1.endpoints.documents.get_s3_service", return_value=mock_s3
        ):
            resp = await client.get(
                f"/api/v1/carriers/{c.id}/documents/{doc.id}/files/"
                f"{file_record.id}/download?disposition=inline",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert (
            mock_s3.get_presigned_download_url.call_args.kwargs["disposition"]
            == "inline"
        )

    @pytest.mark.asyncio
    async def test_presign_accepts_html_content_type(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The presigned-upload allowlist covers HTML for entity documents."""
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200005"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Presign",
            last_name="Html",
            status=DriverStatus.active,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.generate_presigned_url.return_value = {
            "url": "https://s3.test/upload",
            "fields": {},
        }

        with patch(
            "src.api.v1.endpoints.documents.get_s3_service", return_value=mock_s3
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/presign",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={
                    "filename": "mvr_result.html",
                    "content_type": "text/html",
                    "entity_type": "driver",
                    "entity_id": driver.id,
                    "document_type": "MVR Report",
                },
            )

        assert resp.status_code == 200
        assert resp.json()["key"].endswith("mvr_result.html")

        # A client-driven upload can't be trusted to set safe headers, so the
        # policy signs them: inert type + attachment, both as conditions, so an
        # upload that rewrites them is rejected by S3 itself.
        presign_kwargs = mock_s3.generate_presigned_url.call_args.kwargs
        assert presign_kwargs["content_type"] == "text/plain; charset=utf-8"
        assert presign_kwargs["content_disposition"] == "attachment"

    @pytest.mark.asyncio
    async def test_pdf_upload_headers_are_unchanged(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-markup uploads keep their real type and no forced disposition."""
        from unittest.mock import MagicMock

        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="6200006"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Pdf",
            last_name="Upload",
            status=DriverStatus.active,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with patch(
            "src.api.v1.endpoints.documents.get_s3_service", return_value=mock_s3
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("cdl.pdf", b"%PDF-1.7 fake", "application/pdf")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(driver.id),
                    "document_type": "CDL",
                },
            )

        assert resp.status_code == 201
        upload_kwargs = mock_s3.upload_file.call_args.kwargs
        assert upload_kwargs["content_type"] == "application/pdf"
        assert upload_kwargs["content_disposition"] is None


# ---------------------------------------------------------------------------
# GET /counts  (ENG-640)
# ---------------------------------------------------------------------------


class TestDocumentCounts:
    """GET /api/v1/carriers/{client_id}/documents/counts

    Exists so "which drivers have documents" is one call. Without it the only
    way to answer is `list_documents` once per driver, which on a carrier with
    a couple of hundred drivers is a couple of hundred calls returning whole
    document rows — the sweep that spent a background run's whole token budget.
    """

    async def _driver(self, db: AsyncSession, client_id: int, name: str) -> Driver:
        d = Driver(
            client_id=client_id,
            first_name=name,
            last_name="Tester",
            status=DriverStatus.active,
        )
        await d.save(db)
        return d

    @pytest.mark.asyncio
    async def test_counts_one_row_per_entity_with_documents(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100001"
        )
        has_two = await self._driver(db, c.id, "Ada")
        has_one = await self._driver(db, c.id, "Grace")
        await self._driver(db, c.id, "Nobody")  # no documents at all

        await _make_linked_doc(db, c.id, has_two.id)
        await _make_linked_doc(db, c.id, has_two.id)
        await _make_linked_doc(db, c.id, has_one.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        # The aggregate answer the caller came for, available from page 1
        # without reading a single document row.
        assert data["total"] == 2
        by_id = {r["entity_id"]: r for r in data["items"]}
        assert by_id[has_two.id]["document_count"] == 2
        assert by_id[has_one.id]["document_count"] == 1
        # A driver with no documents is absent rather than present with zero.
        assert len(data["items"]) == 2

    @pytest.mark.asyncio
    async def test_rows_name_the_entity(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Without the name the answer is a page of ids, and resolving those
        means paging the drivers list too — the call this replaces."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100002"
        )
        driver = await self._driver(db, c.id, "Ada")
        await _make_linked_doc(db, c.id, driver.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["items"][0]["entity_name"] == "Ada Tester"

    @pytest.mark.asyncio
    async def test_file_count_is_separate_from_document_count(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100003"
        )
        driver = await self._driver(db, c.id, "Ada")
        doc = await _make_linked_doc(db, c.id, driver.id)
        for n in range(3):
            f = EntityDocumentFile(
                document_id=doc.id,
                s3_key=f"clients/{c.id}/d/{doc.id}/{n}.pdf",
                filename=f"{n}.pdf",
                mime_type="application/pdf",
                size_bytes=10,
            )
            await f.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        row = data["items"][0]
        # The join must not multiply the document count by its files.
        assert row["document_count"] == 1
        assert row["file_count"] == 3
        # Nor the total: it counts entities, and this is the shape that would
        # quietly turn one driver into three. The number is reported to the
        # user as "N drivers have documents", so a total counting joined rows
        # is a wrong answer delivered confidently rather than a visible error.
        assert data["total"] == 1

    @pytest.mark.asyncio
    async def test_has_files_excludes_documents_with_no_file(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """ "Has at least one file in their docs" is the stricter reading, and
        it is the question that prompted this endpoint."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100004"
        )
        with_file = await self._driver(db, c.id, "Ada")
        without = await self._driver(db, c.id, "Grace")

        doc = await _make_linked_doc(db, c.id, with_file.id)
        f = EntityDocumentFile(
            document_id=doc.id,
            s3_key=f"clients/{c.id}/d/{doc.id}/a.pdf",
            filename="a.pdf",
            mime_type="application/pdf",
            size_bytes=10,
        )
        await f.save(db)
        await _make_linked_doc(db, c.id, without.id)  # row, but no file

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver", "has_files": "true"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["items"][0]["entity_id"] == with_file.id

    @pytest.mark.asyncio
    async def test_another_carriers_documents_are_not_counted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100005"
        )
        other = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100006"
        )
        mine = await self._driver(db, c.id, "Ada")
        theirs = await self._driver(db, other.id, "Grace")
        await _make_linked_doc(db, c.id, mine.id)
        await _make_linked_doc(db, other.id, theirs.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["items"][0]["entity_id"] == mine.id

    @pytest.mark.asyncio
    async def test_a_document_pointing_at_another_carriers_driver_is_nameless(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``entity_id`` is polymorphic with no foreign key, so a row pointing
        outside the carrier is a shape the schema permits. It must not
        resolve to a name the caller is not entitled to see."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100007"
        )
        other = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100008"
        )
        foreign = await self._driver(db, other.id, "Grace")
        await _make_linked_doc(db, c.id, foreign.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        row = resp.json()["items"][0]
        assert row["entity_id"] == foreign.id
        assert row["entity_name"] is None

    @pytest.mark.asyncio
    async def test_unlinked_documents_are_not_a_row(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100009"
        )
        await _make_unlinked_doc(db, c.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["total"] == 0

    @pytest.mark.asyncio
    async def test_vehicles_are_named_by_unit_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100010"
        )
        v = Vehicle(client_id=c.id, unit_number="TRK-42")
        await v.save(db)
        doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.vehicle,
            entity_id=v.id,
            document_type="Registration",
            status=DocumentStatus.valid,
        )
        await doc.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "vehicle"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["items"][0]["entity_name"] == "TRK-42"

    @pytest.mark.asyncio
    async def test_counts_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        c = await _make_client_with_membership(db, test_user, usdot="2100011")

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_an_unknown_entity_type_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Refused in the schema rather than silently returning nothing — an
        empty page reads to a model as "nobody has documents"."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100012"
        )

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "spaceship"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_has_files_keeps_the_entitys_full_document_count(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``has_files`` narrows which entities appear, not which of their
        documents are counted — the docstring promises exactly that, and a
        reader who assumed otherwise would misreport the tally."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100013"
        )
        driver = await self._driver(db, c.id, "Ada")
        with_file = await _make_linked_doc(db, c.id, driver.id)
        await _make_linked_doc(db, c.id, driver.id)  # same driver, no file
        f = EntityDocumentFile(
            document_id=with_file.id,
            s3_key=f"clients/{c.id}/d/{with_file.id}/a.pdf",
            filename="a.pdf",
            mime_type="application/pdf",
            size_bytes=10,
        )
        await f.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver", "has_files": "true"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        row = resp.json()["items"][0]
        assert row["document_count"] == 2
        assert row["file_count"] == 1

    @pytest.mark.asyncio
    async def test_candidates_are_counted_and_named_like_drivers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A candidate is a Driver row in an earlier lifecycle stage, and its
        documents are filed as a driver's (ENG-947): the driver rollup counts
        and names it, and the old ``candidate`` spelling still asks for the
        same rollup."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100014"
        )
        cand = Driver(
            client_id=c.id,
            first_name="Nova",
            last_name="Applicant",
            status=DriverStatus.screening,
        )
        await cand.save(db)
        doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.driver,
            entity_id=cand.id,
            document_type="Pre-employment verification",
            status=DocumentStatus.valid,
        )
        await doc.save(db)

        for asked_as in ("driver", "candidate"):
            resp = await client.get(
                f"/api/v1/carriers/{c.id}/documents/counts",
                params={"entity_type": asked_as},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

            assert resp.status_code == 200, asked_as
            data = resp.json()
            assert data["total"] == 1, asked_as
            assert data["items"][0]["entity_name"] == "Nova Applicant", asked_as

    @pytest.mark.asyncio
    async def test_total_answers_how_many_without_paging_the_rows(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The agent prompt tells the model to answer "how many" from page 1's
        `total` and not to page for it. That is the whole reason this call
        replaces a per-driver sweep, so it has to hold when the matching set
        is larger than one page — the reported carrier had 195 drivers.
        """
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100015"
        )
        with_files = 30
        for n in range(with_files):
            d = await self._driver(db, c.id, f"Has{n}")
            doc = await _make_linked_doc(db, c.id, d.id)
            f = EntityDocumentFile(
                document_id=doc.id,
                s3_key=f"clients/{c.id}/d/{doc.id}/a.pdf",
                filename="a.pdf",
                mime_type="application/pdf",
                size_bytes=10,
            )
            await f.save(db)
        # Noise the answer must exclude: a document row carrying no file, and
        # a driver with nothing at all.
        no_file = await self._driver(db, c.id, "NoFile")
        await _make_linked_doc(db, c.id, no_file.id)
        await self._driver(db, c.id, "Nothing")

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver", "has_files": "true", "size": 10},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        # One page of rows, but the count is complete on it.
        assert len(data["items"]) == 10
        assert data["total"] == with_files
        assert data["pages"] == 3

    @pytest.mark.asyncio
    async def test_the_carrier_itself_is_one_named_row(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """`carrier` is the one entity type whose name needs no lookup — the
        row is the carrier the caller is already scoped to. It is also the
        only branch keyed on an id rather than a query, so a carrier-typed
        document filed against some other carrier's id must not borrow this
        carrier's name."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100016"
        )
        for document_type in ("MC Authority", "Operating Authority"):
            doc = EntityDocument(
                client_id=c.id,
                entity_type=EntityType.carrier,
                entity_id=c.id,
                document_type=document_type,
                status=DocumentStatus.valid,
            )
            await doc.save(db)
        stray = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id + 9999,
            document_type="MC Authority",
            status=DocumentStatus.valid,
        )
        await stray.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "carrier"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        by_id = {r["entity_id"]: r for r in data["items"]}
        assert by_id[c.id]["entity_name"] == c.name
        assert by_id[c.id]["document_count"] == 2
        # Counted, because the document is this carrier's; nameless, because
        # the id it points at is not.
        assert by_id[c.id + 9999]["entity_name"] is None

    @pytest.mark.asyncio
    async def test_an_inspection_is_counted_but_never_named(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The first of the three reasons a name comes back null: the type has
        no display name at all. The tally still has to be right — a nameless
        row is a real answer, not a lookup that failed."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100017"
        )
        doc = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.inspection,
            entity_id=4242,
            document_type="Roadside inspection report",
            status=DocumentStatus.valid,
        )
        await doc.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "inspection"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        row = data["items"][0]
        assert row["entity_id"] == 4242
        assert row["document_count"] == 1
        assert row["entity_name"] is None

    @pytest.mark.asyncio
    async def test_a_blank_name_comes_back_null_not_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """`first_name` and `last_name` are non-nullable but not non-empty, so
        a blank row would join to `""` — a fourth `entity_name` state on top
        of the three the tool description promises, and the one a model
        reports as "named, with an empty name" rather than as a name it could
        not get. Null is the state that already has a meaning."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="2100018"
        )
        blank = Driver(
            client_id=c.id,
            first_name="",
            last_name="",
            status=DriverStatus.active,
        )
        await blank.save(db)
        await _make_linked_doc(db, c.id, blank.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/counts",
            params={"entity_type": "driver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        row = resp.json()["items"][0]
        assert row["entity_id"] == blank.id
        assert row["document_count"] == 1
        assert row["entity_name"] is None


class TestDocumentCountsDoesNotWidenFleetVisibility:
    """A unit number is `fleet.view` data; this route is gated on
    `documents.view`, and the two are not the same set.

    `recruiter` and `driver_ops` hold `documents.view` without `fleet.view`,
    so returning the name unconditionally would hand them fleet identity that
    `list_vehicles` refuses them. Driver names are deliberately not treated
    this way — `list_drivers` carries no permission gate, so withholding one
    here would protect nothing.
    """

    async def _user_with_role(
        self, db: AsyncSession, carrier: Client, role_name: str, email: str
    ) -> str:
        from datetime import timedelta

        user = User(
            email=email,
            first_name="Role",
            last_name="Tester",
            hashed_password=get_password_hash("pass123"),
            is_active=True,
        )
        await user.save(db)
        result = await db.exec(select(CarrierRole).where(CarrierRole.name == role_name))
        role = result.one()
        db.add(
            UserCarrierRole(
                user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
            )
        )
        await db.commit()
        return create_access_token(subject=user.id, expires_delta=timedelta(hours=1))

    async def _carrier_with_documented_vehicle(
        self, db: AsyncSession, usdot: str
    ) -> Client:
        carrier = Client(
            name="Counts FleetVis Co",
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        v = Vehicle(client_id=carrier.id, unit_number="TRK-SECRET")
        await v.save(db)
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=v.id,
            document_type="Registration",
            status=DocumentStatus.valid,
        )
        await doc.save(db)
        return carrier

    @pytest.mark.asyncio
    async def test_a_role_without_fleet_view_gets_counts_but_no_unit_number(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await self._carrier_with_documented_vehicle(db, "2100020")
        token = await self._user_with_role(
            db, carrier, "recruiter", "recruiter_counts@example.com"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/documents/counts",
            params={"entity_type": "vehicle"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        row = resp.json()["items"][0]
        # The tally is documents.view data and is still answered.
        assert row["document_count"] == 1
        # The identity is not.
        assert row["entity_name"] is None

    @pytest.mark.asyncio
    async def test_a_role_with_fleet_view_still_gets_the_unit_number(
        self, client: AsyncClient, db: AsyncSession
    ):
        """The other direction: the gate must not cost the name to a caller
        who is entitled to it, or the rollup stops answering "which vehicle"."""
        carrier = await self._carrier_with_documented_vehicle(db, "2100021")
        token = await self._user_with_role(
            db, carrier, "carrier_owner", "owner_counts@example.com"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/documents/counts",
            params={"entity_type": "vehicle"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["items"][0]["entity_name"] == "TRK-SECRET"

    @pytest.mark.asyncio
    async def test_a_type_the_carrier_uses_but_this_record_lacks_lists_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filed on another unit, so known to the carrier: "none on file", not
        "not a known document type" (SR-16 set out to remove that confusion)."""
        from fleetmule_core.constants import required_documents

        if not hasattr(required_documents, "stored_types_for_request"):
            pytest.skip("fleetmule-core pin predates SR-16")
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7100010"
        )
        with_doc = Vehicle(client_id=c.id, unit_number="0080", type="tractor")
        without = Vehicle(client_id=c.id, unit_number="0081", type="tractor")
        await with_doc.save(db)
        await without.save(db)
        filed = EntityDocument(
            client_id=c.id,
            entity_type=EntityType.vehicle,
            entity_id=with_doc.id,
            document_type="Dealer Warranty Letter",
            status=DocumentStatus.valid,
        )
        await filed.save(db)
        headers = {"Authorization": f"Bearer {admin_token}"}

        async def _list(vehicle_id: int, document_type: str):
            return await client.get(
                f"/api/v1/carriers/{c.id}/documents/",
                headers=headers,
                params={
                    "entity_type": "vehicle",
                    "entity_id": vehicle_id,
                    "document_type": document_type,
                },
            )

        empty = await _list(without.id, "Dealer Warranty Letter")
        assert empty.status_code == 200, empty.text
        assert empty.json()["items"] == []
        assert empty.json()["total"] == 0

        # The entity filter still applies where the copy exists.
        found = await _list(with_doc.id, "dealer warranty letter")
        assert found.status_code == 200
        assert [i["id"] for i in found.json()["items"]] == [filed.id]

        # A type nobody has, and no slot names, is still a 422.
        unknown = await _list(without.id, "Totally Made Up Paper")
        assert unknown.status_code == 422
        assert "not a known document type" in unknown.json()["detail"]


# ---------------------------------------------------------------------------
# B7-01: a file attached through POST /{id}/files must be the carrier's own,
# and not another document's
# ---------------------------------------------------------------------------


def _key_store_s3():
    """An S3 stand-in that keeps what it is given, by key.

    ``upload_file`` overwrites, as S3 does, so a test can tell whether two
    uploads landed on one object; a download URL names its key so the test can
    read back which bytes that URL would serve.
    """
    from unittest.mock import MagicMock

    objects: dict[str, bytes] = {}
    s3 = MagicMock()

    def _upload(file_content=None, object_name=None, *args, **kwargs):
        objects[object_name] = file_content
        return True

    s3.upload_file.side_effect = _upload
    s3.object_exists.side_effect = lambda key: key in objects
    s3.get_presigned_download_url.side_effect = lambda key, **kwargs: (
        f"https://s3.test/{key}"
    )
    s3.generate_presigned_url.side_effect = lambda object_name, **kwargs: {
        "url": "https://s3.test/upload",
        "fields": {"key": object_name},
    }
    s3.objects = objects
    return s3


class TestCreateDocumentFileKeyOwnership:
    """POST /documents/{id}/files records a client-supplied key. The bucket is
    shared by every carrier, so a key the carrier did not write must not be
    attachable, or the download route presigns another tenant's bytes."""

    @staticmethod
    def _file_body(s3_key: str) -> dict:
        return {
            "s3_key": s3_key,
            "filename": "a.pdf",
            "mime_type": "application/pdf",
            "size_bytes": 10,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "foreign",
        [
            "clients/{other}/driver/1/CDL/x.pdf",
            "clients/{mine}0/driver/1/CDL/x.pdf",
            "esign/agreements/0b7c/signed.pdf",
            "permits/{other}/5/6/permit.pdf",
            "mcp-uploads/abc",
            # Inside the carrier, but not this document's entity: a deleted
            # document's key, or another driver's or truck's upload.
            "clients/{mine}/driver/2/CDL/x.pdf",
            "clients/{mine}/driver/10/CDL/x.pdf",
            "clients/{mine}/vehicle/1/Permit/x.pdf",
            "clients/{mine}/unlinked/1/file.pdf",
        ],
    )
    async def test_key_outside_the_carriers_prefix_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        foreign: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7300001"
        )
        doc = await _make_linked_doc(db, c.id, entity_id=1)
        key = foreign.format(mine=c.id, other=c.id + 1)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}/files",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=self._file_body(key),
        )

        assert resp.status_code == 422, resp.text
        assert "storage key" in resp.json()["detail"]
        rows = (
            await db.exec(
                select(EntityDocumentFile).where(EntityDocumentFile.s3_key == key)
            )
        ).all()
        assert rows == []

    @pytest.mark.asyncio
    async def test_key_of_another_document_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Same carrier, but another document's bytes: re-pointing a second
        record at them would let either one's later change reach the other."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7300002"
        )
        owner = await _make_linked_doc(db, c.id, entity_id=1)
        taken = f"clients/{c.id}/driver/1/CDL/abc/file.pdf"
        await EntityDocumentFile(
            document_id=owner.id,
            s3_key=taken,
            filename="file.pdf",
            mime_type="application/pdf",
            size_bytes=10,
        ).save(db)
        other = await _make_linked_doc(db, c.id, entity_id=1)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/{other.id}/files",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=self._file_body(taken),
        )

        assert resp.status_code == 409, resp.text
        assert "already" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_own_presigned_key_is_accepted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The presign route is the producer this route exists for."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7300003"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Pre",
            last_name="Sign",
            status=DriverStatus.active,
        )
        await driver.save(db)
        doc = await _make_linked_doc(db, c.id, entity_id=driver.id)
        headers = {"Authorization": f"Bearer {admin_token}"}

        with patch(
            "src.api.v1.endpoints.documents.get_s3_service",
            return_value=_key_store_s3(),
        ):
            presign = await client.post(
                f"/api/v1/carriers/{c.id}/documents/presign",
                headers=headers,
                json={
                    "filename": "cdl.pdf",
                    "content_type": "application/pdf",
                    "entity_type": "driver",
                    "entity_id": driver.id,
                    "document_type": "CDL",
                },
            )
        assert presign.status_code == 200, presign.text
        key = presign.json()["key"]

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}/files",
            headers=headers,
            json=self._file_body(key),
        )

        assert resp.status_code == 201, resp.text
        assert resp.json()["s3_key"] == key


# ---------------------------------------------------------------------------
# B7-02: one upload, one object — a repeated filename must not overwrite the
# earlier document's bytes
# ---------------------------------------------------------------------------


class TestUploadKeysAreUniquePerUpload:
    @pytest.mark.asyncio
    async def test_same_name_twice_keeps_the_first_documents_bytes(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7300004"
        )
        driver = Driver(
            client_id=c.id,
            first_name="Same",
            last_name="Name",
            status=DriverStatus.active,
        )
        await driver.save(db)
        headers = {"Authorization": f"Bearer {admin_token}"}
        s3 = _key_store_s3()

        async def _upload(content: bytes):
            return await client.post(
                f"/api/v1/carriers/{c.id}/documents/upload",
                headers=headers,
                files={"file": ("cdl.pdf", content, "application/pdf")},
                data={
                    "entity_type": "driver",
                    "entity_id": str(driver.id),
                    "document_type": "CDL Front",
                },
            )

        with patch("src.api.v1.endpoints.documents.get_s3_service", return_value=s3):
            first = await _upload(b"%PDF-1.4 first")
            second = await _upload(b"%PDF-1.4 second, longer")
            assert first.status_code == 201, first.text
            assert second.status_code == 201, second.text

            first_file = first.json()["files"][0]
            second_file = second.json()["files"][0]
            assert first_file["s3_key"] != second_file["s3_key"]
            # The original name is still the last segment of each key.
            assert first_file["s3_key"].endswith("/cdl.pdf")
            assert second_file["s3_key"].endswith("/cdl.pdf")
            assert first_file["s3_key"].startswith(
                f"clients/{c.id}/driver/{driver.id}/"
            )

            dl = await client.get(
                f"/api/v1/carriers/{c.id}/documents/{first.json()['id']}"
                f"/files/{first_file['id']}/download",
                headers=headers,
            )
        assert dl.status_code == 200, dl.text
        from urllib.parse import unquote

        served_key = unquote(dl.json()["url"].removeprefix("https://s3.test/"))
        assert s3.objects[served_key] == b"%PDF-1.4 first"

    @pytest.mark.asyncio
    async def test_presign_mints_a_distinct_key_per_call(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7300005"
        )
        body = {
            "filename": "cdl.pdf",
            "content_type": "application/pdf",
            "entity_type": "driver",
            "entity_id": 1,
            "document_type": "CDL",
        }
        with patch(
            "src.api.v1.endpoints.documents.get_s3_service",
            return_value=_key_store_s3(),
        ):
            keys = [
                (
                    await client.post(
                        f"/api/v1/carriers/{c.id}/documents/presign",
                        headers={"Authorization": f"Bearer {admin_token}"},
                        json=body,
                    )
                ).json()["key"]
                for _ in range(2)
            ]

        assert keys[0] != keys[1]
        assert all(k.startswith(f"clients/{c.id}/driver/1/CDL/") for k in keys)
        assert all(k.endswith("/cdl.pdf") for k in keys)


# ---------------------------------------------------------------------------
# B7-03: deleting a document is gated on documents.delete, not documents.upload
# ---------------------------------------------------------------------------


class TestDeleteDocumentPermission:
    @staticmethod
    async def _member(
        db: AsyncSession, carrier: Client, role: str, email: str, actor: User
    ) -> str:
        from fleetmule_core.rbac.carrier_role_service import assign_carrier_role

        user = User(
            email=email,
            first_name="Role",
            last_name="Tester",
            hashed_password=get_password_hash("x"),
            is_active=True,
        )
        await user.save(db)
        await UserClientMembership(
            user_id=user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await assign_carrier_role(
            db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
        )
        return create_access_token(subject=str(user.id))

    @pytest.mark.asyncio
    async def test_recruiter_cannot_delete(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        """Recruiter holds documents.upload but not documents.delete."""
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7300006"
        )
        token = await self._member(
            db, c, "recruiter", "b703-rec@example.com", admin_user
        )
        doc = await _make_unlinked_doc(db, c.id)

        resp = await client.delete(
            f"/api/v1/carriers/{c.id}/documents/{doc.id}",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 403, resp.text
        assert await EntityDocument.find(db, doc.id) is not None

    @pytest.mark.asyncio
    async def test_driver_ops_can_delete(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        c = await _make_client_with_carrier_owner_access(
            db, admin_user, usdot="7300007"
        )
        token = await self._member(
            db, c, "driver_ops", "b703-ops@example.com", admin_user
        )
        doc = await _make_unlinked_doc(db, c.id)

        with patch("src.workers.tasks.driver_post_save.run_compliance_scan"):
            resp = await client.delete(
                f"/api/v1/carriers/{c.id}/documents/{doc.id}",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert resp.status_code == 204, resp.text
