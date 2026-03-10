"""
Integration tests for the candidate advance endpoint.
"""

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.client import Client, UserClientMembership
from src.db.models.document import DocumentStatus, EntityDocument, EntityType
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.user import User


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="Candidate Test Client",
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


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "Candidate",
    last_name: str = "Driver",
    lifecycle_stage: LifecycleStage = LifecycleStage.lead,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        lifecycle_stage=lifecycle_stage,
    )
    await driver.save(db)
    return driver


async def _make_candidate_document(
    db: AsyncSession,
    client_id: int,
    candidate_id: int,
    *,
    doc_type: str = "CDL",
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.candidate,
        entity_id=candidate_id,
        document_type=doc_type,
        status=DocumentStatus.pending_review,
    )
    await doc.save(db)
    return doc


# ---------------------------------------------------------------------------
# POST /{candidate_id}/advance
# ---------------------------------------------------------------------------


class TestAdvanceCandidateStage:
    """Test POST /api/v1/clients/{client_id}/candidates/{candidate_id}/advance"""

    @pytest.mark.asyncio
    async def test_advance_to_active_migrates_candidate_documents_to_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """
        When a candidate is advanced to 'active', all documents stored with
        entity_type='candidate' must be updated to entity_type='driver' so
        they remain visible on the driver detail page.
        """
        c = await _make_client_with_membership(db, admin_user, usdot="CA100001")
        candidate = await _make_candidate(
            db, c.id, first_name="Jane", last_name="Doe"
        )
        doc = await _make_candidate_document(db, c.id, candidate.id, doc_type="CDL")

        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate.id}/advance",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"stage": "active"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["lifecycle_stage"] == "active"

        # Verify document entity_type was migrated in the DB
        result = await db.execute(
            select(EntityDocument).where(EntityDocument.id == doc.id)
        )
        updated_doc = result.scalar_one()
        assert updated_doc.entity_type == EntityType.driver

    @pytest.mark.asyncio
    async def test_advance_to_active_document_retrievable_as_driver_entity(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """
        After advancing to 'active', the document must be retrievable via the
        documents list endpoint when filtering by entity_type='driver'.
        """
        c = await _make_client_with_membership(db, admin_user, usdot="CA100002")
        candidate = await _make_candidate(
            db, c.id, first_name="Bob", last_name="Smith"
        )
        doc = await _make_candidate_document(
            db, c.id, candidate.id, doc_type="Medical Card"
        )

        # Advance to active
        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate.id}/advance",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"stage": "active"},
        )
        assert resp.status_code == 200

        # Query documents with entity_type=driver and entity_id=candidate.id
        list_resp = await client.get(
            f"/api/v1/clients/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"entity_type": "driver", "entity_id": candidate.id},
        )
        assert list_resp.status_code == 200
        docs = list_resp.json()
        doc_ids = [d["id"] for d in docs]
        assert doc.id in doc_ids

    @pytest.mark.asyncio
    async def test_advance_to_non_active_stage_does_not_migrate_documents(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """
        Advancing to a stage other than 'active' (e.g. 'screened') must NOT
        alter the entity_type of existing candidate documents.
        """
        c = await _make_client_with_membership(db, admin_user, usdot="CA100003")
        candidate = await _make_candidate(
            db, c.id, first_name="Alice", last_name="Jones"
        )
        doc = await _make_candidate_document(db, c.id, candidate.id, doc_type="CDL")

        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate.id}/advance",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"stage": "screening"},
        )
        assert resp.status_code == 200

        # Document entity_type must remain 'candidate'
        result = await db.execute(
            select(EntityDocument).where(EntityDocument.id == doc.id)
        )
        unchanged_doc = result.scalar_one()
        assert unchanged_doc.entity_type == EntityType.candidate

    @pytest.mark.asyncio
    async def test_advance_to_active_only_migrates_matching_candidate_documents(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """
        The migration must be scoped to the specific candidate being advanced.
        Documents belonging to a different candidate must not be affected.
        """
        c = await _make_client_with_membership(db, admin_user, usdot="CA100004")

        candidate_a = await _make_candidate(
            db, c.id, first_name="Target", last_name="Candidate"
        )
        candidate_b = await _make_candidate(
            db, c.id, first_name="Other", last_name="Candidate"
        )

        doc_a = await _make_candidate_document(
            db, c.id, candidate_a.id, doc_type="CDL"
        )
        doc_b = await _make_candidate_document(
            db, c.id, candidate_b.id, doc_type="CDL"
        )

        # Advance only candidate_a
        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate_a.id}/advance",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"stage": "active"},
        )
        assert resp.status_code == 200

        # doc_a should be migrated to driver
        result_a = await db.execute(
            select(EntityDocument).where(EntityDocument.id == doc_a.id)
        )
        assert result_a.scalar_one().entity_type == EntityType.driver

        # doc_b must remain as candidate
        result_b = await db.execute(
            select(EntityDocument).where(EntityDocument.id == doc_b.id)
        )
        assert result_b.scalar_one().entity_type == EntityType.candidate
