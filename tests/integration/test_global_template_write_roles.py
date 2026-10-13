"""Only platform admins write the global template library (ENG-999).

Every global e-sign and document-template route was gated on
``system.audit.view``, which ``manager`` also holds, so a grandfathered
manager could create, edit, lock or archive the templates carriers import.
Writes are now ``admin``/``super_admin`` only; reads are unchanged.
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.document_template import (
    DocumentTemplate,
    DocumentTemplateCategory,
    DocumentTemplateStatus,
)
from fleetmule_core.models.esign import EsignStatus, EsignTemplate
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _global_esign_template(db: AsyncSession) -> EsignTemplate:
    template = EsignTemplate(
        name="Library W-9",
        client_id=None,
        is_global=True,
        status=EsignStatus.active,
        content_html="<p>{{name}}</p>",
    )
    await template.save(db)
    return template


async def _document_template(db: AsyncSession) -> DocumentTemplate:
    template = DocumentTemplate(
        name="Library lease",
        category=DocumentTemplateCategory.owner_operator_lease,
        s3_key="templates/library-lease.docx",
        status=DocumentTemplateStatus.active,
    )
    await template.save(db)
    return template


@pytest.fixture
async def manager_token(db: AsyncSession) -> str:
    manager = User(
        email="library-manager@example.com",
        first_name="Grandfathered",
        last_name="Manager",
        hashed_password=get_password_hash("Manager-pass-1"),
        role=SystemRoleEnum.manager,
        is_active=True,
    )
    await manager.save(db)
    return create_access_token(subject=manager.id, expires_delta=timedelta(hours=1))


class TestManagerCannotWriteTheLibrary:
    @pytest.mark.asyncio
    async def test_esign_writes_are_refused_and_change_nothing(
        self, client: AsyncClient, db: AsyncSession, manager_token: str
    ):
        template = await _global_esign_template(db)
        template_id = template.id
        writes = [
            ("POST", "/api/v1/esign/global-templates", {"name": "Rogue"}),
            (
                "PATCH",
                f"/api/v1/esign/global-templates/{template_id}",
                {"name": "Renamed"},
            ),
            ("DELETE", f"/api/v1/esign/global-templates/{template_id}", None),
            ("POST", f"/api/v1/esign/global-templates/{template_id}/lock", None),
            ("POST", f"/api/v1/esign/global-templates/{template_id}/copy", None),
            (
                "POST",
                "/api/v1/esign/global-templates/pdf-pages",
                {
                    "s3_key": "esign/templates/global/x/form.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            ),
            (
                "POST",
                "/api/v1/esign/ai-detect-overlay",
                {"s3_key": "esign/templates/global/x/form.pdf"},
            ),
        ]
        for method, path, body in writes:
            resp = await client.request(
                method, path, json=body, headers=_auth(manager_token)
            )
            assert resp.status_code == 403, (method, path, resp.text)

        upload = await client.post(
            "/api/v1/esign/global-templates/upload",
            files={"file": ("form.pdf", b"%PDF-1.4", "application/pdf")},
            headers=_auth(manager_token),
        )
        assert upload.status_code == 403

        await db.refresh(template)
        assert template.name == "Library W-9"
        assert template.status == EsignStatus.active
        assert template.locked_at is None

    @pytest.mark.asyncio
    async def test_document_template_writes_are_refused(
        self, client: AsyncClient, db: AsyncSession, manager_token: str
    ):
        template = await _document_template(db)
        template_id = template.id

        patched = await client.patch(
            f"/api/v1/document-templates/{template_id}",
            json={"name": "Renamed"},
            headers=_auth(manager_token),
        )
        archived = await client.delete(
            f"/api/v1/document-templates/{template_id}",
            headers=_auth(manager_token),
        )
        uploaded = await client.post(
            "/api/v1/document-templates/",
            data={"name": "Rogue", "category": "employment"},
            files={"file": ("rogue.docx", b"PK", "application/octet-stream")},
            headers=_auth(manager_token),
        )
        assert [patched.status_code, archived.status_code, uploaded.status_code] == [
            403,
            403,
            403,
        ]

        await db.refresh(template)
        assert template.name == "Library lease"
        assert template.status == DocumentTemplateStatus.active

    @pytest.mark.asyncio
    async def test_reads_are_unchanged(
        self, client: AsyncClient, db: AsyncSession, manager_token: str
    ):
        esign = await _global_esign_template(db)
        document = await _document_template(db)

        listed = await client.get(
            "/api/v1/esign/global-templates", headers=_auth(manager_token)
        )
        one = await client.get(
            f"/api/v1/document-templates/{document.id}", headers=_auth(manager_token)
        )
        assert listed.status_code == 200
        assert [t["id"] for t in listed.json()] == [esign.id]
        assert one.status_code == 200


class TestAdminsStillWriteTheLibrary:
    @pytest.mark.asyncio
    async def test_admin_creates_and_edits_an_esign_template(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        created = await client.post(
            "/api/v1/esign/global-templates",
            json={"name": "New library form", "content_html": "<p>x</p>"},
            headers=_auth(admin_token),
        )
        assert created.status_code == 201
        edited = await client.patch(
            f"/api/v1/esign/global-templates/{created.json()['id']}",
            json={"name": "Edited library form"},
            headers=_auth(admin_token),
        )
        assert edited.status_code == 200
        assert edited.json()["name"] == "Edited library form"

    @pytest.mark.asyncio
    async def test_super_admin_archives_a_document_template(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        template = await _document_template(db)
        resp = await client.delete(
            f"/api/v1/document-templates/{template.id}",
            headers=_auth(super_admin_token),
        )
        assert resp.status_code == 204
        await db.refresh(template)
        assert template.status == DocumentTemplateStatus.archived
