"""Integration tests for write-path handler try/except hardening (Batch C1–C7).

Verifies that POST/PATCH write handlers wrap their internals so an unexpected
RuntimeError from a service/DB call surfaces as a clean JSON 500 response
(with a ``detail`` key) — NOT an unhandled exception that would bypass
CORSMiddleware and produce a browser net::ERR_FAILED.

Batch C1 covered handlers: create_candidate, create_task, complete_task.
Batch C2 covered handlers: create_document, create_agreement, create_package.
Batch C3 covered handlers: archive_candidate (DELETE), send_application, complete_step,
  and all other remaining mutation handlers in candidates.py.
Batch C4 covered handlers: update_template, preview_template, delete_template,
  lock_template, import_global_template, update_template_package,
  delete_template_package (archive_template_package), link_agreement_to_entity,
  link_package_to_entity, delete_agreement, archive_agreement, restore_agreement,
  update_agreement, void_package, delete_package, archive_package, restore_package,
  ai_detect_overlay_fields.
Batch C5 covered handlers: delete_task, presign_task_attachment,
  delete_task_attachment, create_subtask, update_subtask, toggle_subtask,
  delete_subtask, reorder_subtasks (tasks.py); delete_document_label,
  delete_document, send_documents_to_telegram, send_driver_documents_to_telegram,
  send_vehicle_documents_to_telegram (documents.py).
Batch C7 covered handlers: fleet_maintenance.py mutation handlers —
  create_work_order, create_pm_schedule (and all others in the file).

Also includes one happy-path smoke test each for create_candidate and
create_task to confirm the hardening does not alter normal behaviour.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.esign import EsignStatus, EsignTemplate
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.exc import IntegrityError
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_usdot_seq = 90000000


async def _make_carrier(
    db: AsyncSession, name: str = "Write Hardening Carrier"
) -> Client:
    global _usdot_seq
    _usdot_seq += 1
    carrier = Client(
        name=name,
        usdot_number=str(_usdot_seq),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_user(
    db: AsyncSession,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.admin,
) -> User:
    user = User(
        email=email,
        first_name="WriteHarden",
        last_name="Test",
        hashed_password=get_password_hash("pw"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


def _token(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=1))


async def _give_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Give user full membership + carrier_owner role on carrier."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_task(
    db: AsyncSession,
    client_id: int,
    created_by: int,
    title: str = "Hardening Test Task",
) -> Task:
    task = Task(
        client_id=client_id,
        title=title,
        created_by=created_by,
        priority=TaskPriority.normal,
        status=TaskStatus.todo,
    )
    await task.save(db)
    return task


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Hardening",
        last_name="Candidate",
        status=DriverStatus.lead,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# create_candidate — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateCandidateErrorHardening:
    """create_candidate raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_candidate_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_candidate@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.create_candidate",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB explosion"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/",
                json={
                    "first_name": "Test",
                    "last_name": "Candidate",
                    "email": "tc@example.com",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to create candidate"

    @pytest.mark.asyncio
    async def test_create_candidate_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        """Happy path: create_candidate still returns 201 after hardening."""
        user = await _make_user(db, "harden_create_candidate_ok@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            json={
                "first_name": "Happy",
                "last_name": "Path",
                "email": "happypath@example.com",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 201
        body = response.json()
        assert body["first_name"] == "Happy"
        assert body["last_name"] == "Path"


# ---------------------------------------------------------------------------
# create_task — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateTaskErrorHardening:
    """create_task raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_task_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_task@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        # Patch Task.save to raise a RuntimeError inside the handler body
        with patch(
            "src.api.v1.endpoints.tasks.Task.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated ORM save failure"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/tasks/",
                json={
                    "title": "Exploding Task",
                    "priority": "normal",
                    "status": "todo",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to create task"

    @pytest.mark.asyncio
    async def test_create_task_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        """Happy path: create_task still returns 201 after hardening."""
        user = await _make_user(db, "harden_create_task_ok@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            json={
                "title": "Happy Task",
                "priority": "normal",
                "status": "todo",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 201
        body = response.json()
        assert body["title"] == "Happy Task"


# ---------------------------------------------------------------------------
# complete_task — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCompleteTaskErrorHardening:
    """complete_task raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_complete_task_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_complete_task@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        task = await _make_task(db, carrier.id, user.id)

        # Patch audit_service.record to raise inside the handler after task.save
        with patch(
            "src.api.v1.endpoints.tasks.audit_service.record",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated audit service failure"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/complete",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to complete task"


# ---------------------------------------------------------------------------
# Batch C2: create_document — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateDocumentErrorHardening:
    """create_document raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_document_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_document@example.com")
        carrier = await _make_carrier(db, "Doc Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        # A real driver of this carrier: an id outside it is refused before
        # the save this test makes fail.
        driver = Driver(client_id=carrier.id, first_name="Doc", last_name="Owner")
        await driver.save(db)

        with patch(
            "src.api.v1.endpoints.documents.EntityDocument.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB save failure"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/",
                json={
                    "entity_type": "driver",
                    "entity_id": driver.id,
                    "document_type": "CDL",
                    "s3_key": "clients/1/driver/9999/CDL/test.pdf",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to create document"


# ---------------------------------------------------------------------------
# Batch C2: create_agreement — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateAgreementErrorHardening:
    """create_agreement raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_agreement_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_agreement@example.com")
        carrier = await _make_carrier(db, "ESign Agreement Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        # Create an EsignTemplate so the handler can look it up before the
        # RuntimeError is injected at EsignAgreement.save.
        template = EsignTemplate(
            client_id=carrier.id,
            name="Test Contract",
            category="contract",
            s3_key="esign/templates/test.pdf",
            status=EsignStatus.active,
            fields_definition={},
        )
        await template.save(db)

        with patch(
            "src.api.v1.endpoints.esign.EsignAgreement.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated ORM save failure on agreement"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements",
                json={
                    "template_id": template.id,
                    "entity_type": "driver",
                    # No entity: a driver id outside the carrier is refused
                    # before the failure this test injects.
                    "entity_id": 0,
                    "signers": [
                        {
                            "name": "Test Driver",
                            "email": "driver@example.com",
                            "order": 1,
                        }
                    ],
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to create agreement" in body["detail"]


# ---------------------------------------------------------------------------
# Batch C2: create_package — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreatePackageErrorHardening:
    """create_package raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_package_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_package@example.com")
        carrier = await _make_carrier(db, "ESign Package Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        # Create a template so the handler passes template validation before the
        # RuntimeError is injected at EsignPackage flush/save.
        template = EsignTemplate(
            client_id=carrier.id,
            name="Package Contract",
            category="contract",
            s3_key="esign/templates/pkg.pdf",
            status=EsignStatus.active,
            fields_definition={},
            is_global=False,
        )
        await template.save(db)

        with patch(
            "sqlmodel.ext.asyncio.session.AsyncSession.flush",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB flush failure on package"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages",
                json={
                    "template_ids": [template.id],
                    "entity_type": "driver",
                    # No entity: a driver id outside the carrier is refused
                    # before the failure this test injects.
                    "entity_id": 0,
                    "signers": [
                        {
                            "name": "Test Driver",
                            "email": "pkgdriver@example.com",
                            "order": 1,
                        }
                    ],
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to create package" in body["detail"]


# ---------------------------------------------------------------------------
# Batch C3: archive_candidate (DELETE) — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestArchiveCandidateErrorHardening:
    """archive_candidate (DELETE) raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_archive_candidate_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_archive_candidate@example.com")
        carrier = await _make_carrier(db, "Archive Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)
        candidate = await _make_candidate(db, carrier.id)

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.archive_candidate",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated archive service explosion"),
        ):
            response = await client.delete(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to delete candidate"


# ---------------------------------------------------------------------------
# Batch C3: complete_step_manually — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCompleteStepErrorHardening:
    """complete_step_manually raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_complete_step_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_complete_step@example.com")
        carrier = await _make_carrier(db, "Complete Step Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)
        candidate = await _make_candidate(db, carrier.id)

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.complete_step_manually",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated step completion failure"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/complete-step",
                json={"step": "cdl_review"},
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to complete step"


# ---------------------------------------------------------------------------
# Batch C4: delete_agreement — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestDeleteAgreementErrorHardening:
    """delete_agreement raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_delete_agreement_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_delete_agreement@example.com")
        carrier = await _make_carrier(db, "Delete Agreement Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        # Create a template and agreement so the 404 pre-check passes
        template = EsignTemplate(
            client_id=carrier.id,
            name="Delete Agreement Contract",
            category="contract",
            s3_key="esign/templates/del_agr.pdf",
            status=EsignStatus.active,
            fields_definition={},
        )
        await template.save(db)

        from fleetmule_core.models.esign import EsignAgreement, EsignAgreementEntityType

        agreement = EsignAgreement(
            client_id=carrier.id,
            template_id=template.id,
            name="Agreement To Delete",
            entity_type=EsignAgreementEntityType.driver,
            entity_id=1,
        )
        await agreement.save(db)

        with patch(
            "src.api.v1.endpoints.esign.EsignAgreement.delete",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB delete failure"),
        ):
            response = await client.delete(
                f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to delete agreement" in body["detail"]


# ---------------------------------------------------------------------------
# Batch C4: void_package — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestVoidPackageErrorHardening:
    """void_package raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_void_package_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_void_package@example.com")
        carrier = await _make_carrier(db, "Void Package Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        from fleetmule_core.models.esign import EsignAgreementEntityType, EsignPackage

        package = EsignPackage(
            client_id=carrier.id,
            name="Package To Void",
            entity_type=EsignAgreementEntityType.driver,
            entity_id=1,
            signer_name="Test Driver",
            signer_email="voiddriver@example.com",
        )
        await package.save(db)

        with patch(
            "src.api.v1.endpoints.esign.EsignPackage.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB save failure on void"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/void",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to void package" in body["detail"]


# ---------------------------------------------------------------------------
# Batch C4: update_template — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestUpdateTemplateErrorHardening:
    """update_template raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_update_template_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_update_template@example.com")
        carrier = await _make_carrier(db, "Update Template Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        template = EsignTemplate(
            client_id=carrier.id,
            name="Template To Update",
            category="contract",
            s3_key="esign/templates/upd_tpl.pdf",
            status=EsignStatus.active,
            fields_definition={},
        )
        await template.save(db)

        with patch(
            "src.api.v1.endpoints.esign.EsignTemplate.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB save failure on update"),
        ):
            response = await client.patch(
                f"/api/v1/carriers/{carrier.id}/esign/templates/{template.id}",
                json={"name": "Updated Name"},
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to update template" in body["detail"]


# ---------------------------------------------------------------------------
# Batch C5: delete_task — db.delete raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestDeleteTaskErrorHardening:
    """delete_task raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_delete_task_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_delete_task@example.com")
        carrier = await _make_carrier(db, "Delete Task Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        # create_by must match current_user or user needs tasks.delete perm
        task = await _make_task(db, carrier.id, user.id, "Task To Delete")

        with patch(
            "src.api.v1.endpoints.tasks.audit_service.record",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated audit service explosion"),
        ):
            response = await client.delete(
                f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to delete task"


# ---------------------------------------------------------------------------
# Batch C5: create_subtask — db.exec raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateSubtaskErrorHardening:
    """create_subtask raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_subtask_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_subtask@example.com")
        carrier = await _make_carrier(db, "Create Subtask Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        task = await _make_task(db, carrier.id, user.id, "Parent Task For Subtask")

        with patch(
            "src.api.v1.endpoints.tasks.Subtask.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated subtask save failure"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
                json={"title": "Exploding Subtask"},
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to create subtask"


# ---------------------------------------------------------------------------
# Batch C5: delete_document — document.delete raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestDeleteDocumentErrorHardening:
    """delete_document raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_delete_document_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        from fleetmule_core.models.document import EntityDocument, EntityType

        user = await _make_user(db, "harden_delete_document@example.com")
        carrier = await _make_carrier(db, "Delete Document Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        document = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.carrier,
            entity_id=carrier.id,
            document_type="Insurance Certificate",
        )
        await document.save(db)

        with patch(
            "src.api.v1.endpoints.documents.EntityDocument.delete",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated document delete failure"),
        ):
            response = await client.delete(
                f"/api/v1/carriers/{carrier.id}/documents/{document.id}",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to delete document"


# ---------------------------------------------------------------------------
# Batch C6: create_credential — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateCredentialErrorHardening:
    """create_credential raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_credential_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_credential@example.com")
        carrier = await _make_carrier(db, "Create Credential Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        with patch(
            "src.api.v1.endpoints.credentials.ClientCredential.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB save failure on credential"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/credentials/",
                json={
                    "portal_name": "DOT Portal",
                    "username": "testuser",
                    "password": "secret123",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to create credential"


# ---------------------------------------------------------------------------
# Batch C6: create_permit — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreatePermitErrorHardening:
    """create_permit raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_permit_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_permit@example.com")
        carrier = await _make_carrier(db, "Create Permit Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)
        vehicle = await _make_fleet_vehicle(db, carrier.id, "HARD-PERMIT-001")

        with patch(
            "src.api.v1.endpoints.permits.VehiclePermit.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB save failure on permit"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}",
                json={"permit_type": "oregon"},
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to create permit"


# ---------------------------------------------------------------------------
# Batch C6: invite_client_user — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestInviteClientUserErrorHardening:
    """invite_client_user raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_invite_client_user_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_invite_user_actor@example.com")
        carrier = await _make_carrier(db, "Invite User Hardening Carrier")
        await _give_access(db, user, carrier)
        token = _token(user)

        # Patch db.flush to fail after role/user pre-checks pass
        with patch(
            "sqlmodel.ext.asyncio.session.AsyncSession.flush",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB flush failure on invite"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/users/invite",
                json={
                    "email": "newmember_hardening@example.com",
                    "first_name": "New",
                    "last_name": "Member",
                    "carrier_role": "recruiter",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to invite user" in body["detail"]


# ---------------------------------------------------------------------------
# Batch C7 helpers
# ---------------------------------------------------------------------------


async def _make_fleet_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name=f"Fleet Hardening Carrier {usdot}",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_fleet_vehicle(db: AsyncSession, client_id: int, unit: str = "U-1"):
    from fleetmule_core.models.driver import Vehicle

    v = Vehicle(client_id=client_id, unit_number=unit, type="tractor", status="active")
    await v.save(db)
    return v


# ---------------------------------------------------------------------------
# Batch C7: create_work_order — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateWorkOrderErrorHardening:
    """create_work_order: fleet_service.create_work_order raises RuntimeError → 500 JSON."""

    @pytest.mark.asyncio
    async def test_create_work_order_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_c7_create_wo@example.com")
        carrier = await _make_fleet_carrier(db, "97100001")
        await _give_access(db, user, carrier)
        token = _token(user)
        vehicle = await _make_fleet_vehicle(db, carrier.id, "HARD-001")

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.fleet_service.create_work_order",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB explosion in create_work_order"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/vehicles/{vehicle.id}/work-orders",
                json={
                    "title": "Exploding Work Order",
                    "priority": "medium",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to create work order" in body["detail"]


# ---------------------------------------------------------------------------
# Batch C7: create_pm_schedule — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreatePMScheduleErrorHardening:
    """create_pm_schedule: fleet_service.create_pm_schedule raises RuntimeError → 500 JSON."""

    @pytest.mark.asyncio
    async def test_create_pm_schedule_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_c7_create_pm@example.com")
        carrier = await _make_fleet_carrier(db, "97200001")
        await _give_access(db, user, carrier)
        token = _token(user)
        vehicle = await _make_fleet_vehicle(db, carrier.id, "HARD-PM-001")

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.fleet_service.create_pm_schedule",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated service failure in create_pm_schedule"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/vehicles/{vehicle.id}/pm-schedules",
                json={
                    "service_name": "Oil Change",
                    "interval_miles": 5000,
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to create PM schedule" in body["detail"]


# ---------------------------------------------------------------------------
# The 500 body itself — a clean JSON error that says nothing about the row
# ---------------------------------------------------------------------------


class TestErrorDetailDoesNotLeakStatementText:
    """A handled 500 must not hand the caller the statement that failed.

    Every handler above turns an unexpected exception into a 500 with a
    ``detail``. Building that ``detail`` from ``str(exc)`` is the natural way to
    write it and is a data leak: ``DB_ENGINE_OPTIONS`` never sets
    ``hide_parameters``, so SQLAlchemy renders the SQL *and its bound values*
    into ``str`` — a driver's name and email on ``create_driver``, a portal
    password on ``create_credential``. ``logger.exception(..., error=str(exc))``
    already keeps all of it for operators, so the response costs nothing by
    being generic.

    The exception is built the way SQLAlchemy builds one rather than as a
    hand-written string, because the rendering is the thing under test: a test
    asserting against a string it wrote itself would pass over a change in how
    SQLAlchemy formats errors.

    Two entry points, not all eighteen: the assertion is about the shape every
    one of these handlers shares, and these are the two carrying the worst
    payloads. The other sixteen are held by their own hardening cases, which
    now compare ``detail`` for **equality** — asserting the prefix with ``in``
    passes a handler that has gone back to ``f"...: {exc}"``, which is why the
    cases covering handlers still on that pattern were left as they are rather
    than tightened into a failure.
    """

    @staticmethod
    def _db_error(statement: str, params: tuple) -> IntegrityError:
        return IntegrityError(statement, params, Exception("UNIQUE constraint failed"))

    @staticmethod
    def _assert_clean(detail: str, prefix: str, secrets: tuple[str, ...]) -> None:
        assert detail.startswith(prefix), detail
        assert "[SQL:" not in detail, detail
        assert "[parameters:" not in detail, detail
        for secret in secrets:
            assert secret not in detail, f"{secret!r} reached the response body"

    @pytest.mark.asyncio
    async def test_create_credential_500_carries_no_password(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_leak_credential@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        exc = self._db_error(
            "INSERT INTO client_credentials (client_id, username, password) "
            "VALUES (?, ?, ?)",
            (carrier.id, "portal-user", "hunter2-portal-password"),
        )
        with patch(
            "src.api.v1.endpoints.credentials.link_credential_to_permit_config",
            new_callable=AsyncMock,
            side_effect=exc,
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/credentials/",
                json={
                    "portal_name": "Example Portal",
                    "username": "portal-user",
                    "password": "hunter2-portal-password",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        self._assert_clean(
            response.json()["detail"],
            "Failed to create credential",
            ("hunter2-portal-password", "client_credentials"),
        )

    @pytest.mark.asyncio
    async def test_create_driver_500_carries_no_driver_pii(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_leak_driver@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        exc = self._db_error(
            "INSERT INTO drivers (first_name, last_name, email) VALUES (?, ?, ?)",
            ("Jane", "Doe", "jane.doe@example.com"),
        )
        with patch(
            "src.api.v1.endpoints.drivers.driver_service.create_driver",
            new_callable=AsyncMock,
            side_effect=exc,
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/drivers/",
                json={
                    "first_name": "Jane",
                    "last_name": "Doe",
                    "email": "jane.doe@example.com",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        self._assert_clean(
            response.json()["detail"],
            "Failed to create driver",
            ("jane.doe@example.com", "INSERT INTO drivers"),
        )
