"""``PATCH /carriers/{client_id}/documents/{document_id}/cdl-license-number``.

A person's correction of the licence number AI extraction read off a CDL —
the number fm-core's licence check compares every paid MVR/PSP order
against, so the fix for a 409 ``license_mismatch`` whose CDL was misread.

fm-core's ``correct_cdl_license_number`` arrives in a release after the pin,
so every test that needs it stubs it onto its module (``raising=False``: on
the current core the attribute does not exist yet). The stubs run against
both cores; the 503 tests remove it, so they hold on the new core too.
"""

from __future__ import annotations

from datetime import timedelta

import fleetmule_core.services.docs.cdl as cdl_module
import pytest
from fleetmule_core.exceptions import NotFound, ValidationError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

import src.api.v1.endpoints.documents as documents_module
from src.core.security import create_access_token, get_password_hash
from tests.conftest import give_carrier_access


async def _carrier(db: AsyncSession, usdot: str, owner: User | None = None) -> Client:
    carrier = Client(
        name=f"CDL Correction {usdot}",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    if owner is not None:
        await give_carrier_access(db, owner, carrier)
    return carrier


async def _cdl(db: AsyncSession, client_id: int) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.driver,
        entity_id=None,
        document_type="CDL Front",
        status=DocumentStatus.valid,
        extracted_data={"license_number": "D1234S67"},
    )
    await doc.save(db)
    return doc


def _url(client_id: int, document_id: int) -> str:
    return f"/api/v1/carriers/{client_id}/documents/{document_id}/cdl-license-number"


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class _CoreStub:
    """Stands in for core's ``correct_cdl_license_number``.

    Writes through a statement, not the instance ``DocumentDep`` loaded, with
    no identity-map sync — the worst case for the route's reload — then
    flushes and leaves the commit to its caller. Core's own function commits
    as well; the flush-only stub is what proves the route does not depend on
    it.
    """

    def __init__(self, *, raises: Exception | None = None) -> None:
        self.raises = raises
        self.calls: list[dict] = []

    async def __call__(self, db, **kwargs):
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        await db.execute(
            update(EntityDocument)
            .where(EntityDocument.id == kwargs["document_id"])
            .values(extracted_data={"license_number": kwargs["license_number"]})
            .execution_options(synchronize_session=False)
        )
        await db.flush()


@pytest.fixture
def core_stub(monkeypatch):
    def install(**kwargs) -> _CoreStub:
        stub = _CoreStub(**kwargs)
        monkeypatch.setattr(
            cdl_module, "correct_cdl_license_number", stub, raising=False
        )
        return stub

    return install


class TestCorrectCdlLicenseNumber:
    @pytest.mark.asyncio
    async def test_correction_calls_core_commits_and_returns_the_new_reading(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        core_stub,
        monkeypatch,
    ):
        carrier = await _carrier(db, "CDLFIX01", admin_user)
        doc = await _cdl(db, carrier.id)
        stub = core_stub()

        order: list[str] = []
        real_commit = db.commit

        async def _commit():
            order.append("commit")
            await real_commit()

        monkeypatch.setattr(db, "commit", _commit)

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": "  D1234567  "},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert len(stub.calls) == 1
        call = stub.calls[0]
        # Whitespace is the schema's to strip; everything else is core's.
        assert call["license_number"] == "D1234567"
        assert call["client_id"] == carrier.id
        assert call["document_id"] == doc.id
        assert call["actor"].id == admin_user.id
        # The stub only flushed; the route committed after it.
        assert order == ["commit"]
        body = resp.json()
        assert body["id"] == doc.id
        assert body["extracted_data"] == {"license_number": "D1234567"}
        assert body["files"] == []

    @pytest.mark.asyncio
    async def test_core_not_found_is_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        core_stub,
    ):
        carrier = await _carrier(db, "CDLFIX02", admin_user)
        doc = await _cdl(db, carrier.id)
        core_stub(raises=NotFound("Document not found"))

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": "D1234567"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 404, resp.text
        assert resp.json()["detail"] == "Document not found"

    @pytest.mark.asyncio
    async def test_core_validation_error_is_400_with_its_message(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        core_stub,
    ):
        carrier = await _carrier(db, "CDLFIX03", admin_user)
        doc = await _cdl(db, carrier.id)
        core_stub(raises=ValidationError("Document 1 is not a CDL."))

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": "D1234567"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400, resp.text
        assert resp.json()["detail"] == "Document 1 is not a CDL."

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", ["", "   ", "X" * 51])
    async def test_blank_or_overlong_number_is_422_before_core(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        core_stub,
        value: str,
    ):
        carrier = await _carrier(db, "CDLFIX04", admin_user)
        doc = await _cdl(db, carrier.id)
        stub = core_stub()

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": value},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422, resp.text
        assert stub.calls == []


@pytest.mark.skipif(
    not hasattr(cdl_module, "correct_cdl_license_number"),
    reason="fleetmule-core at this pin predates correct_cdl_license_number",
)
class TestCorrectCdlLicenseNumberAgainstCore:
    """No stub: the route through core's real function, once a core that
    carries it is installed. Skipped at the current pin."""

    @pytest.mark.asyncio
    async def test_real_correction_is_stored_normalised(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from fleetmule_core.utils.license_number import normalize_license_number

        carrier = await _carrier(db, "CDLFIX09", admin_user)
        doc = await _cdl(db, carrier.id)

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": "d123-4567"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        reading = resp.json()["extracted_data"]
        assert reading["license_number"] == normalize_license_number("d123-4567")

    @pytest.mark.asyncio
    async def test_real_core_refuses_a_document_that_is_not_a_cdl(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "CDLFIX10", admin_user)
        doc = await _cdl(db, carrier.id)
        doc.document_type = "Medical Card"
        await doc.save(db)

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": "D1234567"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400, resp.text


class TestCorrectCdlLicenseNumberPinWindow:
    @pytest.mark.asyncio
    async def test_core_without_the_function_is_503(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The module exists at the current pin; the function does not."""
        monkeypatch.delattr(cdl_module, "correct_cdl_license_number", raising=False)
        carrier = await _carrier(db, "CDLFIX05", admin_user)
        doc = await _cdl(db, carrier.id)

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": "D1234567"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 503, resp.text
        assert "not available on this deployment yet" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_core_without_the_module_is_503(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        core_stub,
        monkeypatch,
    ):
        """An older core still: the module is missing too, and the route
        must not try to import it."""
        stub = core_stub()
        monkeypatch.setattr(documents_module, "find_spec", lambda name: None)
        carrier = await _carrier(db, "CDLFIX06", admin_user)
        doc = await _cdl(db, carrier.id)

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": "D1234567"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 503, resp.text
        assert stub.calls == []


class TestCorrectCdlLicenseNumberAccess:
    @pytest.mark.asyncio
    async def test_another_carriers_document_is_404_and_core_never_runs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        core_stub,
    ):
        """``admin_user`` holds ``documents.upload`` on carrier A; the CDL is
        carrier B's. ``DocumentDep`` refuses it before core is asked."""
        carrier_a = await _carrier(db, "CDLFIX07A", admin_user)
        carrier_b = await _carrier(db, "CDLFIX07B")
        doc_b = await _cdl(db, carrier_b.id)
        stub = core_stub()

        resp = await client.patch(
            _url(carrier_a.id, doc_b.id),
            json={"license_number": "D1234567"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 404, resp.text
        assert stub.calls == []
        await db.refresh(doc_b)
        assert doc_b.extracted_data == {"license_number": "D1234S67"}

    @pytest.mark.asyncio
    async def test_viewer_without_documents_upload_is_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        core_stub,
    ):
        """A carrier member who can read documents but not write them —
        so the 403 is the permission gate, not a lack of carrier access."""
        carrier = await _carrier(db, "CDLFIX08", admin_user)
        doc = await _cdl(db, carrier.id)
        viewer = User(
            email="cdl-fix-viewer@example.test",
            first_name="View",
            last_name="Only",
            hashed_password=get_password_hash("pass123"),
            is_active=True,
        )
        await viewer.save(db)
        await assign_carrier_role(
            db,
            user=viewer,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )
        token = create_access_token(
            token_version=0, subject=viewer.id, expires_delta=timedelta(hours=1)
        )
        stub = core_stub()

        resp = await client.patch(
            _url(carrier.id, doc.id),
            json={"license_number": "D1234567"},
            headers=_auth(token),
        )

        assert resp.status_code == 403, resp.text
        assert stub.calls == []

    def test_route_is_not_an_agent_tool(self):
        """Held structurally by ``CRITICAL_OPERATION_IDS`` too; asserted here
        beside the route so the reason travels with it."""
        from fastapi.routing import APIRoute

        from src.main import app

        (route,) = [
            r
            for r in app.routes
            if isinstance(r, APIRoute)
            and r.operation_id == "correct_cdl_license_number"
        ]
        assert route.methods == {"PATCH"}
        assert not [t for t in route.tags if str(t).startswith("agent:")]
