"""
Integration tests for the package "Download All" endpoint.

`GET /api/v1/carriers/{client_id}/esign/packages/{package_id}/download`
returns a zip holding the signed PDF of every completed agreement in the
package, named as the MuleSign list names them, in package order.

Covers:
- Happy path: completed agreements are zipped in package order; pending ones
  are left out; the zip is named after the package.
- Entry names: duplicate names are numbered, slashes do not become folders.
- A completed agreement whose PDF cannot be fetched is named in a note inside
  the zip; when none can be fetched the request 404s.
- 400 when nothing in the package is signed yet.
- Cross-tenant: another carrier's package 404s.
- The route stays off the agent:* surface (it returns bytes).
"""

import io
import zipfile
from unittest.mock import patch

import pytest
from fastapi.routing import APIRoute
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignArtifact,
    EsignPackage,
    EsignStatus,
    EsignTemplate,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_carrier(db, admin_user: User, *, name: str, usdot: str) -> Client:
    carrier = Client(name=name, usdot_number=usdot, driver_count=5, vehicle_count=5)
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
    return carrier


async def _make_package(db, *, client_id: int, name: str, agreements: list[dict]):
    """A package whose agreements are described by ``agreements``.

    Each dict takes ``name`` (the agreement's own name, may be None),
    ``status`` and ``s3_key`` (a final_pdf artifact is created when set).
    """
    template = EsignTemplate(
        client_id=client_id,
        name="Package Download Tpl",
        category="contract",
        s3_key=f"docs/package-download-{client_id}.pdf",
        fields_definition={},
        status=EsignStatus.active,
    )
    await template.save(db)

    package = EsignPackage(
        client_id=client_id,
        name=name,
        entity_type="driver",
        entity_id=1,
        signer_name="Package Signer",
        signer_email="package-signer@example.com",
        status="in_progress",
    )
    await package.save(db)

    for order, spec in enumerate(agreements, start=1):
        agreement = EsignAgreement(
            client_id=client_id,
            template_id=template.id,
            name=spec["name"],
            entity_type="driver",
            entity_id=1,
            status=spec["status"],
            package_id=package.id,
            package_order=order,
        )
        await agreement.save(db)
        if spec.get("s3_key"):
            artifact = EsignArtifact(
                agreement_id=agreement.id,
                type="final_pdf",
                s3_key=spec["s3_key"],
                filename=f"{(spec['name'] or 'doc').replace(' ', '_')}_signed.pdf",
                size_bytes=1024,
            )
            await artifact.save(db)
    # The app shares this session; drop the empty collection loaded when the
    # package was saved so the endpoint's selectinload sees the agreements.
    db.expire(package, ["agreements"])
    return package


async def _download(
    client: AsyncClient, token: str, carrier_id: int, package_id: int, files: dict
):
    with patch("fleetmule_core.integrations.s3.get_s3_service") as mock_get_s3:
        mock_get_s3.return_value.download_file.side_effect = files.get
        return await client.get(
            f"/api/v1/carriers/{carrier_id}/esign/packages/{package_id}/download",
            headers={"Authorization": f"Bearer {token}"},
        )


def _zip(response) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(response.content))


class TestDownloadPackage:
    """GET /packages/{id}/download"""

    @pytest.mark.asyncio
    async def test_zips_completed_agreements_in_package_order(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, name="Package Download Co", usdot="7100001"
        )
        package = await _make_package(
            db,
            client_id=carrier.id,
            name="Signing Package for STEVENSON DOR",
            agreements=[
                {"name": "Company Contract", "status": "completed", "s3_key": "k/1"},
                {"name": "Camera Consent", "status": "pending", "s3_key": None},
                {"name": "Taxpayer W-9", "status": "completed", "s3_key": "k/3"},
                # No name of its own: falls back to the template's, as the list does.
                {"name": None, "status": "completed", "s3_key": "k/4"},
            ],
        )

        response = await _download(
            client,
            admin_token,
            carrier.id,
            package.id,
            {"k/1": b"%PDF-contract", "k/3": b"%PDF-w9", "k/4": b"%PDF-template"},
        )

        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/zip"
        assert response.headers["content-disposition"] == (
            'attachment; filename="Signing Package for STEVENSON DOR.zip"'
        )
        archive = _zip(response)
        assert archive.namelist() == [
            "Company Contract.pdf",
            "Taxpayer W-9.pdf",
            "Package Download Tpl.pdf",
        ]
        assert archive.read("Company Contract.pdf") == b"%PDF-contract"
        assert archive.read("Taxpayer W-9.pdf") == b"%PDF-w9"

    @pytest.mark.asyncio
    async def test_duplicate_and_slashed_names_stay_distinct_flat_files(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, name="Package Names Co", usdot="7100002"
        )
        package = await _make_package(
            db,
            client_id=carrier.id,
            name="Names",
            agreements=[
                {"name": "Policy", "status": "completed", "s3_key": "k/a"},
                {"name": "policy", "status": "completed", "s3_key": "k/b"},
                {"name": "../W-4/W-9", "status": "completed", "s3_key": "k/c"},
            ],
        )

        response = await _download(
            client,
            admin_token,
            carrier.id,
            package.id,
            {"k/a": b"a", "k/b": b"b", "k/c": b"c"},
        )

        assert response.status_code == 200, response.text
        names = _zip(response).namelist()
        assert names[:2] == ["Policy.pdf", "policy (2).pdf"]
        assert "/" not in names[2] and "\\" not in names[2]
        assert names[2].endswith("W-4-W-9.pdf")

    @pytest.mark.asyncio
    async def test_unfetchable_pdf_is_named_in_a_note(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, name="Package Missing Co", usdot="7100003"
        )
        package = await _make_package(
            db,
            client_id=carrier.id,
            name="Missing",
            agreements=[
                {"name": "Company Contract", "status": "completed", "s3_key": "k/1"},
                # Artifact row exists, object does not.
                {"name": "Taxpayer W-9", "status": "completed", "s3_key": "k/gone"},
                # Completed, but no artifact row at all.
                {"name": "Camera Consent", "status": "completed", "s3_key": None},
            ],
        )

        response = await _download(
            client, admin_token, carrier.id, package.id, {"k/1": b"%PDF-contract"}
        )

        assert response.status_code == 200, response.text
        archive = _zip(response)
        assert archive.namelist() == ["Company Contract.pdf", "Missing documents.txt"]
        note = archive.read("Missing documents.txt").decode()
        assert "- Taxpayer W-9\n" in note
        assert "- Camera Consent\n" in note
        assert "Company Contract" not in note

    @pytest.mark.asyncio
    async def test_404_when_no_signed_pdf_can_be_fetched(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, name="Package Gone Co", usdot="7100004"
        )
        package = await _make_package(
            db,
            client_id=carrier.id,
            name="Gone",
            agreements=[
                {"name": "Company Contract", "status": "completed", "s3_key": "k/1"},
            ],
        )

        response = await _download(client, admin_token, carrier.id, package.id, {})

        assert response.status_code == 404
        assert "not found in storage" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_400_when_nothing_is_signed_yet(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(
            db, admin_user, name="Package Pending Co", usdot="7100005"
        )
        package = await _make_package(
            db,
            client_id=carrier.id,
            name="Pending",
            agreements=[
                {"name": "Company Contract", "status": "pending", "s3_key": None},
                {"name": "Taxpayer W-9", "status": "voided", "s3_key": None},
            ],
        )

        response = await _download(client, admin_token, carrier.id, package.id, {})

        assert response.status_code == 400
        assert "signed yet" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_404_for_other_tenants_package(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier_a = await _make_carrier(
            db, admin_user, name="Package Tenant A Co", usdot="7100006"
        )
        carrier_b = await _make_carrier(
            db, admin_user, name="Package Tenant B Co", usdot="7100007"
        )
        package = await _make_package(
            db,
            client_id=carrier_a.id,
            name="Tenant A",
            agreements=[
                {"name": "Company Contract", "status": "completed", "s3_key": "k/1"},
            ],
        )

        response = await _download(
            client, admin_token, carrier_b.id, package.id, {"k/1": b"%PDF"}
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Package not found"


def test_package_download_is_not_an_agent_tool():
    """The route returns a zip. The agent REST transport returns
    ``response.text``, so an ``agent:*`` tag would turn it into a tool that
    pours binary into the model's context."""
    from src.main import app

    routes = [
        r
        for r in app.routes
        if isinstance(r, APIRoute) and r.operation_id == "download_esign_package"
    ]
    assert len(routes) == 1
    assert not [t for t in routes[0].tags if str(t).startswith("agent:")]
