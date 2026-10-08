"""Upload and stored-file hardening, through the routes (ENG-1041)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.esign import EsignTemplate
from fleetmule_core.models.incident import Incident
from fleetmule_core.models.user import User
from fleetmule_core.utils.html_documents import NEUTRAL_STORAGE_CONTENT_TYPE
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import give_carrier_access


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(name=f"Uploads {usdot}", usdot_number=usdot)
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    return carrier


async def _driver(db: AsyncSession, carrier: Client) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Pat",
        last_name="Doe",
        status=DriverStatus.active,
    )
    await driver.save(db)
    return driver


def _s3() -> MagicMock:
    s3 = MagicMock()
    s3.upload_file.return_value = True
    s3.object_exists.return_value = True
    s3.get_presigned_download_url.return_value = "https://signed.example/x"
    s3.generate_presigned_url.return_value = {"url": "https://up", "fields": {}}
    return s3


class TestDocumentUpload:
    async def _upload(self, client, carrier, driver, token, file):
        return await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/upload",
            headers=_auth(token),
            files={"file": file},
            data={"entity_type": "driver", "entity_id": str(driver.id)},
        )

    @pytest.mark.asyncio
    async def test_two_uploads_with_one_name_get_distinct_keys(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0001")
        driver = await _driver(db, carrier)
        s3 = _s3()
        with patch("src.api.v1.endpoints.documents.get_s3_service", return_value=s3):
            for _ in range(2):
                resp = await self._upload(
                    client,
                    carrier,
                    driver,
                    admin_token,
                    ("cdl.pdf", b"%PDF-1.4 x", "application/pdf"),
                )
                assert resp.status_code == 201, resp.text
        keys = [c.kwargs["object_name"] for c in s3.upload_file.call_args_list]
        assert len(keys) == 2
        assert keys[0] != keys[1]
        assert all(k.endswith("/cdl.pdf") for k in keys)

    @pytest.mark.asyncio
    async def test_an_empty_file_is_refused_before_storage(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0002")
        driver = await _driver(db, carrier)
        s3 = _s3()
        with patch("src.api.v1.endpoints.documents.get_s3_service", return_value=s3):
            resp = await self._upload(
                client,
                carrier,
                driver,
                admin_token,
                ("empty.pdf", b"", "application/pdf"),
            )
        assert resp.status_code == 400, resp.text
        s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_300_character_name_and_long_type_are_stored(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        """Both used to overflow their columns: a 500 and an orphaned object."""
        carrier = await _carrier(db, admin_user, "UPH0003")
        driver = await _driver(db, carrier)
        with patch("src.api.v1.endpoints.documents.get_s3_service", return_value=_s3()):
            resp = await self._upload(
                client,
                carrier,
                driver,
                admin_token,
                ("a" * 300 + ".bin", b"\x01\x02\x03", "application/" + "x" * 150),
            )
        assert resp.status_code == 201, resp.text
        (stored,) = resp.json()["files"]
        assert stored["filename"].endswith(".bin")
        assert len(stored["filename"].encode()) <= 200
        assert stored["mime_type"] == "application/octet-stream"

    @pytest.mark.asyncio
    async def test_presigned_uploads_with_one_name_get_distinct_keys(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0004")
        driver = await _driver(db, carrier)
        body = {
            "filename": "cdl.pdf",
            "content_type": "application/pdf",
            "entity_type": "driver",
            "entity_id": driver.id,
            "document_type": "CDL Front",
        }
        with patch("src.api.v1.endpoints.documents.get_s3_service", return_value=_s3()):
            first = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/presign",
                headers=_auth(admin_token),
                json=body,
            )
            second = await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/presign",
                headers=_auth(admin_token),
                json=body,
            )
        assert first.status_code == second.status_code == 200
        assert first.json()["key"] != second.json()["key"]
        assert first.json()["key"].startswith(f"clients/{carrier.id}/")


class TestBulkIntake:
    @pytest.mark.asyncio
    async def test_markup_is_handed_on_as_inert_text_whatever_it_claims(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0005")
        process = AsyncMock(
            return_value={
                "total_files": 1,
                "processed": 1,
                "succeeded": 0,
                "failed": 0,
                "results": [],
            }
        )
        with patch("fleetmule_core.services.bulk_intake.process_bulk_intake", process):
            await client.post(
                f"/api/v1/carriers/{carrier.id}/documents/bulk-intake",
                headers=_auth(admin_token),
                files=[
                    (
                        "files",
                        (
                            "doc.pdf",
                            b"<!DOCTYPE html><html>x</html>",
                            "application/pdf",
                        ),
                    )
                ],
            )
        assert process.await_count == 1
        ((_, _, content_type),) = process.await_args.kwargs["files"]
        assert content_type == NEUTRAL_STORAGE_CONTENT_TYPE


async def _incident(db: AsyncSession, carrier: Client) -> Incident:
    incident = Incident(
        client_id=carrier.id,
        incident_number=f"INC-{carrier.id}",
        incident_datetime=datetime(2025, 1, 1, tzinfo=UTC),
    )
    await incident.save(db)
    return incident


class TestIncidentAttachments:
    @pytest.mark.asyncio
    async def test_two_uploads_with_one_name_both_succeed(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        """``s3_key`` is unique: the second used to 500 after overwriting."""
        carrier = await _carrier(db, admin_user, "UPH0006")
        incident = await _incident(db, carrier)
        s3 = _s3()
        url = (
            f"/api/v1/carriers/{carrier.id}/compliance/incidents"
            f"/{incident.id}/attachments"
        )
        with patch("src.api.v1.endpoints.incidents.get_s3_service", return_value=s3):
            for _ in range(2):
                resp = await client.post(
                    url,
                    headers=_auth(admin_token),
                    files={"file": ("photo.jpg", b"\xff\xd8\xff\xe0x", "image/jpeg")},
                )
                assert resp.status_code == 201, resp.text
        keys = [c.kwargs["object_name"] for c in s3.upload_file.call_args_list]
        assert keys[0] != keys[1]

    @pytest.mark.asyncio
    async def test_presigned_markup_is_signed_inert(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0007")
        incident = await _incident(db, carrier)
        s3 = _s3()
        with patch("src.api.v1.endpoints.incidents.get_s3_service", return_value=s3):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/incidents"
                f"/{incident.id}/attachments/presign",
                headers=_auth(admin_token),
                json={"filename": "x.html", "content_type": "text/html"},
            )
        assert resp.status_code == 200, resp.text
        kwargs = s3.generate_presigned_url.call_args.kwargs
        assert kwargs["content_type"] == NEUTRAL_STORAGE_CONTENT_TYPE
        assert kwargs["content_disposition"] == "attachment"

    @pytest.mark.asyncio
    async def test_presigned_video_keeps_its_type(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0008")
        incident = await _incident(db, carrier)
        s3 = _s3()
        with patch("src.api.v1.endpoints.incidents.get_s3_service", return_value=s3):
            await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/incidents"
                f"/{incident.id}/attachments/presign",
                headers=_auth(admin_token),
                json={"filename": "dashcam.mp4", "content_type": "video/mp4"},
            )
        kwargs = s3.generate_presigned_url.call_args.kwargs
        assert kwargs["content_type"] == "video/mp4"
        assert kwargs["content_disposition"] is None


class TestEsignTemplateKeys:
    def _url(self, carrier: Client, suffix: str = "") -> str:
        return f"/api/v1/carriers/{carrier.id}/esign/templates{suffix}"

    @pytest.mark.asyncio
    async def test_another_carriers_key_is_refused_on_create(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        mine = await _carrier(db, admin_user, "UPH0009")
        theirs = await _carrier(db, admin_user, "UPH0010")
        resp = await client.post(
            self._url(mine),
            headers=_auth(admin_token),
            json={"name": "T", "s3_key": f"esign/attachments/{theirs.id}/u/a.pdf"},
        )
        assert resp.status_code == 400, resp.text

    @pytest.mark.parametrize(
        "key_for",
        [
            lambda cid: f"esign/attachments/{cid}/u/a.pdf",
            lambda cid: "esign/templates/global/u/a.pdf",
        ],
    )
    @pytest.mark.asyncio
    async def test_own_and_global_keys_are_accepted(
        self, key_for, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0011")
        resp = await client.post(
            self._url(carrier),
            headers=_auth(admin_token),
            json={"name": "T", "s3_key": key_for(carrier.id)},
        )
        assert resp.status_code == 201, resp.text

    @pytest.mark.asyncio
    async def test_another_carriers_attachment_key_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        mine = await _carrier(db, admin_user, "UPH0012")
        theirs = await _carrier(db, admin_user, "UPH0013")
        resp = await client.post(
            self._url(mine),
            headers=_auth(admin_token),
            json={
                "name": "T",
                "content_html": "<p>x</p>",
                "attachments": [
                    {
                        "s3_key": f"esign/attachments/{theirs.id}/u/b.pdf",
                        "filename": "b.pdf",
                        "content_type": "application/pdf",
                    }
                ],
            },
        )
        assert resp.status_code == 400, resp.text

    @pytest.mark.asyncio
    async def test_update_refuses_a_new_foreign_key_and_keeps_the_held_one(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0014")
        other = await _carrier(db, admin_user, "UPH0015")
        # A key the template already holds, outside this carrier's prefixes —
        # the shape a legacy row has.
        held = f"esign/attachments/{other.id}/legacy/a.pdf"
        template = EsignTemplate(client_id=carrier.id, name="T", s3_key=held)
        await template.save(db)

        resent = await client.patch(
            self._url(carrier, f"/{template.id}"),
            headers=_auth(admin_token),
            json={"name": "Renamed", "s3_key": held},
        )
        assert resent.status_code == 200, resent.text

        moved = await client.patch(
            self._url(carrier, f"/{template.id}"),
            headers=_auth(admin_token),
            json={"s3_key": f"esign/attachments/{other.id}/u/new.pdf"},
        )
        assert moved.status_code == 400, moved.text

    @pytest.mark.asyncio
    async def test_download_of_a_stored_foreign_key_is_not_signed(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0016")
        other = await _carrier(db, admin_user, "UPH0017")
        template = EsignTemplate(
            client_id=carrier.id,
            name="T",
            s3_key=f"esign/attachments/{other.id}/legacy/a.pdf",
        )
        await template.save(db)
        s3 = _s3()
        with patch("fleetmule_core.integrations.s3.get_s3_service", return_value=s3):
            resp = await client.get(
                self._url(carrier, f"/{template.id}/download"),
                headers=_auth(admin_token),
            )
        assert resp.status_code == 404, resp.text
        s3.get_presigned_download_url.assert_not_called()


class TestScanRefusesNonImages:
    @pytest.mark.asyncio
    async def test_html_sent_as_a_cdl_photo_is_a_400(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, admin_user, "UPH0018")
        extract = AsyncMock()
        with patch("fleetmule_core.services.docs.documents.extract_cdl_data", extract):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/drivers/scan-cdl",
                headers=_auth(admin_token),
                files={
                    "front": ("cdl.jpg", b"<!DOCTYPE html><html></html>", "image/jpeg")
                },
            )
        assert resp.status_code == 400, resp.text
        extract.assert_not_awaited()


class TestApplicantDocumentType:
    @pytest.mark.asyncio
    async def test_a_document_type_over_the_column_width_is_a_422(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = Client(name="Apply Co", usdot_number="UPH0019")
        await carrier.save(db)
        driver = Driver(
            client_id=carrier.id,
            first_name="A",
            last_name="B",
            status=DriverStatus.active,
            application_token="t" * 43,
        )
        await driver.save(db)
        resp = await client.post(
            f"/api/v1/public/apply/{'t' * 43}/documents",
            files={"file": ("a.pdf", b"%PDF-1.4 x", "application/pdf")},
            data={"document_type": "x" * 51},
        )
        assert resp.status_code == 422, resp.text
