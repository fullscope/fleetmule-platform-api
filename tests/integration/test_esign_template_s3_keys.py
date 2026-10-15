"""A carrier's e-sign templates may only point at that carrier's own files.

Regression tests for the cross-tenant read through ``s3_key`` and
``attachments[].s3_key`` on templates (create, update, download and the
agreement/package send paths).
"""

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.esign import EsignAgreement, EsignStatus, EsignTemplate
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel import select

from src.services.esign_storage_keys import (
    is_own_key,
    is_readable_key,
    safe_attachments,
)

_S3 = "fleetmule_core.integrations.s3.get_s3_service"
_PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


async def _carrier(db, name: str, usdot: str) -> Client:
    carrier = Client(name=name, usdot_number=usdot, driver_count=1, vehicle_count=1)
    await carrier.save(db)
    return carrier


async def _grant(db, user: User, carrier: Client) -> None:
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _att(key: str) -> dict:
    return {
        "s3_key": key,
        "filename": "a.pdf",
        "content_type": "application/pdf",
        "size_bytes": 10,
    }


@pytest.fixture
async def two_carriers(db, admin_user):
    mine = await _carrier(db, "Mine Co", "9100001")
    other = await _carrier(db, "Other Co", "9100002")
    await _grant(db, admin_user, mine)
    return mine, other


class TestKeyHelpers:
    def test_own_prefixes_accepted(self):
        assert is_own_key("clients/5/documents/1/x.pdf", 5)
        assert is_own_key("esign/attachments/5/u/x.pdf", 5)
        assert is_own_key("esign/5/templates/x.pdf", 5)

    @pytest.mark.parametrize(
        "key",
        [
            "clients/6/documents/x.pdf",
            "clients/55/x.pdf",
            "esign/attachments/6/u/x.pdf",
            "clients/5/../6/x.pdf",
            "/clients/5/x.pdf",
            "clients/5\\..\\6\\x.pdf",
            "clients/5/%2e%2e/6/x.pdf",
            "clients/5/%252e%252e/6/x.pdf",
            "clients/5//x.pdf",
            "clients/5/x.pdf\x00",
            "",
        ],
    )
    def test_foreign_or_malformed_rejected(self, key):
        assert not is_own_key(key, 5)
        assert not is_readable_key(key, 5)

    def test_global_template_readable_but_not_own(self):
        key = "esign/templates/global/u/x.pdf"
        assert is_readable_key(key, 5)
        assert not is_own_key(key, 5)

    def test_safe_attachments_skips_foreign(self):
        kept = safe_attachments(
            [_att("clients/6/x.pdf"), _att("clients/5/y.pdf")], 5, source="t"
        )
        assert [a["s3_key"] for a in kept] == ["clients/5/y.pdf"]


class TestCreateTemplateKeys:
    @pytest.mark.asyncio
    async def test_create_foreign_s3_key_rejected(
        self, client: AsyncClient, two_carriers, admin_token
    ):
        mine, other = two_carriers
        resp = await client.post(
            f"/api/v1/carriers/{mine.id}/esign/templates",
            json={"name": "T", "s3_key": f"clients/{other.id}/documents/1/secret.pdf"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert "secret.pdf" not in detail and str(other.id) not in detail

    @pytest.mark.asyncio
    async def test_create_foreign_attachment_rejected(
        self, client: AsyncClient, two_carriers, admin_token
    ):
        mine, other = two_carriers
        resp = await client.post(
            f"/api/v1/carriers/{mine.id}/esign/templates",
            json={
                "name": "T",
                "content_html": "<p>x</p>",
                "attachments": [
                    _att(f"esign/attachments/{mine.id}/u/ok.pdf"),
                    _att(f"esign/attachments/{other.id}/u/theirs.pdf"),
                ],
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "suffix",
        [
            "esign/attachments/{me}/../{other}/u/x.pdf",
            "/clients/{me}/x.pdf",
            "clients/{me}\\..\\{other}\\x.pdf",
            "clients/{me}/%2e%2e/{other}/x.pdf",
        ],
    )
    async def test_create_traversal_rejected(
        self, client: AsyncClient, two_carriers, admin_token, suffix
    ):
        mine, other = two_carriers
        key = suffix.format(me=mine.id, other=other.id)
        for body in (
            {"name": "T", "s3_key": key},
            {"name": "T", "content_html": "<p/>", "attachments": [_att(key)]},
        ):
            resp = await client.post(
                f"/api/v1/carriers/{mine.id}/esign/templates",
                json=body,
                headers=_auth(admin_token),
            )
            assert resp.status_code == 400, key

    @pytest.mark.asyncio
    async def test_create_own_prefix_keys_accepted(
        self, client: AsyncClient, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        for key in (
            f"clients/{mine.id}/documents/1/x.pdf",
            f"esign/attachments/{mine.id}/u/x.pdf",
        ):
            resp = await client.post(
                f"/api/v1/carriers/{mine.id}/esign/templates",
                json={
                    "name": "T",
                    "s3_key": key,
                    "attachments": [_att(f"esign/attachments/{mine.id}/u/y.pdf")],
                },
                headers=_auth(admin_token),
            )
            assert resp.status_code == 201, resp.text
            assert resp.json()["s3_key"] == key


class TestUpdateTemplateKeys:
    async def _template(self, db, carrier, **kw) -> EsignTemplate:
        t = EsignTemplate(
            client_id=carrier.id,
            name="T",
            category="contract",
            fields_definition={},
            status=EsignStatus.active,
            **kw,
        )
        await t.save(db)
        return t

    @pytest.mark.asyncio
    async def test_update_foreign_keys_rejected(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, other = two_carriers
        t = await self._template(db, mine, s3_key=f"clients/{mine.id}/a.pdf")
        url = f"/api/v1/carriers/{mine.id}/esign/templates/{t.id}"
        r1 = await client.patch(
            url,
            json={"s3_key": f"clients/{other.id}/secret.pdf"},
            headers=_auth(admin_token),
        )
        r2 = await client.patch(
            url,
            json={"attachments": [_att(f"clients/{other.id}/secret.pdf")]},
            headers=_auth(admin_token),
        )
        r3 = await client.patch(
            url,
            json={"s3_key": f"clients/{mine.id}/../{other.id}/secret.pdf"},
            headers=_auth(admin_token),
        )
        assert (r1.status_code, r2.status_code, r3.status_code) == (400, 400, 400)
        await db.refresh(t)
        assert t.s3_key == f"clients/{mine.id}/a.pdf"

    @pytest.mark.asyncio
    async def test_update_own_keys_accepted(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        t = await self._template(db, mine)
        resp = await client.patch(
            f"/api/v1/carriers/{mine.id}/esign/templates/{t.id}",
            json={
                "s3_key": f"esign/attachments/{mine.id}/u/new.pdf",
                "attachments": [_att(f"clients/{mine.id}/z.pdf")],
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text

    @pytest.mark.asyncio
    async def test_update_resending_imported_global_key_unchanged_ok(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        key = "esign/templates/global/u/lib.pdf"
        t = await self._template(db, mine, s3_key=key)
        resp = await client.patch(
            f"/api/v1/carriers/{mine.id}/esign/templates/{t.id}",
            json={"name": "Renamed", "s3_key": key},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text


class TestDownloadRechecksKey:
    @pytest.mark.asyncio
    async def test_download_refuses_existing_row_with_foreign_key(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, other = two_carriers
        t = EsignTemplate(
            client_id=mine.id,
            name="Bad",
            category="contract",
            s3_key=f"clients/{other.id}/documents/1/secret.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await t.save(db)
        s3 = MagicMock()
        s3.object_exists.return_value = True
        s3.get_presigned_download_url.return_value = "https://signed"
        with patch(_S3, return_value=s3):
            resp = await client.get(
                f"/api/v1/carriers/{mine.id}/esign/templates/{t.id}/download",
                headers=_auth(admin_token),
            )
        assert resp.status_code == 404
        s3.object_exists.assert_not_called()
        s3.get_presigned_download_url.assert_not_called()

    @pytest.mark.asyncio
    async def test_download_own_key_works(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        t = EsignTemplate(
            client_id=mine.id,
            name="Good",
            category="contract",
            s3_key=f"esign/attachments/{mine.id}/u/ok.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await t.save(db)
        s3 = MagicMock()
        s3.object_exists.return_value = True
        s3.get_presigned_download_url.return_value = "https://signed"
        with patch(_S3, return_value=s3):
            resp = await client.get(
                f"/api/v1/carriers/{mine.id}/esign/templates/{t.id}/download",
                headers=_auth(admin_token),
            )
        assert resp.status_code == 200
        assert resp.json() == {"url": "https://signed/"}

    @pytest.mark.asyncio
    async def test_download_non_ascii_name_is_ascii_safe(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        t = EsignTemplate(
            client_id=mine.id,
            name="FM Contract \u2014 Owner-Operator [Solo]",
            category="contract",
            s3_key=f"esign/attachments/{mine.id}/u/ok.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await t.save(db)
        s3 = MagicMock()
        s3.object_exists.return_value = True
        s3.get_presigned_download_url.return_value = "https://signed"
        with patch(_S3, return_value=s3):
            resp = await client.get(
                f"/api/v1/carriers/{mine.id}/esign/templates/{t.id}/download",
                headers=_auth(admin_token),
            )
        assert resp.status_code == 200
        assert resp.json() == {"url": "https://signed/"}
        filename = s3.get_presigned_download_url.call_args.kwargs["filename"]
        assert filename == "FM Contract - Owner-Operator [Solo].pdf"


async def _carrier_driver(db, carrier: Client) -> Driver:
    """A driver of *carrier*: an agreement names one the carrier holds."""
    driver = Driver(
        client_id=carrier.id,
        first_name="Pat",
        last_name="Lee",
        email="pat@example.com",
        driver_type="company",
        status=DriverStatus.onboarding,
    )
    await driver.save(db)
    return driver


class TestSendPathSkipsForeignAttachment:
    @pytest.mark.asyncio
    async def test_agreement_from_template_skips_foreign_attachment(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, other = two_carriers
        own = f"esign/attachments/{mine.id}/u/ok.pdf"
        t = EsignTemplate(
            client_id=mine.id,
            name="Mixed",
            category="contract",
            fields_definition={},
            status=EsignStatus.active,
            content_html="<p>hi</p>",
            attachments=[_att(own), _att(f"clients/{other.id}/secret.pdf")],
        )
        await t.save(db)
        resp = await client.post(
            f"/api/v1/carriers/{mine.id}/esign/agreements",
            json={
                "template_id": t.id,
                "entity_type": "driver",
                "entity_id": (await _carrier_driver(db, mine)).id,
                "signers": [{"name": "A B", "email": "ab@example.com", "order": 1}],
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        agreement = (
            await db.exec(
                select(EsignAgreement).where(EsignAgreement.template_id == t.id)
            )
        ).one()
        assert [a["s3_key"] for a in agreement.attachments] == [own]

    @pytest.mark.asyncio
    async def test_agreement_request_attachment_traversal_rejected(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, other = two_carriers
        t = EsignTemplate(
            client_id=mine.id,
            name="T",
            category="contract",
            fields_definition={},
            status=EsignStatus.active,
            content_html="<p>hi</p>",
        )
        await t.save(db)
        resp = await client.post(
            f"/api/v1/carriers/{mine.id}/esign/agreements",
            json={
                "template_id": t.id,
                "entity_type": "driver",
                "entity_id": (await _carrier_driver(db, mine)).id,
                "signers": [{"name": "A B", "email": "ab@example.com", "order": 1}],
                "attachments": [
                    _att(f"esign/attachments/{mine.id}/../../clients/{other.id}/s.pdf")
                ],
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 400


class TestUploadThenCreateEndToEnd:
    @pytest.mark.asyncio
    async def test_uploaded_file_can_be_used_on_a_template_and_downloaded(
        self, client: AsyncClient, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        s3 = MagicMock()
        s3.upload_file.return_value = True
        s3.object_exists.return_value = True
        s3.get_presigned_download_url.return_value = "https://signed"
        with patch(_S3, return_value=s3):
            up = await client.post(
                f"/api/v1/carriers/{mine.id}/esign/attachments/upload",
                files={"file": ("contract.pdf", _PDF, "application/pdf")},
                headers=_auth(admin_token),
            )
            assert up.status_code == 201, up.text
            uploaded = up.json()

            created = await client.post(
                f"/api/v1/carriers/{mine.id}/esign/templates",
                json={
                    "name": "Uploaded",
                    "s3_key": uploaded["s3_key"],
                    "attachments": [uploaded],
                },
                headers=_auth(admin_token),
            )
            assert created.status_code == 201, created.text
            tid = created.json()["id"]

            dl = await client.get(
                f"/api/v1/carriers/{mine.id}/esign/templates/{tid}/download",
                headers=_auth(admin_token),
            )
        assert dl.status_code == 200
        assert dl.json()["url"] == "https://signed/"


class _FakeS3:
    """Just enough of the storage service: a dict of objects and a copy."""

    def __init__(self, objects: dict[str, bytes], fail_copy: bool = False):
        self.objects = dict(objects)
        self.fail_copy = fail_copy

    def copy_object(self, source_key: str, dest_key: str) -> bool:
        if self.fail_copy or source_key not in self.objects:
            return False
        self.objects[dest_key] = self.objects[source_key]
        return True


class TestCopiedTemplatesGetTheirOwnFile:
    async def _src(self, db, carrier, key, **kw) -> EsignTemplate:
        t = EsignTemplate(
            client_id=carrier.id if not kw.get("is_global") else None,
            name="Src",
            category="contract",
            s3_key=key,
            fields_definition={},
            status=EsignStatus.active,
            **kw,
        )
        await t.save(db)
        return t

    @pytest.mark.asyncio
    async def test_import_global_copies_file_into_carrier_prefix(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        src_key = "esign/templates/global/u1/lib.pdf"
        g = await self._src(db, mine, src_key, is_global=True, is_importable=True)
        fake = _FakeS3({src_key: b"pdf"})
        with patch(_S3, return_value=fake):
            resp = await client.post(
                f"/api/v1/carriers/{mine.id}/esign/templates/import/{g.id}",
                headers=_auth(admin_token),
            )
        assert resp.status_code in (200, 201), resp.text
        new_key = resp.json()["s3_key"]
        assert new_key.startswith(f"esign/attachments/{mine.id}/")
        assert new_key.endswith("-lib.pdf") and new_key != src_key
        assert fake.objects[new_key] == b"pdf" and src_key in fake.objects

    @pytest.mark.asyncio
    async def test_copy_own_template_reuses_own_file(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        key = f"esign/attachments/{mine.id}/u/a.pdf"
        t = await self._src(db, mine, key)
        fake = _FakeS3({key: b"x"})
        with patch(_S3, return_value=fake):
            resp = await client.post(
                f"/api/v1/carriers/{mine.id}/esign/templates/{t.id}/copy",
                headers=_auth(admin_token),
            )
        assert resp.status_code in (200, 201), resp.text
        assert resp.json()["s3_key"] == key
        assert len(fake.objects) == 1

    @pytest.mark.asyncio
    async def test_copy_global_template_gets_own_file(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        key = "esign/templates/global/u2/g.pdf"
        g = await self._src(db, mine, key, is_global=True)
        fake = _FakeS3({key: b"g"})
        with patch(_S3, return_value=fake):
            resp = await client.post(
                f"/api/v1/carriers/{mine.id}/esign/templates/{g.id}/copy",
                headers=_auth(admin_token),
            )
        assert resp.status_code in (200, 201), resp.text
        assert resp.json()["s3_key"].startswith(f"esign/attachments/{mine.id}/")

    @pytest.mark.asyncio
    async def test_failed_copy_stores_nothing_and_never_keeps_source_key(
        self, client: AsyncClient, db, two_carriers, admin_token
    ):
        mine, _ = two_carriers
        key = "esign/templates/global/u3/g.pdf"
        g = await self._src(db, mine, key, is_global=True, is_importable=True)
        before = len((await db.exec(select(EsignTemplate))).all())
        with patch(_S3, return_value=_FakeS3({key: b"g"}, fail_copy=True)):
            resp = await client.post(
                f"/api/v1/carriers/{mine.id}/esign/templates/import/{g.id}",
                headers=_auth(admin_token),
            )
        assert resp.status_code == 502
        assert len((await db.exec(select(EsignTemplate))).all()) == before

    def test_foreign_source_key_is_never_copied(self):
        from src.services.esign_storage_keys import (
            TemplateFileCopyError,
            copy_template_file_for_carrier,
        )

        fake = _FakeS3({"clients/9/secret.pdf": b"s"})
        with pytest.raises(TemplateFileCopyError):
            copy_template_file_for_carrier(
                fake, "clients/9/secret.pdf", source_client_id=5, dest_client_id=5
            )
        with pytest.raises(TemplateFileCopyError):
            copy_template_file_for_carrier(
                fake, "clients/9/../x.pdf", source_client_id=9, dest_client_id=5
            )
        assert len(fake.objects) == 1
