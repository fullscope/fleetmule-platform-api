"""POST/GET /carriers/{id}/documents/{doc_id}/examiner-verification.

The registry is never called: ``src.services.nrcme.verify_examiner`` is
replaced per test, and S3 is an in-memory fake.
"""

from datetime import UTC, date, datetime, timedelta
from io import BytesIO

import pytest
import pytest_asyncio
from fleetmule_core.integrations import nrcme
from fleetmule_core.models.carrier import (
    Alert,
    AlertSeverity,
    AlertStatus,
    UserClientMembership,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.medical_examiner_verification import (
    ExaminerVerificationSource,
    MedicalExaminerVerificationRecord,
)
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from httpx import AsyncClient
from pypdf import PdfReader, PdfWriter
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services import examiner_verification as service
from src.services import nrcme as nrcme_service
from tests.conftest import give_carrier_access, requires_registry_correction_core

NR = "1623249899"
OTHER_NR = "1111111111"
REGISTRY_TYPE = "FMCSA National Registry"

EXAMPLE_ROW = {
    "nationalRegistryNumber": NR,
    "firstName": "Jane",
    "lastName": "Doe",
    "medicalProfession": "Doctor of Medicine",
    "stateName": "Texas",
    "stateAbbr": "TX",
    "statusId": "1",
    "certificationDate": "2015-11-27",
    "removalDate": None,
    "allRemovalDates": "",
    "reinstatedDates": "",
    "displayContact": False,
}


def _pdf(pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_file(self, content: bytes, key: str, content_type: str = "") -> bool:
        self.objects[key] = content
        return True

    def download_file(self, key: str) -> bytes | None:
        return self.objects.get(key)


@pytest.fixture
def s3(monkeypatch) -> FakeS3:
    fake = FakeS3()
    monkeypatch.setattr("fleetmule_core.integrations.s3.get_s3_service", lambda: fake)
    return fake


@pytest.fixture
def lookups(monkeypatch) -> list[tuple[str, date | None]]:
    seen: list[tuple[str, date | None]] = []

    async def fake_verify(registry_number, *, exam_date=None):
        seen.append((registry_number, exam_date))
        examiner = nrcme.MedicalExaminer.from_api(
            {**EXAMPLE_ROW, "nationalRegistryNumber": registry_number}
        )
        return nrcme.MedicalExaminerVerification(
            registry_number=registry_number,
            found=True,
            examiner=examiner,
            certified_on_date=(
                nrcme.was_certified_on(examiner, exam_date) if exam_date else None
            ),
            checked_at=datetime.now(UTC),
        )

    monkeypatch.setattr(nrcme_service, "verify_examiner", fake_verify)
    return seen


@pytest.fixture
def rescans(monkeypatch) -> list[int]:
    seen: list[int] = []
    monkeypatch.setattr(
        "src.api.v1.endpoints.document_examiner_verification."
        "dispatch_compliance_rescan",
        seen.append,
    )
    return seen


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _document(
    db, carrier, driver, s3, *, document_type="Medical Card", pages=2, **fields
) -> EntityDocument:
    doc = EntityDocument(
        client_id=carrier.id,
        entity_type=EntityType.driver,
        entity_id=driver.id,
        document_type=document_type,
        status=DocumentStatus.valid,
        **fields,
    )
    await doc.save(db)
    key = f"docs/{doc.id}.pdf"
    s3.objects[key] = _pdf(pages)
    await EntityDocumentFile(
        document_id=doc.id,
        s3_key=key,
        filename="card.pdf",
        mime_type="application/pdf",
        size_bytes=10,
        is_primary=True,
    ).save(db)
    return doc


async def _setup(db: AsyncSession, user: User, usdot: str, s3: FakeS3):
    carrier = Client(name="NRCME Co", usdot_number=usdot)
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    driver = Driver(client_id=carrier.id, first_name="Rosa", last_name="Test")
    await driver.save(db)
    card = await _document(
        db,
        carrier,
        driver,
        s3,
        extracted_data={"registry_number": NR, "exam_date": "2026-03-01"},
    )
    return carrier, driver, card


def _url(carrier: Client, doc: EntityDocument) -> str:
    return f"/api/v1/carriers/{carrier.id}/documents/{doc.id}/examiner-verification"


async def _registry_docs(db: AsyncSession, carrier: Client) -> list[EntityDocument]:
    result = await db.exec(
        select(EntityDocument).where(
            EntityDocument.client_id == carrier.id,
            EntityDocument.document_type == REGISTRY_TYPE,
        )
    )
    return list(result.all())


async def _rows(db: AsyncSession, carrier: Client):
    result = await db.exec(
        select(MedicalExaminerVerificationRecord).where(
            MedicalExaminerVerificationRecord.client_id == carrier.id
        )
    )
    return list(result.all())


async def _files(db: AsyncSession, document_id: int) -> list[EntityDocumentFile]:
    result = await db.exec(
        select(EntityDocumentFile)
        .where(EntityDocumentFile.document_id == document_id)
        .order_by(EntityDocumentFile.id)
    )
    return list(result.all())


class TestVerifyDocumentExaminer:
    async def test_verify_files_pdf_and_persists_row(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, driver, card = await _setup(db, admin_user, "8470001", s3)
        r = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert r.status_code == 200, r.text
        body = r.json()
        assert lookups == [(NR, date(2026, 3, 1))]
        assert body["document_id"] == card.id
        assert body["driver_id"] == driver.id
        assert body["registry_number"] == NR
        assert body["exam_date"] == "2026-03-01"
        assert body["outcome"] == "verified"
        assert body["source"] == "manual"
        assert body["checked_by_user_id"] == admin_user.id
        assert body["examiner"]["full_name"] == "Jane Doe"
        assert rescans == [carrier.id]

        docs = await _registry_docs(db, carrier)
        assert [d.id for d in docs] == [body["generated_document_id"]]
        assert docs[0].entity_id == driver.id
        (file,) = await _files(db, docs[0].id)
        # verification page + the two card pages
        assert len(PdfReader(BytesIO(s3.objects[file.s3_key])).pages) == 3
        assert "Rosa" not in file.s3_key
        assert "Rosa" not in file.filename
        assert file.filename.startswith(f"fmcsa-national-registry-{NR}-")

    async def test_recheck_updates_row_and_adds_file_to_same_document(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470002", s3)
        first = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()
        second = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert second.status_code == 200, second.text
        assert second.json()["id"] == first["id"]
        assert second.json()["generated_document_id"] == first["generated_document_id"]
        assert len(lookups) == 2
        assert len(await _rows(db, carrier)) == 1
        docs = await _registry_docs(db, carrier)
        assert len(docs) == 1
        files = await _files(db, docs[0].id)
        assert len(files) == 2
        assert len({f.s3_key for f in files}) == 2
        assert [f.is_primary for f in files] == [False, True]

    async def test_body_overrides_get_their_own_row(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470003", s3)
        await client.post(_url(carrier, card), headers=_auth(admin_token))
        r = await client.post(
            _url(carrier, card),
            json={"registry_number": OTHER_NR, "exam_date": "2025-01-02"},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        assert r.json()["registry_number"] == OTHER_NR
        assert r.json()["exam_date"] == "2025-01-02"
        assert lookups[-1] == (OTHER_NR, date(2025, 1, 2))
        assert len(await _rows(db, carrier)) == 2
        assert len(await _registry_docs(db, carrier)) == 1

    async def test_card_without_extracted_number_uses_body(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, driver, _ = await _setup(db, admin_user, "8470004", s3)
        bare = await _document(db, carrier, driver, s3)
        missing = await client.post(_url(carrier, bare), headers=_auth(admin_token))
        assert missing.status_code == 422
        ok = await client.post(
            _url(carrier, bare),
            json={"registry_number": NR},
            headers=_auth(admin_token),
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["exam_date"] is None

    @pytest.mark.parametrize(
        "error", [nrcme.NrcmeAuthError, nrcme.NrcmeUnavailableError]
    )
    async def test_registry_failure_is_502_and_persists_nothing(
        self, client: AsyncClient, db, admin_user, admin_token, s3, monkeypatch, error
    ):
        async def failing(registry_number, *, exam_date=None):
            raise error(detail="CapSolver ERROR_KEY_DENIED_ACCESS")

        monkeypatch.setattr(nrcme_service, "verify_examiner", failing)
        carrier, _, card = await _setup(db, admin_user, "8470005", s3)
        r = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert r.status_code == 502
        assert "CapSolver" not in r.json()["detail"]
        assert await _rows(db, carrier) == []
        assert await _registry_docs(db, carrier) == []

    async def test_pdf_failure_still_returns_200_with_row(
        self,
        client: AsyncClient,
        db,
        admin_user,
        admin_token,
        s3,
        lookups,
        rescans,
        monkeypatch,
    ):
        async def boom(**_kwargs):
            raise RuntimeError("render failed")

        monkeypatch.setattr(service, "render_examiner_verification_pdf", boom)
        carrier, _, card = await _setup(db, admin_user, "8470006", s3)
        r = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert r.status_code == 200, r.text
        assert r.json()["generated_document_id"] is None
        assert len(await _rows(db, carrier)) == 1
        assert await _registry_docs(db, carrier) == []

    async def test_non_medical_document_is_422(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups
    ):
        carrier, driver, _ = await _setup(db, admin_user, "8470007", s3)
        other = await _document(
            db,
            carrier,
            driver,
            s3,
            document_type="CDL Front",
            extracted_data={"registry_number": NR},
        )
        r = await client.post(_url(carrier, other), headers=_auth(admin_token))
        assert r.status_code == 422
        assert lookups == []

    async def test_vehicle_document_is_422(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups
    ):
        carrier, _, _ = await _setup(db, admin_user, "8470008", s3)
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=1,
            document_type="Medical Card",
            status=DocumentStatus.valid,
            extracted_data={"registry_number": NR},
        )
        await doc.save(db)
        r = await client.post(_url(carrier, doc), headers=_auth(admin_token))
        assert r.status_code == 422
        assert lookups == []

    @pytest.mark.parametrize("bad", ["12345", "16232498ab", "12345678901"])
    async def test_bad_override_number_is_422(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, bad
    ):
        carrier, _, card = await _setup(db, admin_user, "8470009", s3)
        r = await client.post(
            _url(carrier, card),
            json={"registry_number": bad},
            headers=_auth(admin_token),
        )
        assert r.status_code == 422
        assert "detail" in r.json()
        assert lookups == []

    async def test_other_carriers_document_is_404(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups
    ):
        carrier, _, _ = await _setup(db, admin_user, "8470010", s3)
        _, _, foreign = await _setup(db, admin_user, "8470011", s3)
        for method in (client.post, client.get):
            r = await method(_url(carrier, foreign), headers=_auth(admin_token))
            assert r.status_code == 404
        assert lookups == []


class TestPermissions:
    async def _as(self, db, admin_user, test_user, usdot, s3, role):
        carrier, _, card = await _setup(db, admin_user, usdot, s3)
        await UserClientMembership(
            user_id=test_user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await assign_carrier_role(
            db, user=test_user, carrier_id=carrier.id, role_name=role, actor=admin_user
        )
        return carrier, card

    async def test_viewer_cannot_post_but_can_get(
        self, client: AsyncClient, db, admin_user, test_user, test_token, s3, lookups
    ):
        carrier, card = await self._as(
            db, admin_user, test_user, "8470020", s3, "viewer"
        )
        post = await client.post(_url(carrier, card), headers=_auth(test_token))
        assert post.status_code == 403
        assert lookups == []
        get = await client.get(_url(carrier, card), headers=_auth(test_token))
        assert get.status_code == 200
        assert get.json() is None

    async def test_role_without_documents_view_cannot_get(
        self, client: AsyncClient, db, admin_user, test_user, test_token, s3
    ):
        carrier, card = await self._as(
            db, admin_user, test_user, "8470021", s3, "fleet_manager"
        )
        r = await client.get(_url(carrier, card), headers=_auth(test_token))
        assert r.status_code == 403

    @pytest.mark.parametrize("role", ["recruiter", "driver_ops", "carrier_admin"])
    async def test_uploaders_can_post(
        self,
        client: AsyncClient,
        db,
        admin_user,
        test_user,
        test_token,
        s3,
        lookups,
        rescans,
        role,
    ):
        carrier, card = await self._as(
            db, admin_user, test_user, f"84700{len(role):02d}", s3, role
        )
        r = await client.post(_url(carrier, card), headers=_auth(test_token))
        assert r.status_code == 200, r.text
        assert r.json()["checked_by_user_id"] == test_user.id

    async def test_unauthenticated_is_401(self, client: AsyncClient):
        r = await client.post("/api/v1/carriers/1/documents/1/examiner-verification")
        assert r.status_code == 401


class TestGetAndEnrichment:
    async def test_get_returns_latest_for_card_and_generated_document(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470030", s3)
        posted = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()
        lookups.clear()
        generated = posted["generated_document_id"]
        for doc_id in (card.id, generated):
            url = (
                f"/api/v1/carriers/{carrier.id}/documents/{doc_id}"
                "/examiner-verification"
            )
            r = await client.get(url, headers=_auth(admin_token))
            assert r.status_code == 200
            assert r.json()["id"] == posted["id"]
        assert lookups == []

    async def test_get_without_verification_is_null(
        self, client: AsyncClient, db, admin_user, admin_token, s3
    ):
        carrier, _, card = await _setup(db, admin_user, "8470031", s3)
        r = await client.get(_url(carrier, card), headers=_auth(admin_token))
        assert r.status_code == 200
        assert r.json() is None

    async def test_documents_carry_examiner_verification(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, driver, card = await _setup(db, admin_user, "8470032", s3)
        other = await _document(db, carrier, driver, s3, document_type="CDL Front")
        posted = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()
        base = f"/api/v1/carriers/{carrier.id}/documents"

        listing = await client.get(f"{base}/", headers=_auth(admin_token))
        assert listing.status_code == 200, listing.text
        by_id = {d["id"]: d for d in listing.json()["items"]}
        assert by_id[card.id]["examiner_verification"]["id"] == posted["id"]
        generated = by_id[posted["generated_document_id"]]
        assert generated["examiner_verification"]["id"] == posted["id"]
        assert by_id[other.id]["examiner_verification"] is None

        one = await client.get(f"{base}/{card.id}", headers=_auth(admin_token))
        assert one.json()["examiner_verification"]["outcome"] == "verified"
        none = await client.get(f"{base}/{other.id}", headers=_auth(admin_token))
        assert none.json()["examiner_verification"] is None

        patched = await client.patch(
            f"{base}/{card.id}", json={"notes": "checked"}, headers=_auth(admin_token)
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["examiner_verification"]["id"] == posted["id"]


class TestRegistryDocumentReuse:
    async def _registry_doc(self, db, carrier, driver, **fields) -> EntityDocument:
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type=REGISTRY_TYPE,
            **fields,
        )
        await doc.save(db)
        return doc

    async def test_rejected_and_hand_uploaded_documents_are_not_reused(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, driver, card = await _setup(db, admin_user, "8470050", s3)
        rejected = await self._registry_doc(
            db, carrier, driver, status=DocumentStatus.rejected
        )
        hand = await self._registry_doc(
            db, carrier, driver, status=DocumentStatus.valid
        )
        r = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert r.status_code == 200, r.text
        generated = r.json()["generated_document_id"]
        assert generated not in (rejected.id, hand.id)
        assert await _files(db, rejected.id) == []
        assert await _files(db, hand.id) == []
        assert len(await _files(db, generated)) == 1

    async def test_rejected_generated_document_is_replaced(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470051", s3)
        first = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()
        old = await EntityDocument.find(db, first["generated_document_id"])
        old.status = DocumentStatus.rejected
        await old.save(db)
        second = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert second.status_code == 200, second.text
        assert second.json()["generated_document_id"] != old.id
        assert len(await _files(db, old.id)) == 1

    async def test_reused_document_is_made_valid_and_expiry_cleared(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470052", s3)
        first = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()
        doc = await EntityDocument.find(db, first["generated_document_id"])
        doc.status = DocumentStatus.expired
        doc.expiry_date = datetime(2020, 1, 1, tzinfo=UTC)
        await doc.save(db)
        second = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert second.json()["generated_document_id"] == doc.id
        await db.refresh(doc)
        assert doc.status == DocumentStatus.valid
        assert doc.expiry_date is None
        assert doc.reviewed_by_id == str(admin_user.id)
        assert doc.reviewed_at is not None


class TestFilingRobustness:
    async def test_three_checks_in_one_session_leave_one_primary(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470053", s3)
        for _ in range(3):
            r = await client.post(_url(carrier, card), headers=_auth(admin_token))
            assert r.status_code == 200, r.text
        (doc,) = await _registry_docs(db, carrier)
        files = await _files(db, doc.id)
        assert len(files) == 3
        assert len({f.s3_key for f in files}) == 3
        assert [f.is_primary for f in files] == [False, False, True]

    async def test_s3_failure_on_recheck_keeps_row_and_document(
        self,
        client: AsyncClient,
        db,
        admin_user,
        admin_token,
        s3,
        lookups,
        rescans,
        monkeypatch,
    ):
        carrier, _, card = await _setup(db, admin_user, "8470054", s3)
        first = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()

        def boom(*_args, **_kwargs):
            raise RuntimeError("s3 down")

        monkeypatch.setattr(s3, "upload_file", boom)
        r = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert r.status_code == 200, r.text
        assert r.json()["id"] == first["id"]
        assert r.json()["generated_document_id"] == first["generated_document_id"]
        assert len(await _rows(db, carrier)) == 1
        assert len(await _files(db, first["generated_document_id"])) == 1

    async def test_missing_source_file_still_produces_pdf(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470055", s3)
        s3.objects.pop(f"docs/{card.id}.pdf")
        r = await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert r.status_code == 200, r.text
        generated = r.json()["generated_document_id"]
        assert generated is not None
        (file,) = await _files(db, generated)
        assert len(PdfReader(BytesIO(s3.objects[file.s3_key])).pages) >= 1

    async def test_stored_result_is_used_when_lookup_not_forced(
        self, db, admin_user, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470056", s3)
        kwargs = {
            "client": carrier,
            "document": card,
            "source": ExaminerVerificationSource.upload,
            "user": None,
            "force_lookup": False,
        }
        first = await service.verify_document_examiner(db, **kwargs)
        second = await service.verify_document_examiner(db, **kwargs)
        assert first.id == second.id
        assert len(lookups) == 1

    async def test_document_of_another_carrier_is_refused(
        self, db, admin_user, s3, lookups
    ):
        _, _, card = await _setup(db, admin_user, "8470057", s3)
        other, _, _ = await _setup(db, admin_user, "8470058", s3)
        with pytest.raises(service.ExaminerVerificationNotApplicable):
            await service.verify_document_examiner(
                db,
                client=other,
                document=card,
                source=ExaminerVerificationSource.manual,
                user=None,
                force_lookup=True,
            )
        assert lookups == []


class TestMorePermissions:
    async def _as(self, db, admin_user, test_user, usdot, s3, role):
        carrier, _, card = await _setup(db, admin_user, usdot, s3)
        await UserClientMembership(
            user_id=test_user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await assign_carrier_role(
            db, user=test_user, carrier_id=carrier.id, role_name=role, actor=admin_user
        )
        return carrier, card

    @pytest.mark.parametrize(
        ("role", "usdot"),
        [
            ("recruiter", "8470060"),
            ("driver_ops", "8470061"),
            ("carrier_admin", "8470062"),
        ],
    )
    async def test_uploaders_can_get(
        self,
        client: AsyncClient,
        db,
        admin_user,
        test_user,
        test_token,
        s3,
        role,
        usdot,
    ):
        carrier, card = await self._as(db, admin_user, test_user, usdot, s3, role)
        r = await client.get(_url(carrier, card), headers=_auth(test_token))
        assert r.status_code == 200

    async def test_fleet_manager_cannot_post(
        self, client: AsyncClient, db, admin_user, test_user, test_token, s3, lookups
    ):
        carrier, card = await self._as(
            db, admin_user, test_user, "8470063", s3, "fleet_manager"
        )
        r = await client.post(_url(carrier, card), headers=_auth(test_token))
        assert r.status_code == 403
        assert lookups == []

    async def test_user_without_membership_is_refused(
        self, client: AsyncClient, db, admin_user, test_token, s3, lookups
    ):
        carrier, _, card = await _setup(db, admin_user, "8470064", s3)
        for method in (client.post, client.get):
            r = await method(_url(carrier, card), headers=_auth(test_token))
            assert r.status_code in (403, 404)
        assert lookups == []


class TestEnrichmentOnOtherEndpoints:
    async def test_label_endpoint_carries_examiner_verification(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470070", s3)
        posted = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()
        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/{card.id}/labels",
            json={"name": "reviewed"},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        assert r.json()["examiner_verification"]["id"] == posted["id"]

    async def test_global_document_read_stays_null(
        self, db, admin_user, s3, lookups, rescans
    ):
        from fleetmule_core.schemas.document import EntityDocumentRead

        carrier, _, card = await _setup(db, admin_user, "8470071", s3)
        await service.verify_document_examiner(
            db,
            client=carrier,
            document=card,
            source=ExaminerVerificationSource.manual,
            user=None,
            force_lookup=True,
        )
        read = EntityDocumentRead.model_validate(
            await EntityDocument.find(db, card.id), from_attributes=True
        )
        read.is_global = True
        (out,) = await service.attach_examiner_verification(
            db, client_id=carrier.id, documents=[read]
        )
        assert out.examiner_verification is None


def _lookup_with(status_id: str, *, checked_at=None):
    """A fake ``verify_examiner`` whose examiner has the given registry status."""

    async def fake_verify(registry_number, *, exam_date=None):
        examiner = nrcme.MedicalExaminer.from_api(
            {
                **EXAMPLE_ROW,
                "nationalRegistryNumber": registry_number,
                "statusId": status_id,
            }
        )
        return nrcme.MedicalExaminerVerification(
            registry_number=registry_number,
            found=True,
            examiner=examiner,
            certified_on_date=(
                nrcme.was_certified_on(examiner, exam_date) if exam_date else None
            ),
            checked_at=checked_at or datetime.now(UTC),
        )

    return fake_verify


def _verify_kwargs(carrier, card, *, force):
    return {
        "client": carrier,
        "document": card,
        "source": ExaminerVerificationSource.upload,
        "user": None,
        "force_lookup": force,
    }


class TestRescannedCardCopy:
    async def _rescan(self, db, carrier, driver, s3):
        return await _document(
            db,
            carrier,
            driver,
            s3,
            extracted_data={"registry_number": NR, "exam_date": "2026-03-01"},
        )

    async def test_rescanned_card_gets_its_own_row_with_one_lookup(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, driver, card = await _setup(db, admin_user, "8470070", s3)
        first = await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, card, force=False)
        )
        again = await self._rescan(db, carrier, driver, s3)

        copy = await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, again, force=False)
        )
        await db.commit()

        assert copy.id != first.id and copy.document_id == again.id
        assert copy.checked_at == first.checked_at
        assert copy.generated_document_id == first.generated_document_id
        assert len(lookups) == 1
        assert len(await _registry_docs(db, carrier)) == 1
        got = await client.get(_url(carrier, again), headers=_auth(admin_token))
        assert got.status_code == 200
        assert got.json()["id"] == copy.id

    async def test_a_rejected_card_is_never_the_source(
        self, db, admin_user, s3, lookups, rescans
    ):
        carrier, driver, card = await _setup(db, admin_user, "8470071", s3)
        await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, card, force=False)
        )
        card.status = DocumentStatus.rejected
        await card.save(db)
        again = await self._rescan(db, carrier, driver, s3)

        row = await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, again, force=False)
        )

        assert row.document_id == again.id
        assert len(lookups) == 2


class TestFilingGuards:
    async def test_only_a_registry_document_is_reused(self, db, admin_user, s3):
        carrier, driver, card = await _setup(db, admin_user, "8470072", s3)
        kw = {
            "client_id": carrier.id,
            "driver_id": driver.id,
            "entity_type": EntityType.driver,
        }
        registry = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type=REGISTRY_TYPE,
            status=DocumentStatus.valid,
        )
        assert service._is_reusable(registry, **kw) is True
        assert service._is_reusable(card, **kw) is False

    async def test_reuse_clears_a_future_expiry_too(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470073", s3)
        first = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()
        doc = await EntityDocument.find(db, first["generated_document_id"])
        doc.expiry_date = datetime.now(UTC) + timedelta(days=200)
        await doc.save(db)

        await client.post(_url(carrier, card), headers=_auth(admin_token))

        await db.refresh(doc)
        assert doc.expiry_date is None

    async def test_a_stale_lookup_files_no_pdf(
        self, db, admin_user, s3, lookups, rescans, monkeypatch
    ):
        carrier, _, card = await _setup(db, admin_user, "8470074", s3)
        await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, card, force=True)
        )
        before = dict(s3.objects)
        monkeypatch.setattr(
            nrcme_service,
            "verify_examiner",
            _lookup_with("2", checked_at=datetime.now(UTC) - timedelta(days=1)),
        )

        row = await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, card, force=True)
        )

        assert row.status != "removed"  # the stale answer was not applied
        assert s3.objects == before
        (doc,) = await _registry_docs(db, carrier)
        assert len(await _files(db, doc.id)) == 1

    async def test_a_rejected_documents_file_is_not_overwritten(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470075", s3)
        first = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()
        old = await EntityDocument.find(db, first["generated_document_id"])
        (old_file,) = await _files(db, old.id)
        original = s3.objects[old_file.s3_key]
        old.status = DocumentStatus.rejected
        await old.save(db)

        second = (
            await client.post(_url(carrier, card), headers=_auth(admin_token))
        ).json()

        (new_file,) = await _files(db, second["generated_document_id"])
        assert new_file.s3_key != old_file.s3_key
        assert s3.objects[old_file.s3_key] is original
        assert f"-{first['id']}-" in new_file.filename


class TestAlertAndTask:
    async def _alerts(self, db, carrier):
        r = await db.exec(select(Alert).where(Alert.client_id == carrier.id))
        return list(r.all())

    async def _tasks(self, db, carrier):
        r = await db.exec(select(Task).where(Task.client_id == carrier.id))
        return list(r.all())

    async def test_a_removed_result_raises_alert_and_task_in_the_request(
        self, client: AsyncClient, db, admin_user, admin_token, s3, rescans, monkeypatch
    ):
        monkeypatch.setattr(nrcme_service, "verify_examiner", _lookup_with("2"))
        carrier, driver, card = await _setup(db, admin_user, "8470076", s3)

        r = await client.post(_url(carrier, card), headers=_auth(admin_token))

        assert r.status_code == 200, r.text
        assert r.json()["outcome"] == "removed"
        (alert,) = await self._alerts(db, carrier)
        assert alert.category == "examiner:Medical Card"
        assert alert.severity == AlertSeverity.critical
        assert alert.status == AlertStatus.active
        (task,) = await self._tasks(db, carrier)
        assert task.ai_dedup_key == f"alert:{alert.id}"
        assert task.linked_entity_id == driver.id
        assert admin_user.id in task.assignee_ids
        for text in (alert.message, task.title, task.description or ""):
            assert "suspended" not in text.lower()
            assert "terminated" not in text.lower()

    async def test_a_later_verified_check_resolves_both(
        self, client: AsyncClient, db, admin_user, admin_token, s3, rescans, monkeypatch
    ):
        monkeypatch.setattr(nrcme_service, "verify_examiner", _lookup_with("2"))
        carrier, _, card = await _setup(db, admin_user, "8470077", s3)
        await client.post(_url(carrier, card), headers=_auth(admin_token))
        monkeypatch.setattr(nrcme_service, "verify_examiner", _lookup_with("1"))

        r = await client.post(_url(carrier, card), headers=_auth(admin_token))

        assert r.json()["outcome"] == "verified"
        (alert,) = await self._alerts(db, carrier)
        await db.refresh(alert)
        assert alert.status == AlertStatus.resolved
        (task,) = await self._tasks(db, carrier)
        await db.refresh(task)
        assert task.status == TaskStatus.done

    async def test_a_verified_first_check_raises_nothing(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8470078", s3)
        await client.post(_url(carrier, card), headers=_auth(admin_token))
        assert await self._alerts(db, carrier) == []
        assert await self._tasks(db, carrier) == []


class TestAlertSyncFailure:
    """The sync runs after the row and PDF are committed; its failure costs
    neither, and the caller can still read the row."""

    @pytest_asyncio.fixture(autouse=True)
    async def _rollback_only_expires(self, db, monkeypatch):
        """Stand in for a real rollback of just the failed sync.

        The shared ``db`` fixture joins the test's outer transaction, so a real
        ``rollback()`` would also wipe the test's setup and the "committed" row.
        What matters here is its ORM effect: every loaded object is expired.
        """

        async def rollback():
            db.expire_all()

        monkeypatch.setattr(db, "rollback", rollback)

    async def _alerts(self, db, carrier):
        r = await db.exec(select(Alert).where(Alert.client_id == carrier.id))
        return list(r.all())

    async def test_a_copied_bad_check_raises_the_alert_on_the_new_card(
        self, db, admin_user, s3, rescans, monkeypatch
    ):
        from fleetmule_core.services import compliance_service

        monkeypatch.setattr(nrcme_service, "verify_examiner", _lookup_with("2"))
        carrier, driver, card = await _setup(db, admin_user, "8470079", s3)
        real_sync = compliance_service.sync_examiner_alert

        async def broken(*_a, **_k):
            raise RuntimeError("alert sync down")

        # The first check stores its row but its alert sync fails: no alert yet.
        monkeypatch.setattr(compliance_service, "sync_examiner_alert", broken)
        await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, card, force=False)
        )
        await db.refresh(carrier)
        await db.refresh(driver)
        assert await self._alerts(db, carrier) == []
        monkeypatch.setattr(compliance_service, "sync_examiner_alert", real_sync)

        again = await _document(
            db,
            carrier,
            driver,
            s3,
            extracted_data={"registry_number": NR, "exam_date": "2026-03-01"},
        )
        copy = await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, again, force=False)
        )

        await db.refresh(carrier)
        assert copy.document_id == again.id
        (alert,) = await self._alerts(db, carrier)
        assert alert.category == "examiner:Medical Card"
        assert alert.status == AlertStatus.active

    async def test_a_failing_alert_sync_loses_neither_row_nor_pdf(
        self,
        client: AsyncClient,
        db,
        admin_user,
        admin_token,
        s3,
        lookups,
        rescans,
        monkeypatch,
    ):
        from fleetmule_core.services import compliance_service

        async def broken(*_a, **_k):
            raise RuntimeError("alert sync down")

        monkeypatch.setattr(compliance_service, "sync_examiner_alert", broken)
        carrier, _, card = await _setup(db, admin_user, "8470080", s3)

        r = await client.post(_url(carrier, card), headers=_auth(admin_token))

        assert r.status_code == 200, r.text
        assert r.json()["outcome"] == "verified"
        await db.refresh(carrier)
        assert len(await _rows(db, carrier)) == 1
        (doc,) = await _registry_docs(db, carrier)
        assert len(await _files(db, doc.id)) == 1

    async def test_a_failing_alert_sync_on_a_copy_still_returns_the_row(
        self, db, admin_user, s3, lookups, rescans, monkeypatch
    ):
        from fleetmule_core.services import compliance_service

        carrier, driver, card = await _setup(db, admin_user, "8470081", s3)
        await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, card, force=False)
        )
        again = await _document(
            db,
            carrier,
            driver,
            s3,
            extracted_data={"registry_number": NR, "exam_date": "2026-03-01"},
        )

        async def broken(*_a, **_k):
            raise RuntimeError("alert sync down")

        monkeypatch.setattr(compliance_service, "sync_examiner_alert", broken)
        copy = await service.verify_document_examiner(
            db, **_verify_kwargs(carrier, again, force=False)
        )

        await db.refresh(again)
        await db.refresh(carrier)
        assert copy.document_id == again.id
        assert copy.checked_at is not None
        assert len(await _rows(db, carrier)) == 2
        assert len(await _registry_docs(db, carrier)) == 1


THIRD_NR = "2222222222"
LOW_CONFIDENCE = 0.4
NEEDS_REVIEW_DETAIL = (
    "The National Registry number on this card couldn't be read clearly. "
    "Check the card and enter it below."
)


async def _card_data(client: AsyncClient, token: str, carrier, card) -> dict:
    r = await client.get(
        f"/api/v1/carriers/{carrier.id}/documents/{card.id}", headers=_auth(token)
    )
    assert r.status_code == 200, r.text
    return r.json()["extracted_data"]


async def _post(client: AsyncClient, token: str, carrier, card, body=None):
    return await client.post(_url(carrier, card), json=body, headers=_auth(token))


async def _make_low_confidence(db, card, **extra) -> None:
    card.extracted_data = {
        "registry_number": NR,
        "exam_date": "2026-03-01",
        "registry_number_confidence": LOW_CONFIDENCE,
        **extra,
    }
    await card.save(db)


@requires_registry_correction_core
class TestRegistryNumberCorrection:
    async def test_override_writes_back_number_date_confidence_and_marker(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480001", s3)
        r = await _post(
            client,
            admin_token,
            carrier,
            card,
            {"registry_number": f" {OTHER_NR} ", "exam_date": "2025-01-02"},
        )
        assert r.status_code == 200, r.text
        assert r.json()["registry_number"] == OTHER_NR
        assert lookups == [(OTHER_NR, date(2025, 1, 2))]

        data = await _card_data(client, admin_token, carrier, card)
        assert data["registry_number"] == OTHER_NR
        assert data["exam_date"] == "2025-01-02"
        assert data["registry_number_confidence"] == 1.0
        marker = data["registry_number_corrected"]
        assert marker["previous"] == NR
        assert marker["previous_exam_date"] == "2026-03-01"
        assert marker["by_user_id"] == admin_user.id
        assert datetime.fromisoformat(marker["at"]).tzinfo is not None

    async def test_exam_date_only_override_is_written_back(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480002", s3)
        r = await _post(client, admin_token, carrier, card, {"exam_date": "2025-05-05"})
        assert r.status_code == 200, r.text
        assert lookups == [(NR, date(2025, 5, 5))]

        data = await _card_data(client, admin_token, carrier, card)
        assert data["registry_number"] == NR
        assert data["exam_date"] == "2025-05-05"
        assert data["registry_number_corrected"]["previous"] == NR
        assert data["registry_number_corrected"]["previous_exam_date"] == "2026-03-01"

    async def test_second_correction_keeps_the_models_reading(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480003", s3)
        for number in (OTHER_NR, THIRD_NR):
            r = await _post(
                client, admin_token, carrier, card, {"registry_number": number}
            )
            assert r.status_code == 200, r.text

        data = await _card_data(client, admin_token, carrier, card)
        assert data["registry_number"] == THIRD_NR
        assert data["registry_number_corrected"]["previous"] == NR
        assert data["registry_number_corrected"]["previous_exam_date"] == "2026-03-01"

    async def test_same_values_on_a_confident_card_write_nothing(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480004", s3)
        card.extracted_data = {
            "registry_number": NR,
            "exam_date": "2026-03-01",
            "registry_number_confidence": 0.95,
        }
        await card.save(db)
        r = await _post(
            client,
            admin_token,
            carrier,
            card,
            {"registry_number": NR, "exam_date": "2026-03-01"},
        )
        assert r.status_code == 200, r.text
        assert lookups == [(NR, date(2026, 3, 1))]

        data = await _card_data(client, admin_token, carrier, card)
        assert "registry_number_corrected" not in data
        assert data["registry_number_confidence"] == 0.95

    async def test_confirming_a_low_confidence_reading_marks_it(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480005", s3)
        await _make_low_confidence(db, card)
        r = await _post(client, admin_token, carrier, card, {"registry_number": NR})
        assert r.status_code == 200, r.text
        assert lookups == [(NR, date(2026, 3, 1))]

        data = await _card_data(client, admin_token, carrier, card)
        assert data["registry_number"] == NR
        assert data["registry_number_confidence"] == 1.0
        assert data["registry_number_corrected"]["previous"] == NR

    async def test_typed_number_bypasses_the_low_confidence_gate(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480006", s3)
        await _make_low_confidence(db, card)
        r = await _post(
            client, admin_token, carrier, card, {"registry_number": OTHER_NR}
        )
        assert r.status_code == 200, r.text
        assert lookups == [(OTHER_NR, date(2026, 3, 1))]

    async def test_no_number_on_a_low_confidence_card_is_422_without_lookup(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480007", s3)
        await _make_low_confidence(db, card)
        for body in (None, {"exam_date": "2025-05-05"}):
            r = await _post(client, admin_token, carrier, card, body)
            assert r.status_code == 422, r.text
            assert r.json()["detail"] == NEEDS_REVIEW_DETAIL

        assert lookups == []
        assert await _rows(db, carrier) == []
        data = await _card_data(client, admin_token, carrier, card)
        assert "registry_number_corrected" not in data
        assert data["exam_date"] == "2026-03-01"

    async def test_invalid_override_is_422_and_writes_nothing(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480008", s3)
        before = await _card_data(client, admin_token, carrier, card)
        r = await _post(
            client,
            admin_token,
            carrier,
            card,
            {"registry_number": "12345", "exam_date": "2025-05-05"},
        )
        assert r.status_code == 422, r.text
        assert lookups == []
        assert await _card_data(client, admin_token, carrier, card) == before

    async def test_registry_failure_keeps_the_correction_and_stores_no_row(
        self, client: AsyncClient, db, admin_user, admin_token, s3, monkeypatch, rescans
    ):
        async def failing(registry_number, *, exam_date=None):
            raise nrcme.NrcmeUnavailableError(detail="503")

        monkeypatch.setattr(nrcme_service, "verify_examiner", failing)
        carrier, _, card = await _setup(db, admin_user, "8480009", s3)
        carrier_id, card_id = carrier.id, card.id
        r = await _post(
            client, admin_token, carrier, card, {"registry_number": OTHER_NR}
        )
        assert r.status_code == 502, r.text

        # Anything merely flushed would vanish here: only a commit survives.
        await db.rollback()
        stored = await EntityDocument.find(db, card_id)
        data = stored.extracted_data
        assert data["registry_number"] == OTHER_NR
        assert data["registry_number_corrected"]["previous"] == NR
        result = await db.exec(
            select(MedicalExaminerVerificationRecord).where(
                MedicalExaminerVerificationRecord.client_id == carrier_id
            )
        )
        assert list(result.all()) == []

    async def test_earlier_row_is_kept_and_latest_wins(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8480010", s3)
        first = await _post(client, admin_token, carrier, card)
        assert first.status_code == 200, first.text
        second = await _post(
            client, admin_token, carrier, card, {"registry_number": OTHER_NR}
        )
        assert second.status_code == 200, second.text

        assert {r.registry_number for r in await _rows(db, carrier)} == {NR, OTHER_NR}
        latest = await client.get(_url(carrier, card), headers=_auth(admin_token))
        assert latest.json()["id"] == second.json()["id"]
        assert latest.json()["registry_number"] == OTHER_NR


@requires_registry_correction_core
class TestCorrectionReadContract:
    async def test_document_get_returns_confidence_and_marker(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, _, card = await _setup(db, admin_user, "8490001", s3)
        await _make_low_confidence(db, card)
        before = await _card_data(client, admin_token, carrier, card)
        assert before["registry_number_confidence"] == LOW_CONFIDENCE
        assert "registry_number_corrected" not in before

        await _post(client, admin_token, carrier, card, {"registry_number": OTHER_NR})
        after = await _card_data(client, admin_token, carrier, card)
        assert after["registry_number_confidence"] == 1.0
        assert after["registry_number_corrected"]["previous"] == NR

    async def test_medical_card_list_returns_confidence_marker_and_verification(
        self, client: AsyncClient, db, admin_user, admin_token, s3, lookups, rescans
    ):
        carrier, driver, card = await _setup(db, admin_user, "8490002", s3)
        await _document(db, carrier, driver, s3, document_type="CDL Front")
        await _make_low_confidence(db, card)
        await _post(client, admin_token, carrier, card, {"registry_number": OTHER_NR})

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/documents/"
            "?entity_type=driver&document_type=Medical%20card",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        items = r.json()["items"]
        assert [i["id"] for i in items] == [card.id]
        row = items[0]
        assert row["extracted_data"]["registry_number_confidence"] == 1.0
        assert row["extracted_data"]["registry_number_corrected"]["previous"] == NR
        assert row["examiner_verification"]["registry_number"] == OTHER_NR


class TestOlderCore:
    async def test_without_core_helpers_override_stays_one_shot(
        self,
        client: AsyncClient,
        db,
        admin_user,
        admin_token,
        s3,
        lookups,
        rescans,
        monkeypatch,
    ):
        for name in ("registry_number_needs_review", "correct_registry_number"):
            monkeypatch.delattr(service.store, name, raising=False)
        carrier, _, card = await _setup(db, admin_user, "8490003", s3)
        r = await _post(
            client, admin_token, carrier, card, {"registry_number": OTHER_NR}
        )
        assert r.status_code == 200, r.text
        assert lookups == [(OTHER_NR, date(2026, 3, 1))]

        data = await _card_data(client, admin_token, carrier, card)
        assert data["registry_number"] == NR
        assert "registry_number_corrected" not in data
