"""Integration tests for carrier document export (collection, routes, worker)."""

from __future__ import annotations

import io
import json
import zipfile
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from celery.exceptions import SoftTimeLimitExceeded
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.dispute import Dispute, DisputeDocument
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle
from fleetmule_core.models.esign import EsignAgreement, EsignArtifact, EsignTemplate
from fleetmule_core.models.fmcsa import FmcsaInspection
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimEventAttachment,
    ClaimEventType,
    Incident,
    IncidentAttachment,
    IncidentAttachmentScope,
    IncidentClaim,
)
from fleetmule_core.models.notification import UserNotification
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash
from src.services import document_export as export
from src.services.document_export import ExportCategory
from src.workers.tasks import document_export as task
from tests.conftest import give_carrier_access
from tests.fakes import FakeRedis

ALL = set(ExportCategory)
URL = "/api/v1/carriers/{}/documents/exports"


# ── Seeding ──────────────────────────────────────────────────────────────


async def _carrier(db: AsyncSession, usdot: str, name: str = "Export Co") -> Client:
    c = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await c.save(db)
    return c


async def _doc(
    db: AsyncSession,
    carrier: Client,
    entity_type: EntityType,
    entity_id: int | None,
    doc_type: str,
    filename: str,
    *,
    s3_key: str | None = None,
) -> EntityDocumentFile:
    doc = EntityDocument(
        client_id=carrier.id,
        entity_type=entity_type,
        entity_id=entity_id,
        document_type=doc_type,
        status=DocumentStatus.pending_review,
        issue_date=datetime(2026, 1, 2, tzinfo=UTC),
    )
    await doc.save(db)
    f = EntityDocumentFile(
        document_id=doc.id,
        s3_key=s3_key or f"clients/{carrier.id}/{entity_type.value}/{filename}",
        filename=filename,
        mime_type="application/pdf",
        size_bytes=3,
    )
    await f.save(db)
    return f


async def _agreement(
    db: AsyncSession,
    carrier: Client,
    driver_id: int,
    *,
    status: str = "completed",
    s3_key: str | None = None,
) -> EsignArtifact:
    template = EsignTemplate(
        client_id=carrier.id,
        name="Lease",
        category="contract",
        s3_key="templates/lease.pdf",
        fields_definition={},
    )
    await template.save(db)
    agreement = EsignAgreement(
        client_id=carrier.id,
        template_id=template.id,
        name="Lease agreement",
        entity_type="driver",
        entity_id=driver_id,
        status=status,
        completed_at=datetime(2026, 9, 1, tzinfo=UTC),
    )
    await agreement.save(db)
    artifact = EsignArtifact(
        agreement_id=agreement.id,
        type="final_pdf",
        # The layout public signing files every artifact under.
        s3_key=s3_key or f"esign/agreements/{agreement.uuid}/document.pdf",
        filename="lease-signed.pdf",
        size_bytes=3,
    )
    await artifact.save(db)
    # The e-sign trail is not a document and must never be exported.
    await EsignArtifact(
        agreement_id=agreement.id,
        type="audit_log",
        s3_key=f"esign/{carrier.id}/{agreement.id}/audit.pdf",
        filename="audit.pdf",
        size_bytes=3,
    ).save(db)
    return artifact


async def _seed_one_of_each(db: AsyncSession, carrier: Client) -> dict:
    """One file per category, from every store."""
    driver = Driver(
        client_id=carrier.id,
        first_name="Jo",
        last_name="Doe",
        status=DriverStatus.active,
    )
    await driver.save(db)
    vehicle = Vehicle(client_id=carrier.id, unit_number="TRK-9")
    await vehicle.save(db)
    insp = FmcsaInspection(
        client_id=carrier.id,
        carrier_usdot=carrier.usdot_number,
        report_number=f"RPT-{carrier.id}",
        inspection_date=date(2026, 8, 1),
        driver_id=driver.id,
    )
    await insp.save(db)
    dispute = Dispute(
        client_id=carrier.id,
        violation_code="393.9A",
        opened_at=datetime.now(UTC),
    )
    await dispute.save(db)
    await DisputeDocument(
        dispute_id=dispute.id,
        s3_key=f"clients/{carrier.id}/disputes/{dispute.id}/letter.pdf",
        filename="letter.pdf",
        mime_type="application/pdf",
        size_bytes=3,
    ).save(db)
    incident = Incident(
        client_id=carrier.id,
        incident_number=f"INC-{carrier.id}",
        incident_datetime=datetime(2026, 5, 1, tzinfo=UTC),
    )
    await incident.save(db)
    await IncidentAttachment(
        incident_id=incident.id,
        scope=IncidentAttachmentScope.cargo,
        s3_key=f"clients/{carrier.id}/incidents/{incident.id}/cargo.jpg",
        filename="cargo.jpg",
        size_bytes=3,
    ).save(db)
    claim = IncidentClaim(incident_id=incident.id)
    await claim.save(db)
    event = ClaimEvent(claim_id=claim.id, event_type=ClaimEventType.internal_note)
    await event.save(db)
    await ClaimEventAttachment(
        event_id=event.id,
        s3_key=f"clients/{carrier.id}/claims/{event.id}/estimate.pdf",
        filename="estimate.pdf",
        size_bytes=3,
    ).save(db)
    # A claim attachment recorded before its upload landed has no object.
    await ClaimEventAttachment(event_id=event.id, filename="pending.pdf").save(db)
    await _agreement(db, carrier, driver.id)
    await _agreement(db, carrier, driver.id, status="voided")

    await _doc(db, carrier, EntityType.driver, driver.id, "CDL Front", "cdl.pdf")
    await _doc(db, carrier, EntityType.vehicle, vehicle.id, "Registration", "reg.pdf")
    await _doc(db, carrier, EntityType.inspection, insp.id, "Inspection", "insp.pdf")
    await _doc(db, carrier, EntityType.carrier, carrier.id, "MC authority", "mc.pdf")
    return {
        "driver": driver,
        "vehicle": vehicle,
        "inspection": insp,
        "dispute": dispute,
        "incident": incident,
    }


async def _seed_neighbour(db: AsyncSession, carrier: Client) -> None:
    """Another carrier holding a file in every store, none of which may leak."""
    other = await _carrier(db, f"9{carrier.usdot_number[1:]}", name="Neighbour")
    await _seed_one_of_each(db, other)


async def _user_with_role(db: AsyncSession, carrier: Client, role: str) -> User:
    user = User(
        email=f"{role}-{carrier.id}@example.com",
        first_name="Role",
        last_name="Tester",
        hashed_password=get_password_hash("pass123"),
        is_active=True,
    )
    await user.save(db)
    carrier_role = (
        await db.exec(select(CarrierRole).where(CarrierRole.name == role))
    ).one()
    db.add(
        UserCarrierRole(
            user_id=user.id, carrier_id=carrier.id, carrier_role_id=carrier_role.id
        )
    )
    await db.commit()
    return user


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
    return {"Authorization": f"Bearer {token}"}


def _job(carrier: Client, user: User, **fields) -> dict:
    return {
        "export_id": "e1",
        "client_id": carrier.id,
        "user_id": user.id,
        "categories": ["dq"],
        "status": export.STATUS_QUEUED,
        "created_at": export.now_iso(),
        **fields,
    }


@pytest.fixture
def fake_redis():
    redis = FakeRedis()
    with (
        patch("src.api.v1.endpoints.document_exports.make_redis", return_value=redis),
        patch("src.workers.tasks.document_export.make_redis", return_value=redis),
    ):
        yield redis


@pytest.fixture
def enqueued():
    with patch("src.workers.tasks.document_export.build_document_export.delay") as d:
        yield d


@pytest.fixture
def presign():
    s3 = MagicMock()
    s3.get_presigned_download_url.return_value = "https://s3.example/zip"
    with patch("src.api.v1.endpoints.document_exports.get_s3_service", return_value=s3):
        yield s3


# ── What is collected ────────────────────────────────────────────────────


class TestCollectItems:
    async def test_every_category_is_collected_for_this_carrier_only(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, "3100001")
        await give_carrier_access(db, admin_user, carrier)
        s = await _seed_one_of_each(db, carrier)
        await _seed_neighbour(db, carrier)

        items = await export.collect_items(db, carrier, admin_user, ALL)

        d, v, i = s["driver"].id, s["vehicle"].id, s["inspection"].id
        disp, inc = s["dispute"].id, s["incident"].id
        assert sorted(item.path for item in items) == sorted(
            [
                f"DQ files/Jo Doe (#{d})/CDL Front/cdl.pdf",
                f"Vehicle and maintenance files/TRK-9 (#{v})/Registration/reg.pdf",
                f"Inspection files/Jo Doe - 2026-08-01 RPT-{carrier.id} (#{i})"
                "/Inspection/insp.pdf",
                "Company files/MC authority/mc.pdf",
                f"Dispute files/Dispute 393.9A (#{disp})/letter.pdf",
                f"Incident and claim files/2026-05-01 INC-{carrier.id} (#{inc})"
                "/Cargo/cargo.jpg",
                f"Incident and claim files/2026-05-01 INC-{carrier.id} (#{inc})"
                "/Claim/estimate.pdf",
                f"Signed agreements/Jo Doe (#{d})/Lease agreement/lease-signed.pdf",
            ]
        )
        # An agreement's key names its uuid, not the carrier; the paths above
        # already show the neighbour's agreement is not among them.
        assert all(
            f"/{carrier.id}/" in item.s3_key
            for item in items
            if not item.s3_key.startswith("esign/agreements/")
        )

    async def test_a_signed_agreement_filed_on_a_record_is_exported_once(
        self, db: AsyncSession, admin_user: User
    ):
        """Linking files the final PDF as a document under the same key."""
        carrier = await _carrier(db, "3100002")
        await give_carrier_access(db, admin_user, carrier)
        driver = Driver(
            client_id=carrier.id,
            first_name="Al",
            last_name="Bo",
            status=DriverStatus.active,
        )
        await driver.save(db)
        artifact = await _agreement(db, carrier, driver.id)
        await _doc(
            db,
            carrier,
            EntityType.driver,
            driver.id,
            "Lease",
            "lease-signed.pdf",
            s3_key=artifact.s3_key,
        )

        both = await export.collect_items(
            db, carrier, admin_user, {ExportCategory.dq, ExportCategory.esign}
        )
        only_signed = await export.collect_items(
            db, carrier, admin_user, {ExportCategory.esign}
        )

        assert [i.category for i in both] == [ExportCategory.dq]
        assert [i.category for i in only_signed] == [ExportCategory.esign]

    async def test_the_estimate_counts_what_is_collected(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, "3100003")
        await give_carrier_access(db, admin_user, carrier)
        await _seed_one_of_each(db, carrier)
        await _seed_neighbour(db, carrier)

        for category in ExportCategory:
            items = await export.collect_items(db, carrier, admin_user, {category})
            count, size = await export.estimate(db, carrier.id, {category})
            assert (count, size) == (len(items), 3 * len(items)), category
        assert await export.estimate(db, carrier.id, ALL) == (8, 24)

    async def test_a_document_linked_to_nothing_lands_in_unassigned(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, "3100004")
        await give_carrier_access(db, admin_user, carrier)
        await _doc(db, carrier, EntityType.driver, None, "Medical Card", "med.pdf")

        items = await export.collect_items(db, carrier, admin_user, ALL)
        assert [i.path for i in items] == ["DQ files/Unassigned/Medical Card/med.pdf"]
        assert items[0].status == "Pending review"
        assert items[0].issue_date == date(2026, 1, 2)

    async def test_unit_numbers_are_withheld_without_fleet_view(self, db: AsyncSession):
        """Same rule as the counts endpoint: a unit number is fleet.view data."""
        carrier = await _carrier(db, "3100005")
        s = await _seed_one_of_each(db, carrier)
        recruiter = await _user_with_role(db, carrier, "recruiter")

        items = await export.collect_items(
            db, carrier, recruiter, {ExportCategory.vehicle}
        )
        assert [i.entity_label for i in items] == [f"Vehicle #{s['vehicle'].id}"]


# ── Starting an export ───────────────────────────────────────────────────


class TestStartExport:
    async def test_starts_a_job_and_queues_it(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        fake_redis,
        enqueued,
    ):
        carrier = await _carrier(db, "3200001")
        await give_carrier_access(db, admin_user, carrier)
        await _seed_one_of_each(db, carrier)

        resp = await client.post(
            URL.format(carrier.id),
            json={"categories": ["inspection", "dq"]},
            headers=_auth(admin_user),
        )

        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["status"] == "queued"
        assert body["categories"] == ["dq", "inspection"]
        assert body["expected_file_count"] == 2
        assert body["download_url"] is None
        enqueued.assert_called_once_with(body["export_id"])
        assert fake_redis.kv[export.ACTIVE_KEY] == body["export_id"]

        latest = await client.get(
            URL.format(carrier.id) + "/latest", headers=_auth(admin_user)
        )
        assert latest.status_code == 200
        assert latest.json()["export_id"] == body["export_id"]

    async def test_the_same_carrier_is_told_to_wait_for_its_own(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        fake_redis,
        enqueued,
    ):
        carrier = await _carrier(db, "3200002")
        await give_carrier_access(db, admin_user, carrier)
        await _seed_one_of_each(db, carrier)
        url, body = URL.format(carrier.id), {"categories": ["dq"]}

        first = await client.post(url, json=body, headers=_auth(admin_user))
        second = await client.post(url, json=body, headers=_auth(admin_user))

        assert first.status_code == 202
        assert second.status_code == 409
        assert "for this carrier" in second.json()["detail"]
        assert enqueued.call_count == 1

    async def test_another_carrier_is_told_to_retry_without_being_told_whose(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        fake_redis,
        enqueued,
    ):
        """One export runs platform-wide; the other tenant learns only that."""
        first_carrier = await _carrier(db, "3200003", name="First")
        second_carrier = await _carrier(db, "3200004", name="Second")
        for c in (first_carrier, second_carrier):
            await give_carrier_access(db, admin_user, c)
            await _seed_one_of_each(db, c)
        body = {"categories": ["dq"]}

        first = await client.post(
            URL.format(first_carrier.id), json=body, headers=_auth(admin_user)
        )
        second = await client.post(
            URL.format(second_carrier.id), json=body, headers=_auth(admin_user)
        )

        assert first.status_code == 202
        assert second.status_code == 429
        assert second.headers["Retry-After"] == "120"
        assert second.json()["detail"] == (
            "Another export is being prepared. Try again in a few minutes."
        )
        assert enqueued.call_count == 1

    async def test_categories_outside_documents_need_their_own_permission(
        self, client: AsyncClient, db: AsyncSession, fake_redis, enqueued
    ):
        carrier = await _carrier(db, "3200005")
        await _seed_one_of_each(db, carrier)
        recruiter = await _user_with_role(db, carrier, "recruiter")
        url = URL.format(carrier.id)

        refused = await client.post(
            url,
            json={"categories": ["dq", "dispute", "incident", "esign"]},
            headers=_auth(recruiter),
        )
        allowed = await client.post(
            url, json={"categories": ["dq"]}, headers=_auth(recruiter)
        )

        assert refused.status_code == 403
        # Named as the user knows them, not by permission key.
        assert refused.json()["detail"] == (
            "You do not have access to export: Dispute files, Signed agreements, "
            "Incident and claim files."
        )
        assert allowed.status_code == 202
        assert enqueued.call_count == 1

    async def test_a_role_without_documents_view_is_refused(
        self, client: AsyncClient, db: AsyncSession, fake_redis, enqueued
    ):
        carrier = await _carrier(db, "3200006")
        await _seed_one_of_each(db, carrier)
        fleet_manager = await _user_with_role(db, carrier, "fleet_manager")

        resp = await client.post(
            URL.format(carrier.id),
            json={"categories": ["vehicle"]},
            headers=_auth(fleet_manager),
        )
        assert resp.status_code == 403
        enqueued.assert_not_called()

    async def test_nothing_to_export_is_refused_before_anything_is_queued(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        fake_redis,
        enqueued,
    ):
        carrier = await _carrier(db, "3200007")
        await give_carrier_access(db, admin_user, carrier)
        url, auth = URL.format(carrier.id), _auth(admin_user)

        no_files = await client.post(url, json={"categories": ["dq"]}, headers=auth)
        no_categories = await client.post(url, json={"categories": []}, headers=auth)
        unknown = await client.post(
            url, json={"categories": ["dq", "maintenance"]}, headers=auth
        )

        assert no_files.status_code == 422
        assert no_files.json()["detail"] == (
            "There are no files in the selected categories."
        )
        assert no_categories.status_code == 422
        assert unknown.status_code == 422
        enqueued.assert_not_called()
        assert fake_redis.kv == {}

    async def test_over_the_ceiling_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        fake_redis,
        enqueued,
        monkeypatch,
    ):
        carrier = await _carrier(db, "3200008")
        await give_carrier_access(db, admin_user, carrier)
        await _seed_one_of_each(db, carrier)
        monkeypatch.setattr(export, "MAX_EXPORT_BYTES", 5)

        resp = await client.post(
            URL.format(carrier.id),
            json={"categories": ["dq", "vehicle"]},
            headers=_auth(admin_user),
        )
        assert resp.status_code == 413
        enqueued.assert_not_called()
        assert export.ACTIVE_KEY not in fake_redis.kv

    async def test_a_failed_enqueue_is_recorded_and_frees_the_slot(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        fake_redis,
        enqueued,
    ):
        carrier = await _carrier(db, "3200009")
        await give_carrier_access(db, admin_user, carrier)
        await _seed_one_of_each(db, carrier)
        enqueued.side_effect = ConnectionError("broker down")

        resp = await client.post(
            URL.format(carrier.id),
            json={"categories": ["dq"]},
            headers=_auth(admin_user),
        )

        assert resp.status_code == 503
        latest = await client.get(
            URL.format(carrier.id) + "/latest", headers=_auth(admin_user)
        )
        # Recorded, so reopening the dialog shows why rather than "preparing".
        assert latest.json()["status"] == "failed"
        assert export.ACTIVE_KEY not in fake_redis.kv


# ── Reading an export ────────────────────────────────────────────────────


class TestGetExport:
    async def test_only_the_requester_sees_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, fake_redis
    ):
        carrier = await _carrier(db, "3300001")
        await give_carrier_access(db, admin_user, carrier)
        colleague = await _user_with_role(db, carrier, "carrier_admin")
        await export.save_job(fake_redis, _job(carrier, admin_user, status="running"))
        url = URL.format(carrier.id) + "/e1"

        mine = await client.get(url, headers=_auth(admin_user))
        theirs = await client.get(url, headers=_auth(colleague))

        assert mine.status_code == 200
        assert mine.json()["status"] == "running"
        assert theirs.status_code == 404

    async def test_an_export_from_another_carrier_is_not_found(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, fake_redis
    ):
        carrier = await _carrier(db, "3300002")
        other = await _carrier(db, "3300003")
        await give_carrier_access(db, admin_user, carrier)
        await export.save_job(fake_redis, _job(other, admin_user, status="succeeded"))

        resp = await client.get(
            URL.format(carrier.id) + "/e1", headers=_auth(admin_user)
        )
        assert resp.status_code == 404

    async def test_an_export_nothing_is_carrying_reads_as_failed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, fake_redis
    ):
        """A lost message or a killed worker must not read as "preparing" all day."""
        carrier = await _carrier(db, "3300004")
        await give_carrier_access(db, admin_user, carrier)
        long_ago = (
            datetime.now(UTC) - timedelta(seconds=export.ACTIVE_TTL_SECONDS + 60)
        ).isoformat()
        await export.save_job(
            fake_redis, _job(carrier, admin_user, created_at=long_ago)
        )

        resp = await client.get(
            URL.format(carrier.id) + "/e1", headers=_auth(admin_user)
        )
        assert resp.json()["status"] == "failed"
        assert resp.json()["error"] == export.ABANDONED

    async def test_a_built_export_carries_a_short_lived_link(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        fake_redis,
        presign,
    ):
        carrier = await _carrier(db, "3300005")
        await give_carrier_access(db, admin_user, carrier)
        await export.save_job(
            fake_redis,
            _job(
                carrier,
                admin_user,
                status="succeeded",
                s3_key="document-exports/1/e1.zip",
                filename="Export Co documents 2026-09-28.zip",
            ),
        )

        resp = await client.get(
            URL.format(carrier.id) + "/e1", headers=_auth(admin_user)
        )

        assert resp.json()["download_url"] == "https://s3.example/zip"
        presign.get_presigned_download_url.assert_called_once_with(
            "document-exports/1/e1.zip",
            expiration=export.DOWNLOAD_URL_TTL_SECONDS,
            filename="Export Co documents 2026-09-28.zip",
        )

    async def test_no_link_once_the_requester_lost_a_category(
        self, client: AsyncClient, db: AsyncSession, fake_redis, presign
    ):
        """The link reads every file in the zip, so it asks what the build asked."""
        carrier = await _carrier(db, "3300006")
        recruiter = await _user_with_role(db, carrier, "recruiter")
        await export.save_job(
            fake_redis,
            _job(
                carrier,
                recruiter,
                categories=["dispute"],
                status="succeeded",
                s3_key="document-exports/1/e1.zip",
            ),
        )

        resp = await client.get(
            URL.format(carrier.id) + "/e1", headers=_auth(recruiter)
        )

        assert resp.json()["status"] == "failed"
        assert resp.json()["download_url"] is None
        presign.get_presigned_download_url.assert_not_called()


# ── Building one ─────────────────────────────────────────────────────────


def _worker_db(db: AsyncSession):
    @asynccontextmanager
    async def _ctx():
        yield db

    return patch("src.workers.tasks.document_export.get_async_db", _ctx)


async def _notifications(db: AsyncSession, user: User) -> list[UserNotification]:
    rows = await db.exec(
        select(UserNotification).where(UserNotification.user_id == user.id)
    )
    return list(rows.all())


def _stored(redis: FakeRedis) -> dict:
    return json.loads(redis.kv[export.JOB_KEY.format(export_id="e1")])


class TestBuildExport:
    async def test_builds_uploads_records_and_tells_the_requester(
        self, db: AsyncSession, admin_user: User, fake_redis, mock_s3
    ):
        bucket = mock_s3.list_buckets()["Buckets"][0]["Name"]
        carrier = await _carrier(db, "3400001")
        await give_carrier_access(db, admin_user, carrier)
        await _seed_one_of_each(db, carrier)
        await _seed_neighbour(db, carrier)
        items = await export.collect_items(db, carrier, admin_user, ALL)
        for item in items:
            if item.filename != "reg.pdf":  # one file missing from storage
                mock_s3.put_object(Bucket=bucket, Key=item.s3_key, Body=b"abc")
        await export.save_job(
            fake_redis, _job(carrier, admin_user, categories=sorted(ALL))
        )
        await export.claim_slot(fake_redis, "e1")
        fake_redis.ttls[export.ACTIVE_KEY] = 5

        with _worker_db(db):
            await task.build_export("e1", mock_s3, bucket)

        job = _stored(fake_redis)
        assert job["status"] == "succeeded"
        assert job["started_at"]
        assert (job["file_count"], job["missing_count"]) == (7, 1)
        today = f"{datetime.now(UTC):%Y-%m-%d}"
        assert job["filename"] == f"Export Co documents {today}.zip"
        # Time spent queued is not taken out of the run's slot.
        assert fake_redis.ttls[export.ACTIVE_KEY] == export.ACTIVE_TTL_SECONDS
        body = mock_s3.get_object(Bucket=bucket, Key=job["s3_key"])["Body"].read()
        names = zipfile.ZipFile(io.BytesIO(body)).namelist()
        assert len(names) == 8
        assert names[-1] == "index.csv"
        (note,) = await _notifications(db, admin_user)
        assert note.title == "Document export ready"
        assert note.action_url == (
            f"/carriers/{carrier.id}/compliance/documents?export=open"
        )

    async def test_a_requester_who_lost_access_gets_nothing(
        self, db: AsyncSession, fake_redis, mock_s3
    ):
        bucket = mock_s3.list_buckets()["Buckets"][0]["Name"]
        carrier = await _carrier(db, "3400002")
        await _seed_one_of_each(db, carrier)
        recruiter = await _user_with_role(db, carrier, "recruiter")
        # Queued with disputes (as if the role had them), then asked again here.
        await export.save_job(
            fake_redis, _job(carrier, recruiter, categories=["dispute"])
        )

        with _worker_db(db):
            await task.build_export("e1", mock_s3, bucket)

        job = _stored(fake_redis)
        assert (job["status"], job["error"]) == ("failed", task.NO_ACCESS)
        assert "s3_key" not in job
        listed = mock_s3.list_objects_v2(Bucket=bucket, Prefix=export.S3_PREFIX)
        assert listed.get("KeyCount", 0) == 0
        (note,) = await _notifications(db, recruiter)
        assert (note.title, note.message) == ("Document export failed", task.NO_ACCESS)

    @pytest.mark.parametrize(
        "fields",
        [
            {"status": "running", "started_at": export.now_iso()},
            {"status": "succeeded"},
            {"status": "failed"},
            {
                "created_at": (
                    datetime.now(UTC)
                    - timedelta(seconds=export.ACTIVE_TTL_SECONDS + 60)
                ).isoformat()
            },
        ],
        ids=["running", "succeeded", "failed", "abandoned"],
    )
    async def test_only_a_queued_job_is_built(
        self, db: AsyncSession, admin_user: User, fake_redis, fields
    ):
        carrier = await _carrier(db, "3400003")
        await export.save_job(fake_redis, _job(carrier, admin_user, **fields))
        with patch.object(task, "_collect") as collect:
            await task.build_export("e1", object(), "bucket")
        collect.assert_not_called()


class TestBuildTask:
    """The Celery wrapper: the one frame a soft time limit always reaches."""

    def _run(self, build):
        with (
            patch.object(task, "build_export", build),
            patch.object(task, "get_s3_service"),
            patch.object(task, "_notify") as notify,
        ):
            task.build_document_export.run("e1")
        return notify

    @staticmethod
    async def _times_out(*_a, **_kw):
        raise SoftTimeLimitExceeded

    @staticmethod
    def _seed(redis: FakeRedis, status: str, holder: str = "e1") -> None:
        redis.kv[export.JOB_KEY.format(export_id="e1")] = json.dumps(
            {"export_id": "e1", "client_id": 5, "user_id": 1, "status": status}
        )
        redis.kv[export.ACTIVE_KEY] = holder

    def test_a_timeout_is_recorded_told_and_frees_the_slot(self, fake_redis):
        self._seed(fake_redis, "running")

        notify = self._run(self._times_out)

        job = _stored(fake_redis)
        assert (job["status"], job["error"]) == ("failed", task.TOO_LONG)
        assert export.ACTIVE_KEY not in fake_redis.kv
        notify.assert_called_once()

    def test_a_timeout_after_the_zip_was_recorded_leaves_it_built(self, fake_redis):
        """The signal can land while the success notification saves."""
        self._seed(fake_redis, "succeeded")

        notify = self._run(self._times_out)

        assert _stored(fake_redis)["status"] == "succeeded"
        assert export.ACTIVE_KEY not in fake_redis.kv
        notify.assert_not_called()

    def test_another_exports_slot_is_left_alone(self, fake_redis):
        self._seed(fake_redis, "succeeded", holder="e2")

        async def _done(*_a, **_kw):
            return None

        self._run(_done)
        assert fake_redis.kv[export.ACTIVE_KEY] == "e2"
