"""The upload page a document request links to (B7-04 / B7-05 / B7-31).

``POST /carriers/{cid}/documents/request`` emails the driver
``/apply/{token}/documents``. That page reads what was asked for from
``GET /public/apply/{token}/document-request`` and files each upload through
``POST /public/apply/{token}/documents``. An open request is what lets a hired
driver's link upload at all — and it never lets the link read the driver's
compliance file. Each requested upload tells the person who asked, and the
request completes once every type it named is in.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import EntityDocument, EntityType
from fleetmule_core.models.document_request import (
    DocumentRequest,
    DocumentRequestStatus,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.notification import UserNotification
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

pytestmark = pytest.mark.asyncio

PUBLIC = "src.api.v1.endpoints.public"


async def _setup(
    db: AsyncSession, *, usdot: str, status: DriverStatus = DriverStatus.active
) -> tuple[Client, Driver, User, str]:
    carrier = Client(
        name="Request Freight", usdot_number=usdot, driver_count=1, vehicle_count=0
    )
    await carrier.save(db)
    driver = Driver(
        client_id=carrier.id,
        first_name="Rita",
        last_name="Hauler",
        email=f"rita{usdot}@example.com",
        status=status,
    )
    await driver.save(db)
    user = User(
        email=f"staff{usdot}@example.com",
        first_name="Staff",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.manager,
        is_active=True,
    )
    await user.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier, driver, user, create_access_token(subject=user.id)


async def _request(
    client: AsyncClient, carrier: Client, driver: Driver, jwt: str, types: list[str]
) -> dict:
    resp = await client.post(
        f"/api/v1/carriers/{carrier.id}/documents/request",
        headers={"Authorization": f"Bearer {jwt}"},
        json={"driver_id": driver.id, "document_types": types},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _s3() -> MagicMock:
    s3 = MagicMock()
    s3.upload_file.return_value = True
    return s3


async def _upload(client: AsyncClient, token: str, document_type: str):
    with patch(f"{PUBLIC}.get_s3_service", return_value=_s3()):
        return await client.post(
            f"/api/v1/public/apply/{token}/documents",
            files={"file": ("scan.pdf", b"%PDF-1.4 fake", "application/pdf")},
            data={"document_type": document_type},
        )


def _request_url(token: str) -> str:
    return f"/api/v1/public/apply/{token}/document-request"


async def _notifications(db: AsyncSession, user: User) -> list[UserNotification]:
    db.expunge_all()
    rows = await db.exec(
        select(UserNotification).where(UserNotification.user_id == user.id)
    )
    return list(rows.all())


async def _reload(db: AsyncSession, request_id: int) -> DocumentRequest:
    db.expunge_all()
    row = await db.get(DocumentRequest, request_id)
    assert row is not None
    return row


async def test_a_request_lists_its_types_as_not_yet_uploaded(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, _, jwt = await _setup(db, usdot="9810001")
    created = await _request(client, carrier, driver, jwt, ["cdl", "medical_card"])

    resp = await client.get(_request_url(created["token"]))

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["carrier_name"] == "Request Freight"
    assert body["driver_first_name"] == "Rita"
    # The dialog's ids arrive as the slot names they are filed under.
    assert body["document_types"] == [
        {"document_type": "CDL Front", "uploaded": False},
        {"document_type": "CDL Back", "uploaded": False},
        {"document_type": "Medical card", "uploaded": False},
    ]
    # Nothing about the driver's file rides along.
    assert set(body) == {
        "carrier_name",
        "driver_first_name",
        "document_types",
        "expires_at",
    }


async def test_types_are_merged_across_open_requests_case_insensitively(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, _, jwt = await _setup(db, usdot="9810002")
    await _request(client, carrier, driver, jwt, ["Lease", "w9"])
    created = await _request(client, carrier, driver, jwt, ["LEASE", "drug_test"])

    body = (await client.get(_request_url(created["token"]))).json()

    assert [t["document_type"] for t in body["document_types"]] == [
        "Lease",
        "W-9 tax form",
        "Pre-employment drug test results",
    ]


async def test_one_upload_marks_its_type_and_tells_the_requester(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, user, jwt = await _setup(db, usdot="9810003")
    created = await _request(client, carrier, driver, jwt, ["cdl", "medical_card"])

    uploaded = await _upload(client, created["token"], "cdl front")

    assert uploaded.status_code == 201, uploaded.text
    body = (await client.get(_request_url(created["token"]))).json()
    assert body["document_types"] == [
        {"document_type": "CDL Front", "uploaded": True},
        {"document_type": "CDL Back", "uploaded": False},
        {"document_type": "Medical card", "uploaded": False},
    ]
    notes = await _notifications(db, user)
    assert len(notes) == 1
    assert notes[0].message == "Rita Hauler uploaded cdl front."
    assert notes[0].entity_id == driver.id
    assert notes[0].client_id == carrier.id
    row = await _reload(db, created["id"])
    assert row.status == DocumentRequestStatus.sent
    assert row.completed_at is None
    # Filed under the driver, where the driver's profile lists documents.
    doc = (
        await db.exec(
            select(EntityDocument).where(EntityDocument.id == uploaded.json()["id"])
        )
    ).one()
    assert doc.entity_type == EntityType.driver
    assert doc.entity_id == driver.id


async def test_the_last_requested_upload_completes_the_request(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, user, jwt = await _setup(db, usdot="9810004")
    created = await _request(client, carrier, driver, jwt, ["cdl", "mvr"])

    assert (await _upload(client, created["token"], "CDL Front")).status_code == 201
    assert (await _upload(client, created["token"], "CDL Back")).status_code == 201
    # "mvr" is filed under its canonical name and still counts.
    assert (await _upload(client, created["token"], "mvr")).status_code == 201

    row = await _reload(db, created["id"])
    assert row.status == DocumentRequestStatus.completed
    assert row.completed_at is not None
    assert len(await _notifications(db, user)) == 3
    # Completed, but the link still answers for the rest of its life: the page
    # shows everything as in rather than a dead end.
    got = await client.get(_request_url(created["token"]))
    assert got.status_code == 200, got.text
    assert got.json()["document_types"] == [
        {"document_type": "CDL Front", "uploaded": True},
        {"document_type": "CDL Back", "uploaded": True},
        {"document_type": "Pre-hire MVR report", "uploaded": True},
    ]


async def test_an_upload_after_completion_is_accepted_and_told(
    client: AsyncClient, db: AsyncSession
):
    """A second side, or a corrected file, in the same visit after the last
    requested type arrived: accepted, and the requester hears about it."""
    carrier, driver, user, jwt = await _setup(db, usdot="9810010")
    created = await _request(client, carrier, driver, jwt, ["medical_card"])
    assert (await _upload(client, created["token"], "Medical card")).status_code == (
        201
    )
    completed_at = (await _reload(db, created["id"])).completed_at
    assert completed_at is not None

    again = await _upload(client, created["token"], "Medical card")

    assert again.status_code == 201, again.text
    row = await _reload(db, created["id"])
    assert row.status == DocumentRequestStatus.completed
    assert row.completed_at == completed_at
    assert len(await _notifications(db, user)) == 2


async def test_a_cancelled_request_does_not_open_the_link(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, _, jwt = await _setup(db, usdot="9810011")
    created = await _request(client, carrier, driver, jwt, ["cdl"])
    row = await _reload(db, created["id"])
    row.status = DocumentRequestStatus.cancelled
    await row.save(db)

    assert (await client.get(_request_url(created["token"]))).status_code == 404
    assert (await _upload(client, created["token"], "CDL Front")).status_code == 410


async def _legacy_request(
    db: AsyncSession, driver: Driver, user: User, types: list[str]
) -> DocumentRequest:
    """A row as the request route wrote it before types were canonicalised."""
    row = DocumentRequest(
        client_id=driver.client_id,
        driver_id=driver.id,
        requested_by_user_id=user.id,
        document_types=types,
        status=DocumentRequestStatus.sent,
        token=driver.application_token,
        expires_at=datetime.now(UTC) + timedelta(days=30),
    )
    return await row.save(db)


async def test_a_legacy_row_of_dialog_ids_lists_its_slots(
    client: AsyncClient, db: AsyncSession
):
    _, driver, user, _ = await _setup(db, usdot="9810012")
    await _legacy_request(
        db, driver, user, ["cdl", "Drug Test", "W-9", "medical-card", "Road test"]
    )

    body = (await client.get(_request_url(driver.application_token))).json()

    assert [t["document_type"] for t in body["document_types"]] == [
        "CDL Front",
        "CDL Back",
        "Pre-employment drug test results",
        "W-9 tax form",
        "Medical card",
        "Road Test Certificate",
    ]


async def test_a_legacy_cdl_row_is_answered_by_both_sides(
    client: AsyncClient, db: AsyncSession
):
    _, driver, user, _ = await _setup(db, usdot="9810013")
    legacy = await _legacy_request(db, driver, user, ["cdl"])
    token = driver.application_token

    assert (await _upload(client, token, "CDL Front")).status_code == 201
    body = (await client.get(_request_url(token))).json()
    assert body["document_types"] == [
        {"document_type": "CDL Front", "uploaded": True},
        {"document_type": "CDL Back", "uploaded": False},
    ]
    assert (await _upload(client, token, "CDL Back")).status_code == 201

    row = await _reload(db, legacy.id)
    assert row.status == DocumentRequestStatus.completed
    assert len(await _notifications(db, user)) == 2


async def test_a_hired_driver_may_upload_only_what_was_asked_for(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, _, jwt = await _setup(db, usdot="9810014")
    created = await _request(client, carrier, driver, jwt, ["cdl"])

    refused = await _upload(client, created["token"], "Lease")
    # "cdl" is two slots, so it names neither; the page sends a slot name.
    ambiguous = await _upload(client, created["token"], "cdl")

    assert refused.status_code == 422, refused.text
    assert "Lease" in refused.json()["detail"]
    assert "CDL Front" in refused.json()["detail"]
    assert ambiguous.status_code == 422
    docs = (
        await db.exec(
            select(EntityDocument).where(EntityDocument.entity_id == driver.id)
        )
    ).all()
    assert docs == []


async def test_a_candidate_may_upload_any_type_with_a_request_open(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, _, jwt = await _setup(
        db, usdot="9810015", status=DriverStatus.screening
    )
    created = await _request(client, carrier, driver, jwt, ["cdl"])

    assert (await _upload(client, created["token"], "Lease")).status_code == 201


async def test_a_failed_notice_commit_does_not_fail_the_upload(
    client: AsyncClient, db: AsyncSession
):
    """The commit after the notice savepoint failing must be rolled back and
    swallowed: the document is already saved, and a 500 invites a retry that
    files it twice."""
    from fleetmule_core.services import notification_service

    carrier, driver, _, jwt = await _setup(db, usdot="9810016")
    created = await _request(client, carrier, driver, jwt, ["medical_card", "w9"])
    real_notify = notification_service._notify_named_person
    real_commit = db.commit
    armed = {"notice": False, "fired": False}

    async def notify(*args, **kwargs):
        armed["notice"] = True
        return await real_notify(*args, **kwargs)

    async def commit():
        if armed["notice"] and not armed["fired"]:
            armed["fired"] = True
            # A row the flush cannot write: the session is left failed, as a
            # real commit error leaves it.
            db.add(Client(name=None, usdot_number="9810016"))
        return await real_commit()

    with (
        patch.object(notification_service, "_notify_named_person", notify),
        patch.object(db, "commit", commit),
    ):
        resp = await _upload(client, created["token"], "Medical card")

    assert armed["fired"]
    assert resp.status_code == 201, resp.text
    assert resp.json()["document_type"] == "Medical card"
    # Rolled back, not left failed: the session the request used still works.
    await db.exec(select(DocumentRequest.id))


# ── POST /public/apply/{token}/scan/{doc_kind} ─────────────────────────────

DOCS = "fleetmule_core.services.docs.documents"


def _scan_patches(extract: MagicMock):
    from contextlib import ExitStack
    from datetime import date

    from fleetmule_core.services.docs.documents import (
        DocumentValidation,
        ExtractedCDLData,
        ExtractedMedicalCardData,
    )

    extract.cdl = AsyncMock(
        return_value=ExtractedCDLData(
            first_name="Rita",
            middle_name=None,
            last_name="Hauler",
            date_of_birth=date(1985, 6, 1),
            license_number="DL1",
            state="TX",
            expiration_date=date(2030, 1, 1),
            cdl_class="A",
            endorsements=[],
            restrictions=[],
            confidence_score=0.9,
        )
    )
    extract.med = AsyncMock(
        return_value=ExtractedMedicalCardData(
            driver_name="Rita Hauler",
            expiration_date=date(2027, 1, 1),
            confidence_score=0.9,
        )
    )
    extract.detect = AsyncMock(
        return_value=DocumentValidation(
            document_type="CDL",
            confidence_score=0.9,
            issuing_authority="TX",
            quality_issues=[],
        )
    )
    extract.s3 = _s3()
    stack = ExitStack()
    stack.enter_context(patch(f"{DOCS}.preprocess_image", side_effect=lambda b: b))
    stack.enter_context(patch(f"{DOCS}.detect_document_type", new=extract.detect))
    stack.enter_context(patch(f"{DOCS}.extract_cdl_data", new=extract.cdl))
    stack.enter_context(patch(f"{DOCS}.extract_medical_card_data", new=extract.med))
    stack.enter_context(patch(f"{PUBLIC}.get_s3_service", return_value=extract.s3))
    return stack


async def _scan(client: AsyncClient, token: str, kind: str, *, back: bool = False):
    extract = MagicMock()
    files = {"file": ("front.jpg", b"\xff\xd8front", "image/jpeg")}
    if back:
        files["back"] = ("back.jpg", b"\xff\xd8back", "image/jpeg")
    with _scan_patches(extract):
        resp = await client.post(
            f"/api/v1/public/apply/{token}/scan/{kind}", files=files
        )
    return resp, extract


def _nothing_spent(extract: MagicMock) -> None:
    extract.s3.upload_file.assert_not_called()
    extract.detect.assert_not_called()
    extract.cdl.assert_not_called()
    extract.med.assert_not_called()


async def test_scan_without_an_open_request_is_refused_before_any_work(
    client: AsyncClient, db: AsyncSession
):
    _, driver, _, _ = await _setup(db, usdot="9810020")

    resp, extract = await _scan(client, driver.application_token, "cdl")

    assert resp.status_code == 410, resp.text
    _nothing_spent(extract)


async def test_scan_of_an_archived_record_is_refused(
    client: AsyncClient, db: AsyncSession
):
    _, driver, _, _ = await _setup(db, usdot="9810021", status=DriverStatus.archived)

    resp, extract = await _scan(client, driver.application_token, "medical_card")

    assert resp.status_code == 410, resp.text
    _nothing_spent(extract)


async def test_scan_of_a_type_nobody_asked_for_is_refused(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, _, jwt = await _setup(db, usdot="9810022")
    created = await _request(client, carrier, driver, jwt, ["medical_card"])

    resp, extract = await _scan(client, created["token"], "cdl", back=True)

    assert resp.status_code == 422, resp.text
    assert "CDL Front" in resp.json()["detail"]
    _nothing_spent(extract)


async def test_scan_of_a_requested_type_files_it_and_settles_the_request(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, user, jwt = await _setup(db, usdot="9810023")
    created = await _request(client, carrier, driver, jwt, ["cdl"])

    resp, extract = await _scan(client, created["token"], "cdl", back=True)

    assert resp.status_code == 201, resp.text
    assert extract.s3.upload_file.call_count == 2
    row = await _reload(db, created["id"])
    assert row.status == DocumentRequestStatus.completed
    assert len(await _notifications(db, user)) == 2


async def test_scan_by_a_candidate_needs_no_request(
    client: AsyncClient, db: AsyncSession
):
    _, driver, _, _ = await _setup(db, usdot="9810024", status=DriverStatus.lead)

    resp, _ = await _scan(client, driver.application_token, "medical_card")

    assert resp.status_code == 201, resp.text


async def test_a_hired_driver_without_an_open_request_cannot_use_the_link(
    client: AsyncClient, db: AsyncSession
):
    _, driver, _, _ = await _setup(db, usdot="9810005")

    got = await client.get(_request_url(driver.application_token))
    posted = await _upload(client, driver.application_token, "cdl")

    assert got.status_code == 404
    assert got.json()["detail"] == "No open document request"
    assert posted.status_code == 410
    assert posted.json()["detail"] == "This upload link is no longer active"


async def test_a_candidate_may_still_upload_without_a_request(
    client: AsyncClient, db: AsyncSession
):
    _, driver, _, _ = await _setup(db, usdot="9810006", status=DriverStatus.screening)

    assert (await _upload(client, driver.application_token, "cdl")).status_code == 201
    assert (await client.get(_request_url(driver.application_token))).status_code == (
        404
    )


async def test_an_expired_request_is_not_open(client: AsyncClient, db: AsyncSession):
    carrier, driver, _, jwt = await _setup(db, usdot="9810007")
    created = await _request(client, carrier, driver, jwt, ["cdl"])
    row = await _reload(db, created["id"])
    row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await row.save(db)

    assert (await client.get(_request_url(created["token"]))).status_code == 404
    assert (await _upload(client, created["token"], "cdl")).status_code == 410


async def test_a_request_from_a_replaced_token_is_not_open(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, _, jwt = await _setup(db, usdot="9810008")
    await _request(client, carrier, driver, jwt, ["cdl"])
    db.expunge_all()
    fresh = await db.get(Driver, driver.id)
    fresh.application_token = "rotated-token-9810008-xxxxxxxx"
    await fresh.save(db)

    resp = await client.get(_request_url("rotated-token-9810008-xxxxxxxx"))

    assert resp.status_code == 404


async def test_an_archived_or_merged_record_s_link_is_closed(
    client: AsyncClient, db: AsyncSession
):
    carrier, driver, _, jwt = await _setup(db, usdot="9810009")
    created = await _request(client, carrier, driver, jwt, ["cdl"])
    survivor = Driver(client_id=carrier.id, first_name="Rita", last_name="Survivor")
    await survivor.save(db)

    db.expunge_all()
    record = await db.get(Driver, driver.id)
    record.merged_into_driver_id = survivor.id
    await record.save(db)
    assert (await client.get(_request_url(created["token"]))).status_code == 410
    assert (await _upload(client, created["token"], "cdl")).status_code == 410

    db.expunge_all()
    record = await db.get(Driver, driver.id)
    record.merged_into_driver_id = None
    record.status = DriverStatus.archived
    await record.save(db)
    assert (await client.get(_request_url(created["token"]))).status_code == 410
    assert (await _upload(client, created["token"], "cdl")).status_code == 410
