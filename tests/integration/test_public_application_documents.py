"""What an application link may do with the record's documents.

A candidate's documents are filed under ``driver`` with everything else about
the person (ENG-947), where they used to be ``candidate`` rows the hire turned
into ``driver`` ones. The filter that kept an application link to the former
now has to be said outright: the link reaches the documents only while the
record is a candidate, and deletes only an upload of the applicant's own that
nobody has reviewed — never the carrier's screening reports or signed forms.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.document_request import (
    DocumentRequest,
    DocumentRequestStatus,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

pytestmark = pytest.mark.asyncio


async def _driver(db: AsyncSession, status: DriverStatus) -> Driver:
    carrier = Client(
        name="Application Docs Co",
        usdot_number=f"94{list(DriverStatus).index(status):05d}",
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)
    driver = Driver(
        client_id=carrier.id, first_name="Ivy", last_name="Applicant", status=status
    )
    await driver.save(db)
    assert driver.application_token
    return driver


async def _document(
    db: AsyncSession,
    driver: Driver,
    *,
    status: DocumentStatus,
    uploaded_by_id: str | None,
    document_type: str,
) -> EntityDocument:
    doc = EntityDocument(
        client_id=driver.client_id,
        entity_type=EntityType.driver,
        entity_id=driver.id,
        document_type=document_type,
        status=status,
    )
    await doc.save(db)
    await EntityDocumentFile(
        document_id=doc.id,
        s3_key=f"clients/{driver.client_id}/driver/{driver.id}/x/{doc.id}.pdf",
        filename=f"{doc.id}.pdf",
        mime_type="application/pdf",
        uploaded_by_id=uploaded_by_id,
    ).save(db)
    return doc


async def _both(db: AsyncSession, driver: Driver):
    own = await _document(
        db,
        driver,
        status=DocumentStatus.pending_review,
        uploaded_by_id=None,
        document_type="CDL Front",
    )
    carriers = await _document(
        db,
        driver,
        status=DocumentStatus.valid,
        uploaded_by_id="5",
        document_type="Pre-hire MVR report",
    )
    return own, carriers


def _url(driver: Driver, document_id: int | None = None) -> str:
    base = f"/api/v1/public/apply/{driver.application_token}/documents"
    return base if document_id is None else f"{base}/{document_id}"


async def test_a_candidate_s_link_lists_only_what_came_in_through_it(
    client: AsyncClient, db: AsyncSession
):
    """ENG-1115: not the carrier's own files, and never the carrier's notes."""
    driver = await _driver(db, DriverStatus.screening)
    own, carriers = await _both(db, driver)
    carriers.notes = "Two speeding tickets — ask about them"
    await carriers.save(db)
    # A form the system generated: valid from the start, no uploader either.
    generated = await _document(
        db,
        driver,
        status=DocumentStatus.valid,
        uploaded_by_id=None,
        document_type="MVR consent form",
    )
    # The applicant's upload, once a recruiter has accepted it.
    reviewed = await _document(
        db,
        driver,
        status=DocumentStatus.valid,
        uploaded_by_id=None,
        document_type="Medical card",
    )
    reviewed.reviewed_by_id = "5"
    await reviewed.save(db)

    response = await client.get(_url(driver))

    assert response.status_code == 200
    listed = response.json()
    assert {d["id"] for d in listed} == {own.id, reviewed.id}
    assert generated.id not in {d["id"] for d in listed}
    assert all("notes" not in d for d in listed)
    assert "speeding" not in response.text


async def test_after_hire_the_link_reaches_no_documents(
    client: AsyncClient, db: AsyncSession
):
    """The same rows are the hired driver's compliance file now."""
    driver = await _driver(db, DriverStatus.active)
    own, _ = await _both(db, driver)

    listed = await client.get(_url(driver))
    deleted = await client.delete(_url(driver, own.id))

    assert listed.status_code == 200
    assert listed.json() == []
    assert deleted.status_code == 404
    db.expunge_all()
    assert await db.get(EntityDocument, own.id) is not None


async def test_the_applicant_may_delete_their_own_unreviewed_upload(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.lead)
    own, _ = await _both(db, driver)

    response = await client.delete(_url(driver, own.id))

    assert response.status_code == 200
    db.expunge_all()
    assert await db.get(EntityDocument, own.id) is None


async def test_the_carrier_s_documents_cannot_be_deleted_through_the_link(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.screening)
    own, carriers = await _both(db, driver)
    own.status = DocumentStatus.valid
    await own.save(db)

    for doc in (carriers, own):
        response = await client.delete(_url(driver, doc.id))
        assert response.status_code == 404, doc.document_type
    db.expunge_all()
    for doc_id in (carriers.id, own.id):
        assert await db.get(EntityDocument, doc_id) is not None


# ── Document requests (ENG-1115) ─────────────────────────────────────────────

PUBLIC = "src.api.v1.endpoints.public"


def _mock_s3() -> MagicMock:
    s3 = MagicMock()
    s3.upload_file.return_value = True
    return s3


async def _request(
    db: AsyncSession, driver: Driver, types: list[str], **fields
) -> DocumentRequest:
    request = DocumentRequest(
        client_id=driver.client_id,
        driver_id=driver.id,
        document_types=types,
        token=driver.application_token,
        status=DocumentRequestStatus.sent,
        sent_at=datetime.now(UTC),
        **fields,
    )
    await request.save(db)
    return request


async def _upload(client: AsyncClient, driver: Driver, document_type: str):
    with patch(f"{PUBLIC}.get_s3_service", return_value=_mock_s3()):
        return await client.post(
            _url(driver),
            files={"file": ("scan.pdf", b"%PDF-1.4 scan", "application/pdf")},
            data={"document_type": document_type},
        )


async def test_the_request_page_is_told_what_was_asked_for(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.active)
    await _request(db, driver, ["medical_card", "w9"])
    await _request(db, driver, ["w9", "cdl"])
    await _request(
        db, driver, ["psp"], expires_at=datetime.now(UTC) - timedelta(days=1)
    )
    cancelled = await _request(db, driver, ["mvr"])
    cancelled.status = DocumentRequestStatus.cancelled
    await cancelled.save(db)

    response = await client.get(f"{_url(driver)}/request")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "driver_name": "Ivy Applicant",
        "client_name": "Application Docs Co",
        "requested_document_types": ["medical_card", "w9", "cdl"],
        "received_document_types": [],
        "uploads_open": True,
    }


async def test_the_request_page_says_when_nothing_is_being_asked_for(
    client: AsyncClient, db: AsyncSession
):
    hired = await _driver(db, DriverStatus.active)

    response = await client.get(f"{_url(hired)}/request")

    assert response.status_code == 200
    assert response.json()["uploads_open"] is False
    assert response.json()["requested_document_types"] == []


async def test_the_request_page_answers_for_no_unknown_or_closed_link(
    client: AsyncClient, db: AsyncSession
):
    archived = await _driver(db, DriverStatus.archived)
    await _request(db, archived, ["cdl"])

    unknown = await client.get("/api/v1/public/apply/no-such-token/documents/request")
    closed = await client.get(f"{_url(archived)}/request")

    assert unknown.status_code == 404
    assert closed.status_code == 410


@pytest.mark.parametrize("status", [DriverStatus.active, DriverStatus.screening])
async def test_an_upload_completes_the_request_it_answers(
    client: AsyncClient, db: AsyncSession, status: DriverStatus
):
    driver = await _driver(db, status)
    request = await _request(db, driver, ["medical_card", "w9"])

    first = await _upload(client, driver, "medical_card")
    await db.refresh(request)
    assert first.status_code == 201, first.text
    assert request.status == DocumentRequestStatus.sent

    second = await _upload(client, driver, "w9")
    await db.refresh(request)
    assert second.status_code == 201, second.text
    assert request.status == DocumentRequestStatus.completed
    assert request.completed_at is not None

    # Filed under the names the Documents tab has slots for, and listed under
    # the names the request used, which is what the page ticks off.
    listed = (await client.get(_url(driver))).json()
    assert {d["document_type"] for d in listed} == {"medical_card", "w9"}
    stored = {
        d.document_type
        for d in (
            await db.exec(
                select(EntityDocument).where(EntityDocument.entity_id == driver.id)
            )
        ).all()
    }
    assert stored == {"Medical card", "W-9 tax form"}


async def test_removing_the_upload_reopens_the_request(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.active)
    request = await _request(db, driver, ["cdl"])
    uploaded = await _upload(client, driver, "cdl")
    await db.refresh(request)
    assert request.status == DocumentRequestStatus.completed

    removed = await client.delete(_url(driver, uploaded.json()["id"]))

    assert removed.status_code == 200
    await db.refresh(request)
    assert request.status == DocumentRequestStatus.sent
    assert request.completed_at is None


async def test_a_file_sent_before_the_request_does_not_answer_it(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.screening)
    old = await _document(
        db,
        driver,
        status=DocumentStatus.pending_review,
        uploaded_by_id=None,
        document_type="Medical card",
    )
    old.created_at = datetime.now(UTC) - timedelta(days=90)
    await old.save(db)
    request = await _request(db, driver, ["medical_card", "cdl"])

    await _upload(client, driver, "cdl")

    await db.refresh(request)
    assert request.status == DocumentRequestStatus.sent


async def test_a_hired_drivers_link_takes_no_file_nobody_asked_for(
    client: AsyncClient, db: AsyncSession
):
    """Upload and scan used to skip the gate list and delete apply."""
    driver = await _driver(db, DriverStatus.active)

    upload = await _upload(client, driver, "cdl")
    with patch(f"{PUBLIC}.get_s3_service", return_value=_mock_s3()):
        scan = await client.post(
            f"/api/v1/public/apply/{driver.application_token}/scan/cdl",
            files={"file": ("cdl.jpg", b"\xff\xd8fakejpeg", "image/jpeg")},
        )

    assert upload.status_code == 403
    assert scan.status_code == 403
    docs = (
        await db.exec(
            select(EntityDocument).where(EntityDocument.entity_id == driver.id)
        )
    ).all()
    assert docs == []


async def test_a_document_type_wider_than_its_column_is_refused(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.lead)

    response = await _upload(client, driver, "x" * 51)

    assert response.status_code == 422


# ── What counts as received (review of ENG-1115) ─────────────────────────────


async def _received(client: AsyncClient, driver: Driver) -> list[str]:
    response = await client.get(f"{_url(driver)}/request")
    assert response.status_code == 200, response.text
    return response.json()["received_document_types"]


async def _earlier_upload(
    db: AsyncSession,
    driver: Driver,
    *,
    document_type: str,
    status: DocumentStatus,
) -> EntityDocument:
    """A file the driver sent before the request, since reviewed by a person."""
    doc = await _document(
        db, driver, status=status, uploaded_by_id=None, document_type=document_type
    )
    doc.reviewed_by_id = "5"
    doc.created_at = datetime.now(UTC) - timedelta(days=30)
    await doc.save(db)
    return doc


@pytest.mark.parametrize(
    ("asked_for", "filed_as", "earlier_status"),
    [
        # The carrier rejected the CDL and asks for it again.
        ("cdl", "CDL Front", DocumentStatus.rejected),
        # A medical card accepted last year has expired.
        ("medical_card", "Medical card", DocumentStatus.expired),
        ("medical_card", "Medical card", DocumentStatus.valid),
    ],
)
async def test_a_file_from_before_the_request_is_not_received(
    client: AsyncClient,
    db: AsyncSession,
    asked_for: str,
    filed_as: str,
    earlier_status: DocumentStatus,
):
    """The page must not tell a driver asked again that everything is in."""
    driver = await _driver(db, DriverStatus.active)
    earlier = await _earlier_upload(
        db, driver, document_type=filed_as, status=earlier_status
    )
    request = await _request(db, driver, [asked_for])

    assert await _received(client, driver) == []
    # It is still theirs, so still listed — as something they cannot remove.
    listed = (await client.get(_url(driver))).json()
    assert [(d["id"], d["document_type"], d["can_remove"]) for d in listed] == [
        (earlier.id, asked_for, False)
    ]

    uploaded = await _upload(client, driver, asked_for)

    assert uploaded.status_code == 201, uploaded.text
    assert await _received(client, driver) == [asked_for]
    await db.refresh(request)
    assert request.status == DocumentRequestStatus.completed
    listed = {d["id"]: d["can_remove"] for d in (await client.get(_url(driver))).json()}
    assert listed == {earlier.id: False, uploaded.json()["id"]: True}


async def test_an_upload_the_carrier_rejected_is_not_received(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.screening)
    request = await _request(db, driver, ["cdl"])
    uploaded = await _upload(client, driver, "cdl")
    assert await _received(client, driver) == ["cdl"]

    doc = await db.get(EntityDocument, uploaded.json()["id"])
    doc.status = DocumentStatus.rejected
    doc.reviewed_by_id = "5"
    await doc.save(db)

    assert await _received(client, driver) == []
    # The next upload settles the request against what now counts.
    await _upload(client, driver, "w9")
    await db.refresh(request)
    assert request.status == DocumentRequestStatus.sent


async def test_a_type_asked_for_twice_is_received_when_the_later_request_is(
    client: AsyncClient, db: AsyncSession
):
    """What the page shows and what each request's status says agree."""
    driver = await _driver(db, DriverStatus.active)
    first = await _request(db, driver, ["cdl"])
    first.created_at = datetime.now(UTC) - timedelta(days=5)
    await first.save(db)
    answered = await _document(
        db,
        driver,
        status=DocumentStatus.pending_review,
        uploaded_by_id=None,
        document_type="CDL Front",
    )
    answered.created_at = datetime.now(UTC) - timedelta(days=4)
    await answered.save(db)
    second = await _request(db, driver, ["cdl", "w9"])

    # In for the first request, not for the one that asked again.
    assert await _received(client, driver) == []

    await _upload(client, driver, "cdl")

    assert await _received(client, driver) == ["cdl"]
    await db.refresh(first)
    await db.refresh(second)
    assert first.status == DocumentRequestStatus.completed
    assert second.status == DocumentRequestStatus.sent


async def test_nothing_is_received_when_nothing_is_asked_for(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.screening)
    await _document(
        db,
        driver,
        status=DocumentStatus.pending_review,
        uploaded_by_id=None,
        document_type="CDL Front",
    )

    assert await _received(client, driver) == []
