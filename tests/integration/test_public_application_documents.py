"""What an application link may do with the record's documents.

A candidate's documents are filed under ``driver`` with everything else about
the person (ENG-947), where they used to be ``candidate`` rows the hire turned
into ``driver`` ones. The filter that kept an application link to the former
now has to be said outright: the link reaches the documents only while the
record is a candidate, and deletes only an upload of the applicant's own that
nobody has reviewed — never the carrier's screening reports or signed forms.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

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


async def test_a_candidate_s_link_lists_the_record_s_documents(
    client: AsyncClient, db: AsyncSession
):
    driver = await _driver(db, DriverStatus.screening)
    own, carriers = await _both(db, driver)

    response = await client.get(_url(driver))

    assert response.status_code == 200
    assert {d["id"] for d in response.json()} == {own.id, carriers.id}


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
