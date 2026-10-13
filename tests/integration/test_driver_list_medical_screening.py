"""Integration tests for the driver list medical and screening fields.

Covers:
  GET /api/v1/carriers/{client_id}/drivers/

Medical-card assertions (dot_medical_expiration / medical_card_status):
  - Source is the driver's uploaded "Medical card" EntityDocument.expiry_date,
    NOT driver_applications.dot_medical_expiration.
  - Driver with a Medical-card document → expiry date + status surfaced.
  - Driver with NO such document → both fields null (application date NOT used).
  - Driver with MULTIPLE medical-card docs → latest expiry wins.
  - document_type match is case-insensitive ("Medical Card" == "medical card")
    and tolerates surrounding whitespace, the way fm-core's compliance scan
    matches it.
  - A non-medical document is ignored.
  - A REJECTED medical card is ignored, even when it is the newest one. The
    compliance alerts exclude rejected documents, so a column that counts them
    tells the Drivers table the opposite of what the alerts say.

Screening-field assertions:
  - drug_test_status / clearinghouse_status / mvr_status surface on list items.
"""

from datetime import UTC, date, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.driver import (
    ClearinghouseStatus,
    Driver,
    DriverStatus,
    DrugTestStatus,
)
from fleetmule_core.models.medical_examiner_verification import (
    MedicalExaminerVerificationRecord,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, usdot: str, name: str = "Medical Test Co"
) -> Client:
    carrier = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


async def _give_access(db: AsyncSession, user: User, carrier: Client) -> None:
    from fleetmule_core.models.carrier import UserClientMembership

    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_active_driver(
    db: AsyncSession,
    carrier: Client,
    *,
    suffix: str = "",
    drug_test_status: DrugTestStatus | None = None,
    clearinghouse_status: ClearinghouseStatus | None = None,
    mvr_status: str | None = None,
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name=f"Med{suffix}",
        last_name="Driver",
        email=f"med{suffix}@example.com",
        driver_type="company",
        status=DriverStatus.active,
        drug_test_status=drug_test_status,
        clearinghouse_status=clearinghouse_status,
        mvr_status=mvr_status,
    )
    await driver.save(db)
    return driver


async def _attach_medical_card_document(
    db: AsyncSession,
    carrier: Client,
    driver: Driver,
    expiry: date | None,
    *,
    document_type: str = "Medical card",
    # The model's own default, so the existing cases keep exercising a
    # pending-review document — which the list must still count.
    status: DocumentStatus = DocumentStatus.pending_review,
) -> EntityDocument:
    """Create an EntityDocument of the given document_type for the driver."""
    expiry_dt = (
        datetime(expiry.year, expiry.month, expiry.day, tzinfo=UTC) if expiry else None
    )
    doc = EntityDocument(
        client_id=carrier.id,
        entity_type=EntityType.driver,
        entity_id=driver.id,
        document_type=document_type,
        expiry_date=expiry_dt,
        status=status,
    )
    await doc.save(db)
    return doc


# ---------------------------------------------------------------------------
# Medical card status derivation — document-sourced
# ---------------------------------------------------------------------------


class TestDriverListMedicalStatus:
    """Tests that medical_card_status is correctly derived from EntityDocument."""

    @pytest.mark.asyncio
    async def test_medical_status_valid(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Medical-card document with far-future expiry → medical_card_status='valid'."""
        carrier = await _make_carrier(db, usdot="8810001")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="v1")
        future_expiry = date.today() + timedelta(days=90)
        await _attach_medical_card_document(db, carrier, driver, future_expiry)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        item = items[0]
        assert item["dot_medical_expiration"] == future_expiry.isoformat()
        assert item["medical_card_status"] == "valid"

    @pytest.mark.asyncio
    async def test_medical_status_expiring_soon(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Medical-card document expiring within 30 days → 'expiring_soon'."""
        carrier = await _make_carrier(db, usdot="8810002")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="e1")
        soon_expiry = date.today() + timedelta(days=15)
        await _attach_medical_card_document(db, carrier, driver, soon_expiry)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["medical_card_status"] == "expiring_soon"

    @pytest.mark.asyncio
    async def test_medical_status_expired(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Medical-card document with past expiry → 'expired'."""
        carrier = await _make_carrier(db, usdot="8810003")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="x1")
        past_expiry = date.today() - timedelta(days=10)
        await _attach_medical_card_document(db, carrier, driver, past_expiry)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["medical_card_status"] == "expired"

    @pytest.mark.asyncio
    async def test_medical_status_null_when_no_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver with no Medical-card EntityDocument → both fields null (not from
        application)."""
        carrier = await _make_carrier(db, usdot="8810004")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(db, carrier, suffix="n1")
        # Deliberately no EntityDocument attached.

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] is None
        assert item["medical_card_status"] is None

    @pytest.mark.asyncio
    async def test_medical_status_null_when_document_has_no_expiry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Medical-card EntityDocument exists but expiry_date is null → both null."""
        carrier = await _make_carrier(db, usdot="8810005")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="n2")
        await _attach_medical_card_document(db, carrier, driver, expiry=None)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] is None
        assert item["medical_card_status"] is None


# ---------------------------------------------------------------------------
# New: document-specific scenarios
# ---------------------------------------------------------------------------


class TestDriverListMedicalDocumentSource:
    """Tests that the correct document is used as the medical expiry source."""

    @pytest.mark.asyncio
    async def test_application_date_not_used_as_fallback(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A DriverApplication with dot_medical_expiration must NOT be surfaced when
        there is no corresponding Medical-card EntityDocument."""
        from fleetmule_core.models.driver_application import DriverApplication

        carrier = await _make_carrier(db, usdot="8830001")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="nofb")
        # Attach application with a non-null expiry.
        app_expiry = date.today() + timedelta(days=60)
        app = DriverApplication(
            driver_id=driver.id,
            dot_medical_expiration=app_expiry,
        )
        await app.save(db)
        # No EntityDocument attached.

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        # Must be null — application date must NOT leak through.
        assert item["dot_medical_expiration"] is None
        assert item["medical_card_status"] is None

    @pytest.mark.asyncio
    async def test_multiple_medical_card_documents_latest_expiry_wins(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver with multiple Medical-card documents → latest expiry_date wins."""
        carrier = await _make_carrier(db, usdot="8830002")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="multi")
        older_expiry = date.today() + timedelta(days=30)
        newer_expiry = date.today() + timedelta(days=365)

        await _attach_medical_card_document(db, carrier, driver, older_expiry)
        await _attach_medical_card_document(db, carrier, driver, newer_expiry)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        # The later expiry must win.
        assert item["dot_medical_expiration"] == newer_expiry.isoformat()
        assert item["medical_card_status"] == "valid"

    @pytest.mark.asyncio
    async def test_rejected_medical_card_is_ignored(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A rejected Medical card is not a Medical card.

        It keeps its ``expiry_date``, so nothing about the row says it should
        not count — only ``status`` does. fm-core's compliance scan excludes
        rejected documents everywhere it reads Medical-card expiry, so a driver
        whose only card was rejected is flagged there; this column has to agree.
        """
        carrier = await _make_carrier(db, usdot="8830010")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="rej")
        await _attach_medical_card_document(
            db,
            carrier,
            driver,
            date.today() + timedelta(days=365),
            status=DocumentStatus.rejected,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] is None
        assert item["medical_card_status"] is None

    @pytest.mark.asyncio
    async def test_rejected_card_does_not_outrank_the_accepted_one(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The rejected document is the newest, so ``max(expiry_date)`` picks it
        unless the status filter removes it first.

        Without that filter this driver reads as covered for another year on
        the strength of a card somebody rejected — the reassuring answer, which
        is the one nobody goes back to check. The accepted card expiring inside
        the warning window is the true state.
        """
        carrier = await _make_carrier(db, usdot="8830011")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="rejnew")
        accepted_expiry = date.today() + timedelta(days=10)
        await _attach_medical_card_document(
            db, carrier, driver, accepted_expiry, status=DocumentStatus.valid
        )
        await _attach_medical_card_document(
            db,
            carrier,
            driver,
            date.today() + timedelta(days=365),
            status=DocumentStatus.rejected,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] == accepted_expiry.isoformat()
        assert item["medical_card_status"] == "expiring_soon"

    @pytest.mark.asyncio
    async def test_document_type_match_tolerates_surrounding_whitespace(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``"Medical card "`` is what fm-core's scan matches, via ``trim``.

        Lowercasing alone misses it, so the alerts would see the document and
        this column would not.
        """
        carrier = await _make_carrier(db, usdot="8830012")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="ws")
        future_expiry = date.today() + timedelta(days=90)
        await _attach_medical_card_document(
            db, carrier, driver, future_expiry, document_type=" Medical card "
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] == future_expiry.isoformat()
        assert item["medical_card_status"] == "valid"

    @pytest.mark.asyncio
    async def test_case_insensitive_document_type_match_upper(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """document_type='Medical Card' (capital C) is matched case-insensitively."""
        carrier = await _make_carrier(db, usdot="8830003")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="upper")
        future_expiry = date.today() + timedelta(days=90)
        # Intentionally use "Medical Card" (capital C) to verify case-insensitivity.
        await _attach_medical_card_document(
            db, carrier, driver, future_expiry, document_type="Medical Card"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] == future_expiry.isoformat()
        assert item["medical_card_status"] == "valid"

    @pytest.mark.asyncio
    async def test_case_insensitive_document_type_match_lower(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """document_type='medical card' (all lower) is matched case-insensitively."""
        carrier = await _make_carrier(db, usdot="8830004")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="lower")
        future_expiry = date.today() + timedelta(days=120)
        await _attach_medical_card_document(
            db, carrier, driver, future_expiry, document_type="medical card"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] == future_expiry.isoformat()

    @pytest.mark.asyncio
    async def test_non_medical_document_is_ignored(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A CDL document (non-medical) must not populate dot_medical_expiration."""
        carrier = await _make_carrier(db, usdot="8830005")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="cdl")
        future_expiry = date.today() + timedelta(days=90)
        # Attach a CDL document instead of a medical card.
        await _attach_medical_card_document(
            db, carrier, driver, future_expiry, document_type="CDL"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] is None
        assert item["medical_card_status"] is None

    @pytest.mark.asyncio
    async def test_batch_medical_load_multiple_drivers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Medical data is batch-loaded correctly for multiple drivers (no N+1)."""
        carrier = await _make_carrier(db, usdot="8830006")
        await _give_access(db, admin_user, carrier)

        future = date.today() + timedelta(days=90)
        past = date.today() - timedelta(days=5)

        d1 = await _make_active_driver(db, carrier, suffix="b1")
        d2 = await _make_active_driver(db, carrier, suffix="b2")
        d3 = await _make_active_driver(db, carrier, suffix="b3")

        await _attach_medical_card_document(db, carrier, d1, future)
        await _attach_medical_card_document(db, carrier, d2, past)
        # d3 has no Medical-card document → null

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        items_by_id = {i["id"]: i for i in resp.json()["items"]}

        assert items_by_id[d1.id]["medical_card_status"] == "valid"
        assert items_by_id[d2.id]["medical_card_status"] == "expired"
        assert items_by_id[d3.id]["medical_card_status"] is None


# ---------------------------------------------------------------------------
# Screening fields surface on list items (unchanged logic)
# ---------------------------------------------------------------------------


class TestDriverListScreeningFields:
    """Tests that screening status fields are present on list items."""

    @pytest.mark.asyncio
    async def test_drug_test_status_surfaces(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """drug_test_status from Driver model surfaces on the list item."""
        carrier = await _make_carrier(db, usdot="8820001")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(
            db, carrier, suffix="d1", drug_test_status=DrugTestStatus.passed
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["drug_test_status"] == "passed"

    @pytest.mark.asyncio
    async def test_clearinghouse_status_surfaces(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """clearinghouse_status from Driver model surfaces on the list item."""
        carrier = await _make_carrier(db, usdot="8820002")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(
            db,
            carrier,
            suffix="c1",
            clearinghouse_status=ClearinghouseStatus.not_prohibited,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["clearinghouse_status"] == "not_prohibited"

    @pytest.mark.asyncio
    async def test_mvr_status_surfaces(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """mvr_status from Driver model surfaces on the list item."""
        carrier = await _make_carrier(db, usdot="8820003")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(db, carrier, suffix="m1", mvr_status="clear")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["mvr_status"] == "clear"

    @pytest.mark.asyncio
    async def test_screening_fields_null_when_not_set(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """All screening fields default to null for a new driver with no screening."""
        carrier = await _make_carrier(db, usdot="8820004")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(db, carrier, suffix="ns1")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["drug_test_status"] is None
        assert item["clearinghouse_status"] is None
        assert item["mvr_status"] is None


class TestDriverListMiddleName:
    """The list carries middle_name so a caller need not open each profile."""

    @pytest.mark.asyncio
    async def test_middle_name_returned_when_set_and_null_when_not(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8810090")
        await _give_access(db, admin_user, carrier)

        with_middle = await _make_active_driver(db, carrier, suffix="mn1")
        with_middle.middle_name = "Quincy"
        await with_middle.save(db)
        without_middle = await _make_active_driver(db, carrier, suffix="mn2")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        by_id = {i["id"]: i for i in resp.json()["items"]}
        assert by_id[with_middle.id]["middle_name"] == "Quincy"
        assert by_id[without_middle.id]["middle_name"] is None


class TestDriverListLicenseExpiryFromCdlDocument:
    """license_expiry falls back to the CDL document when the record has none."""

    @pytest.mark.asyncio
    async def test_cdl_document_fills_missing_expiry_only(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8810091")
        await _give_access(db, admin_user, carrier)

        today = date.today()
        doc_expiry = today + timedelta(days=200)
        own_expiry = today + timedelta(days=50)

        from_doc = await _make_active_driver(db, carrier, suffix="c1")
        await _attach_medical_card_document(
            db,
            carrier,
            from_doc,
            doc_expiry - timedelta(days=100),
            document_type="CDL Back",
        )
        await _attach_medical_card_document(
            db, carrier, from_doc, doc_expiry, document_type=" CDL Front "
        )

        own = await _make_active_driver(db, carrier, suffix="c2")
        own.license_expiry = datetime(
            own_expiry.year, own_expiry.month, own_expiry.day, tzinfo=UTC
        )
        await own.save(db)
        await _attach_medical_card_document(
            db, carrier, own, doc_expiry, document_type="CDL"
        )

        rejected = await _make_active_driver(db, carrier, suffix="c3")
        await _attach_medical_card_document(
            db,
            carrier,
            rejected,
            doc_expiry,
            document_type="CDL Front",
            status=DocumentStatus.rejected,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        by_id = {i["id"]: i for i in resp.json()["items"]}
        assert by_id[from_doc.id]["license_expiry"][:10] == doc_expiry.isoformat()
        assert by_id[own.id]["license_expiry"][:10] == own_expiry.isoformat()
        assert by_id[rejected.id]["license_expiry"] is None


# ---------------------------------------------------------------------------
# medical_examiner_status: latest National Registry verification outcome
# ---------------------------------------------------------------------------


async def _verification(
    db: AsyncSession,
    carrier: Client,
    driver: Driver,
    *,
    found: bool = True,
    status: str | None = "certified",
    certified_on_date: bool | None = True,
    checked_at: datetime | None = None,
    doc_status: DocumentStatus = DocumentStatus.pending_review,
) -> MedicalExaminerVerificationRecord:
    doc = await _attach_medical_card_document(
        db, carrier, driver, None, status=doc_status
    )
    record = MedicalExaminerVerificationRecord(
        client_id=carrier.id,
        document_id=doc.id,
        driver_id=driver.id,
        registry_number="1623249899",
        found=found,
        status=status,
        certified_on_date=certified_on_date,
        checked_at=checked_at or datetime.now(UTC),
        source="manual",
    )
    await record.save(db)
    return record


async def _list_by_id(client: AsyncClient, carrier: Client, token: str) -> dict:
    resp = await client.get(
        f"/api/v1/carriers/{carrier.id}/drivers/?size=100",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    return {i["id"]: i for i in resp.json()["items"]}


async def _list_statements(
    db: AsyncSession, client: AsyncClient, carrier: Client, token: str
) -> list[str]:
    statements: list[str] = []

    def _record(conn, cursor, statement, *args):
        statements.append(statement)

    engine = db.bind.sync_engine
    event.listen(engine, "before_cursor_execute", _record)
    try:
        await _list_by_id(client, carrier, token)
    finally:
        event.remove(engine, "before_cursor_execute", _record)
    return statements


class TestDriverListExaminerStatus:
    async def test_outcomes_and_null_surface_per_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8810101")
        await _give_access(db, admin_user, carrier)
        never = await _make_active_driver(db, carrier, suffix="x0")
        ok = await _make_active_driver(db, carrier, suffix="x1")
        gone = await _make_active_driver(db, carrier, suffix="x2")
        missing = await _make_active_driver(db, carrier, suffix="x3")
        late = await _make_active_driver(db, carrier, suffix="x4")
        await _verification(db, carrier, ok)
        await _verification(db, carrier, gone, status="removed")
        await _verification(db, carrier, missing, found=False, status=None)
        await _verification(db, carrier, late, certified_on_date=False)

        items = await _list_by_id(client, carrier, admin_token)

        assert items[never.id]["medical_examiner_status"] is None
        assert items[ok.id]["medical_examiner_status"] == "verified"
        assert items[gone.id]["medical_examiner_status"] == "removed"
        assert items[missing.id]["medical_examiner_status"] == "not_found"
        assert items[late.id]["medical_examiner_status"] == "not_certified_on_exam_date"

    async def test_newest_check_wins(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8810102")
        await _give_access(db, admin_user, carrier)
        driver = await _make_active_driver(db, carrier, suffix="n1")
        now = datetime.now(UTC)
        # Newer check inserted first: a higher id must not mask a checked_at bug.
        await _verification(db, carrier, driver, checked_at=now)
        await _verification(
            db, carrier, driver, status="removed", checked_at=now - timedelta(days=2)
        )

        items = await _list_by_id(client, carrier, admin_token)
        assert items[driver.id]["medical_examiner_status"] == "verified"

    async def test_check_of_rejected_card_is_ignored(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8810103")
        await _give_access(db, admin_user, carrier)
        driver = await _make_active_driver(db, carrier, suffix="r1")
        now = datetime.now(UTC)
        await _verification(db, carrier, driver, checked_at=now - timedelta(days=2))
        await _verification(
            db,
            carrier,
            driver,
            status="removed",
            checked_at=now,
            doc_status=DocumentStatus.rejected,
        )

        items = await _list_by_id(client, carrier, admin_token)
        assert items[driver.id]["medical_examiner_status"] == "verified"

    async def test_other_carriers_records_never_leak(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        mine = await _make_carrier(db, usdot="8810104")
        other = await _make_carrier(db, usdot="8810105", name="Other Co")
        await _give_access(db, admin_user, mine)
        driver = await _make_active_driver(db, mine, suffix="t1")
        foreign = await _make_active_driver(db, other, suffix="t2")
        await _verification(db, other, foreign, status="removed")
        # A row stamped with the other carrier's id is no evidence for this
        # carrier's list, even if it names this carrier's driver.
        await _verification(db, other, driver, status="removed")
        # A sibling driver of the same carrier proves the lookup does surface
        # this carrier's own checks, so the None above is not vacuous.
        sibling = await _make_active_driver(db, mine, suffix="t3")
        await _verification(db, mine, sibling, status="removed")

        items = await _list_by_id(client, mine, admin_token)
        assert items[driver.id]["medical_examiner_status"] is None
        assert items[sibling.id]["medical_examiner_status"] == "removed"

    async def test_statement_count_is_constant_across_page_size(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8810106")
        await _give_access(db, admin_user, carrier)

        first = await _make_active_driver(db, carrier, suffix="q0")
        await _verification(db, carrier, first)
        one = await _list_statements(db, client, carrier, admin_token)
        for i in range(1, 12):
            d = await _make_active_driver(db, carrier, suffix=f"q{i}")
            await _verification(db, carrier, d, status="removed")
        many = await _list_statements(db, client, carrier, admin_token)

        def examiner(stmts: list[str]) -> int:
            return sum("medical_examiner_verifications" in s for s in stmts)

        assert examiner(one) == examiner(many) == 1
        assert len(one) == len(many)

    async def test_empty_page_runs_no_examiner_query(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8810107")
        await _give_access(db, admin_user, carrier)

        statements = await _list_statements(db, client, carrier, admin_token)

        assert any("drivers" in s for s in statements)
        assert not any("medical_examiner_verifications" in s for s in statements)
